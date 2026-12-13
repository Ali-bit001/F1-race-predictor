"""HTTP front door for the frozen plan-3 model: `GET /health` and `POST /predict`.

Python standard library only (`ThreadingHTTPServer`) on purpose: the research repo's rule is "ask before adding a heavy
dependency", and this layer needs nothing but JSON in, JSON out, a bearer token and a lock.

    python -m serve.api --port 8100                 # local, from the repo root
    PORT=10000 python -m serve.api                  # Render injects PORT; HOST defaults to 0.0.0.0 there

The service verifies `frozen_config.yaml` against `FREEZE.md` before it answers anything, so a served number always names
a model whose config hash still holds. Refusals are JSON `{"error": {"code", "message"}}`; the FanRouter turns any non-2xx
into `503 PROVIDER_UNAVAILABLE` and shows its own failure state, so the reason is written to this process's log.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from serve.contract import ServeError, parse_request
from serve.predictor import ServingModel

DEFAULT_PORT = 8100


def build_model(
    data_dir: str | None = None,
    config_path: str | None = None,
    freeze_path: str | None = None,
) -> ServingModel:
    model = ServingModel(data_dir=data_dir, config_path=config_path, freeze_path=freeze_path)
    model.load()
    return model


class Handler(BaseHTTPRequestHandler):
    server_version = "PitLaneServe/1.0"
    protocol_version = "HTTP/1.1"

    model: ServingModel
    token: str | None

    # ------------------------------------------------------------------ plumbing
    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"{self.log_date_time_string()} {self.address_string()} {fmt % args}\n")

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self) -> bool:
        if not self.token:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {self.token}"

    def _body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ServeError("VALIDATION", "The request body is empty; POST a PredictionRequest JSON object.")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ServeError("VALIDATION", f"The request body is not valid JSON: {error}") from error

    # ------------------------------------------------------------------ routes
    def do_OPTIONS(self) -> None:  # noqa: N802 - http.server naming
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path in ("/health", "/healthz"):
            self._send(HTTPStatus.OK, self.model.health())
            return
        if path == "/":
            self._send(
                HTTPStatus.OK,
                {
                    "service": "PitLane prediction provider",
                    "modelVersion": self.model.model_version,
                    "endpoints": {
                        "health": "GET /health",
                        "predict": "POST /predict — receives a PredictionRequest, answers a PredictionResult",
                    },
                    "contract": "FanRouter docs/prediction-contract.md and GET /api/model/schema (schemaVersion 1.0)",
                },
            )
            return
        if path == "/predict":
            self._send(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": {"code": "VALIDATION", "message": "POST a PredictionRequest to /predict."}},
            )
            return
        self._send(HTTPStatus.NOT_FOUND, {"error": {"code": "VALIDATION", "message": f"Unknown path {self.path}."}})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        started = time.perf_counter()
        if path != "/predict":
            self._send(HTTPStatus.NOT_FOUND, {"error": {"code": "VALIDATION", "message": f"Unknown path {self.path}."}})
            return
        try:
            if not self._authorised():
                raise ServeError("UNAUTHORIZED", "A bearer token is required and did not match.")
            request = parse_request(self._body())
            result = self.model.predict(request)
        except ServeError as error:
            self._send(error.status, error.body())
            self.log_message(
                "POST /predict refused %s after %d ms: %s", error.code, int((time.perf_counter() - started) * 1000), error.message
            )
            return
        except Exception as error:  # noqa: BLE001 - never answer with an invented forecast
            self.log_message("POST /predict failed after %d ms: %r", int((time.perf_counter() - started) * 1000), error)
            self._send(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": {"code": "INTERNAL", "message": f"{type(error).__name__}: {error}"}},
            )
            return
        self._send(HTTPStatus.OK, result)
        self.log_message(
            "POST /predict %s R%s -> %d entries in %d ms",
            request.season,
            request.round,
            len(result["entries"]),
            int((time.perf_counter() - started) * 1000),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", DEFAULT_PORT)), help="bind port")
    parser.add_argument("--data-dir", default=os.environ.get("PREDICTOR_DATA_DIR"), help="serving snapshot root (serve/data)")
    parser.add_argument("--config", default=None, help="frozen_config.yaml")
    parser.add_argument("--freeze", default=None, help="FREEZE.md the config hash is verified against")
    parser.add_argument("--token", default=os.environ.get("PREDICTOR_API_TOKEN"), help="require this bearer token")
    args = parser.parse_args(argv)

    try:
        model = build_model(args.data_dir, args.config, args.freeze)
    except ServeError as error:
        print(f"REFUSED: {error.message}", file=sys.stderr)
        return 2

    Handler.model = model
    Handler.token = args.token or None

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as error:
        print(f"cannot bind {args.host}:{args.port}: {error}", file=sys.stderr)
        return 2
    server.daemon_threads = True

    health = model.health()
    print(
        f"PitLane serving {health['modelVersion']} (config {health['configSha256'][:12]}) "
        f"data through {health['dataCutoff']['season']} R{health['dataCutoff']['round']} "
        f"on http://{args.host}:{args.port} token={'on' if Handler.token else 'off'}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping", file=sys.stderr)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
