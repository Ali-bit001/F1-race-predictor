"""The serving contract: parity with the frozen model, the contract's invariants, and the refusal paths.

The service must not become a second, drifting implementation of the model. Every number it serves is pinned here
against `pitlane.plan3.final.predict_race` on the same snapshot, so a change in either path fails a test instead of
quietly changing what the FanRouter displays.

Runtime data comes from `serve/data/` (committed) and not from `data/` (git-ignored, may move with an ingest), because the
snapshot is what the container ships.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from pitlane.plan3 import final as F

from serve import api as serve_api
from serve.contract import ServeError, parse_request
from serve.predictor import ServingModel

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / "serve"
DATA = SERVE / "data"
CONFIG = ROOT / "methodologies" / "P3_final" / "frozen_config.yaml"
FREEZE = ROOT / "methodologies" / "P3_final" / "FREEZE.md"
FIXTURE = SERVE / "tests" / "fixture_request_2026_r14.json"
HAVE_SNAPSHOT = all(
    (DATA / rel).exists()
    for rel in (
        "processed/entries2.parquet",
        "processed/latent_strengths.parquet",
        "interim/plan3/laps.parquet",
        "interim/plan3/pits.parquet",
    )
)
needs_snapshot = pytest.mark.skipif(not HAVE_SNAPSHOT, reason="serve/data snapshot not available")


@pytest.fixture(scope="module")
def model() -> ServingModel:
    if not HAVE_SNAPSHOT:
        pytest.skip("serve/data snapshot not available")
    loaded = ServingModel(data_dir=DATA)
    loaded.load()
    return loaded


def payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _request(**overrides):
    body = payload()
    body.update(overrides)
    return parse_request(body)


# ------------------------------------------------------------------------------------ request validation
def test_qualifying_target_is_refused_with_422() -> None:
    with pytest.raises(ServeError) as error:
        _request(target="qualifying")
    assert error.value.code == "UNSUPPORTED_TARGET"
    assert error.value.status == 422
    assert "no qualifying target" in error.value.message


def test_unknown_schema_version_is_rejected() -> None:
    with pytest.raises(ServeError) as error:
        _request(schemaVersion="2.0")
    assert error.value.code == "VALIDATION"
    assert error.value.status == 400


def test_empty_driver_list_is_rejected() -> None:
    with pytest.raises(ServeError) as error:
        _request(drivers=[])
    assert error.value.code == "VALIDATION"


def test_duplicate_driver_ids_are_collapsed() -> None:
    body = payload()
    body["drivers"] = body["drivers"][:2] + [body["drivers"][0]]
    view = parse_request(body)
    assert len(view.drivers) == 2


def test_request_reads_only_what_the_model_uses() -> None:
    view = _request()
    assert view.season == 2026 and view.round == 14 and view.target == "race"
    driver = view.driver_map()["norris"]
    assert driver.code == "NOR" and driver.driver_number == 1


# ------------------------------------------------------------------------------------ freeze and snapshot
@needs_snapshot
def test_freeze_hash_is_verified_at_load(model: ServingModel) -> None:
    assert model.sha256 == F.freeze_hash(FREEZE)
    assert model.model_version == f"p3-final-{model.sha256[:8]}"


@needs_snapshot
def test_edited_config_is_refused(tmp_path: Path) -> None:
    edited = tmp_path / "frozen_config.yaml"
    shutil.copyfile(CONFIG, edited)
    edited.write_text(edited.read_text(encoding="utf-8") + "\n# edited after the freeze\n", encoding="utf-8")
    with pytest.raises(ServeError) as error:
        ServingModel(data_dir=DATA, config_path=edited, freeze_path=FREEZE).load()
    assert error.value.code == "UNAVAILABLE"
    assert "edited after the freeze" in error.value.message


def test_snapshot_manifest_matches_the_committed_bytes() -> None:
    manifest = DATA / "MANIFEST.sha256"
    rows = [
        line.split("  ", 1)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert len(rows) == 8
    for digest, rel in rows:
        assert hashlib.sha256((DATA / rel).read_bytes()).hexdigest() == digest, rel


@needs_snapshot
def test_snapshot_equals_the_repository_data_when_present() -> None:
    pairs = [
        (DATA / "processed/entries2.parquet", ROOT / "data/processed/entries2.parquet"),
        (DATA / "processed/latent_strengths.parquet", ROOT / "data/processed/latent_strengths.parquet"),
        (DATA / "interim/plan3/laps.parquet", ROOT / "data/interim/plan3/laps.parquet"),
        (DATA / "interim/plan3/pits.parquet", ROOT / "data/interim/plan3/pits.parquet"),
    ]
    for snapshot, live in pairs:
        if not live.exists():
            pytest.skip("repository data/ is not present; the snapshot is the reference")
        assert snapshot.read_bytes() == live.read_bytes(), f"{snapshot} differs from {live}"


def test_latent_join_guards_row_alignment() -> None:
    import pandas as pd

    entries = pd.DataFrame({"race_id": [1, 1], "driverId": ["a", "b"]})
    latent = pd.DataFrame({"lat0_a": [1.0], "lat0_b": [1.0], "lat0_g": [1.0], "lat1_a": [1.0], "lat1_b": [1.0], "lat1_g": [1.0]})
    with pytest.raises(ServeError) as error:
        ServingModel._join_latent(entries, latent)
    assert error.value.code == "UNAVAILABLE"
    assert "cannot be joined safely" in error.value.message


# ------------------------------------------------------------------------------------ parity with the model
@needs_snapshot
@pytest.mark.parametrize(("season", "round_"), [(2026, 1), (2026, 9), (2026, 14)])
def test_matches_predict_race_bit_for_bit(model: ServingModel, season: int, round_: int) -> None:
    served = model.predict(_request(season=season, round=round_))
    race_id = int(model.entries[(model.entries["season"] == season) & (model.entries["round"] == round_)]["race_id"].iloc[0])
    reference = F.predict_race(model.entries, race_id, model.cfg, "H2", with_sim=True, pace=model.pace)

    by_driver = reference.set_index("driverId")
    in_order = list(reference.sort_values("pred_place")["driverId"])
    assert [entry["driverId"] for entry in served["entries"]] == in_order

    for entry in served["entries"]:
        row = by_driver.loc[entry["driverId"]]
        assert entry["expectedPosition"] == pytest.approx(float(row["e_pos"]), abs=5e-3)
        assert entry["winProbability"] == pytest.approx(float(row["p_win"]), abs=1e-4)
        assert entry["podiumProbability"] == pytest.approx(float(row["p_podium"]), abs=1e-4)
        assert entry["pointsProbability"] == pytest.approx(float(row["p_points"]), abs=1e-4)


# ------------------------------------------------------------------------------------ contract invariants
@needs_snapshot
def test_result_satisfies_the_published_contract(model: ServingModel) -> None:
    served = model.predict(_request())
    assert served["schemaVersion"] == "1.0"
    assert served["target"] == "race"
    assert served["season"] == 2026 and served["round"] == 14
    assert served["provider"] == "http" and served["isMock"] is False
    assert served["generatedAt"].endswith("Z")
    assert set(served) >= {
        "schemaVersion",
        "modelVersion",
        "provider",
        "isMock",
        "generatedAt",
        "target",
        "season",
        "round",
        "entries",
        "overallConfidence",
        "notes",
    }

    entries = served["entries"]
    assert len({entry["driverId"] for entry in entries}) == len(entries)
    positions = [entry["expectedPosition"] for entry in entries]
    assert positions == sorted(positions), "the UI renders array order, so it must be the predicted order"

    for entry in entries:
        assert 0.0 <= entry["winProbability"] <= 1.0
        assert entry["winProbability"] <= entry["podiumProbability"] <= entry["pointsProbability"] <= 1.0
        assert 0.0 <= entry["confidence"] <= 1.0
        assert 0.0 <= entry["expectedPoints"] <= 25.0
        assert 1.0 <= entry["expectedPosition"] <= len(entries)
        assert isinstance(entry["driverNumber"], int | type(None))
        assert isinstance(entry["code"], str)

    mean_confidence = sum(entry["confidence"] for entry in entries) / len(entries)
    assert served["overallConfidence"] == pytest.approx(mean_confidence, abs=1e-3)


@needs_snapshot
def test_expected_points_sum_to_the_points_on_offer(model: ServingModel) -> None:
    """Every position pays once, so the field's expected points must sum to the 101 points of a 2026 race."""
    served = model.predict(_request())
    total = sum(entry["expectedPoints"] for entry in served["entries"])
    assert total == pytest.approx(101.0, abs=1.5)


@needs_snapshot
def test_drivers_without_a_model_row_are_omitted_and_named(model: ServingModel) -> None:
    served = model.predict(_request())
    served_ids = {entry["driverId"] for entry in served["entries"]}
    requested = set(parse_request(payload()).driver_map())
    assert served_ids <= requested
    omitted = sorted(requested - served_ids)
    assert omitted, "the 2026 standings carry drivers who did not enter round 14"
    assert any("No model row for" in note and all(driver in note for driver in omitted) for note in served["notes"])


@needs_snapshot
def test_notes_carry_the_model_caveat_and_the_snapshot(model: ServingModel) -> None:
    served = model.predict(_request())
    notes = " ".join(served["notes"])
    assert model.sha256 in notes
    assert "exact-position rate 0.151" in notes
    assert "normalised entropy" in notes
    assert f"R{model.cutoff['round']}" in notes


@needs_snapshot
def test_dropped_driver_request_fails_instead_of_inventing(model: ServingModel) -> None:
    body = payload()
    body["drivers"] = [
        {"driverId": "russell", "driverNumber": 63, "code": "RUS"},
        {"driverId": "not_a_real_driver", "driverNumber": None, "code": "XXX"},
    ]
    served = model.predict(parse_request(body))
    assert [entry["driverId"] for entry in served["entries"]] == ["russell"]

    body["drivers"] = [{"driverId": "not_a_real_driver", "driverNumber": None, "code": "XXX"}]
    with pytest.raises(ServeError) as error:
        model.predict(parse_request(body))
    assert error.value.code == "UNKNOWN_ROUND"


@needs_snapshot
def test_round_outside_the_snapshot_is_refused(model: ServingModel) -> None:
    with pytest.raises(ServeError) as error:
        model.predict(_request(season=2031, round=1))
    assert error.value.code == "UNKNOWN_ROUND"
    assert error.value.status == 404


# ------------------------------------------------------------------------------------ over HTTP
@needs_snapshot
def test_http_endpoints(model: ServingModel) -> None:
    serve_api.Handler.model = model
    serve_api.Handler.token = "test-token"
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve_api.Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[0], server.server_address[1]

    def call(path: str, payload: dict | None = None, token: str | None = None, post: bool = False) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else (b"" if post else None)
        request = urllib.request.Request(f"http://{host}:{port}{path}", data=data, method="POST" if data is not None else "GET")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    try:
        status, health = call("/health")
        assert status == 200 and health["status"] == "ok"
        assert health["configSha256"] == model.sha256

        status, body = call("/predict", payload())
        assert status == 401 and body["error"]["code"] == "UNAUTHORIZED"

        status, served = call("/predict", payload(), token="test-token")
        assert status == 200 and len(served["entries"]) > 0
        assert served["modelVersion"] == model.model_version

        status, body = call("/predict", {**payload(), "target": "qualifying"}, token="test-token")
        assert status == 422 and body["error"]["code"] == "UNSUPPORTED_TARGET"

        status, body = call("/predict", {**payload(), "season": 2031, "round": 1}, token="test-token")
        assert status == 404 and body["error"]["code"] == "UNKNOWN_ROUND"

        status, body = call("/predict", token="test-token", post=True)
        assert status == 400 and body["error"]["code"] == "VALIDATION"

        status, body = call("/nope", token="test-token")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


@needs_snapshot
def test_prediction_is_cached_per_round(model: ServingModel) -> None:
    first = model.predict(_request())
    second = model.predict(_request())
    assert first["entries"] == second["entries"]
    assert (2026, 14) in model._cache
    assert np.isfinite(first["overallConfidence"])
