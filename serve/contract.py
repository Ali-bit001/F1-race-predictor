"""The PitLane prediction contract (v1.0) as the FanRouter publishes it, from the server side.

`FanRouter/docs/prediction-contract.md` and `GET /api/model/schema` define two shapes:

- `PredictionRequest`: the FanRouter POSTs it to `PREDICTION_API_URL`. We read `schemaVersion`, `target`, `season`,
  `round` and `drivers[].{driverId,code,driverNumber}`. Everything else (standings, points, wins, recentForm, grid,
  context) is part of the contract but is **not** an input of this model: the frozen model reads its own walk-forward
  tables. The service says so in `notes` rather than pretending to consume it.
- `PredictionResult`: we answer with it. `provider` and `isMock` are overwritten by the FanRouter regardless.

Nothing here invents a number. Probabilities, expected position, expected points and confidence all come out of the
frozen simulator's driver x position matrix; the only judgement call is how `confidence` is defined, and that definition
is written into `notes` so it travels to the interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = "1.0"
TARGETS = ("race", "qualifying")

#: `PredictionResult.modelVersion` — the frozen config hash is the version, so a served answer names its model.
MODEL_VERSION_PREFIX = "p3-final-"

#: F1 points by finishing position. The simulator's retiree rows sit in the tail positions, so a DNF contributes 0.
POINTS_BY_POSITION = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)

#: Last race_id inside the plan-3 freeze (2026 R20). Races after it are the unscored fresh holdout.
FROZEN_LAST_RACE_ID = 271


class ServeError(Exception):
    """A refusal, in the shape the FanRouter can turn into `503 PROVIDER_UNAVAILABLE` plus a readable log line."""

    STATUS = {
        "VALIDATION": 400,
        "UNAUTHORIZED": 401,
        "UNKNOWN_ROUND": 404,
        "UNSUPPORTED_TARGET": 422,
        "UNAVAILABLE": 503,
        "INTERNAL": 500,
    }

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = self.STATUS.get(code, 500)

    def body(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


@dataclass(frozen=True)
class RequestedDriver:
    driver_id: str
    code: str
    driver_number: int | None


@dataclass(frozen=True)
class PredictionRequestView:
    """The parts of a `PredictionRequest` this service actually uses."""

    season: int
    round: int
    target: str
    drivers: tuple[RequestedDriver, ...]

    def driver_map(self) -> dict[str, RequestedDriver]:
        return {driver.driver_id: driver for driver in self.drivers}


def _as_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ServeError("VALIDATION", f"{field_name} must be an integer.")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    raise ServeError("VALIDATION", f"{field_name} must be an integer.")


def parse_request(payload: Any) -> PredictionRequestView:
    """Validate a `PredictionRequest` and pull out what the model needs.

    Raises `ServeError('UNSUPPORTED_TARGET')` for `target: "qualifying"`: the frozen model has no qualifying target, and
    the H1 horizon predicts race order from practice without probabilities, so there is nothing honest to answer with.
    """
    if not isinstance(payload, dict):
        raise ServeError("VALIDATION", "The request body must be a JSON object.")

    version = payload.get("schemaVersion")
    if version != SCHEMA_VERSION:
        raise ServeError(
            "VALIDATION",
            f"Unsupported schemaVersion {version!r}; this service speaks {SCHEMA_VERSION}.",
        )

    target = payload.get("target")
    if target not in TARGETS:
        raise ServeError("VALIDATION", f"target must be one of {', '.join(TARGETS)}; got {target!r}.")
    if target == "qualifying":
        raise ServeError(
            "UNSUPPORTED_TARGET",
            "This provider serves the race target only. The frozen model has no qualifying target, and its "
            "practice-only horizon (H1) predicts race order without probabilities, so nothing honest can be returned.",
        )

    season = _as_int(payload.get("season"), "season")
    round_ = _as_int(payload.get("round"), "round")

    raw_drivers = payload.get("drivers")
    if not isinstance(raw_drivers, list) or not raw_drivers:
        raise ServeError("VALIDATION", "drivers must be a non-empty array.")

    drivers: list[RequestedDriver] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_drivers):
        if not isinstance(raw, dict) or not isinstance(raw.get("driverId"), str) or not raw["driverId"]:
            raise ServeError("VALIDATION", f"drivers[{index}].driverId must be a non-empty string.")
        driver_id = raw["driverId"]
        if driver_id in seen:
            continue  # the contract says one object per driver; a duplicate is dropped rather than counted twice
        seen.add(driver_id)
        number = raw.get("driverNumber")
        if isinstance(number, bool) or not isinstance(number, int):
            number = None
        code = raw.get("code")
        drivers.append(RequestedDriver(driver_id, code if isinstance(code, str) else "", number))

    return PredictionRequestView(season=season, round=round_, target=target, drivers=tuple(drivers))
