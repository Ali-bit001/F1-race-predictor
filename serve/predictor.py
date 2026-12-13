"""Serve the frozen plan-3 pre-race model (PLAN3 R14) as a `PredictionResult`.

The model itself is untouched: this module only *orchestrates* the public entry points of `pitlane.plan3.final`
(`prepare_pre_race`, `add_pace_hist`, `build_model`, `forward_scores`, `p_dnf_for_race`, `simulate_race_matrix`) and then
reads the simulator's driver x position matrix directly, because two contract fields — `expectedPoints` and
`confidence` — need the distribution and not just its summary. `predict_race` returns summaries only, and
`tests/test_serve_contract.py` pins every field of both paths to be equal on real races, so the two cannot drift.

Why not just call `predict_race` and post-process? Because `expectedPoints` would then have to be invented from
`expectedPosition` with a hand-made curve. Reading the matrix keeps every number the model's own.

Nothing here is re-tuned, re-fitted on new data, or edited from the freeze: the config hash is verified at load and the
service refuses to start if `frozen_config.yaml` no longer matches `FREEZE.md`.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd

from pitlane.plan3 import decode as DEC
from pitlane.plan3 import final as F

from serve.contract import (
    FROZEN_LAST_RACE_ID,
    MODEL_VERSION_PREFIX,
    POINTS_BY_POSITION,
    SCHEMA_VERSION,
    PredictionRequestView,
    ServeError,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LATENT_COLS = ("lat0_a", "lat0_b", "lat0_g", "lat1_a", "lat1_b", "lat1_g")

NOTE_MODEL = (
    "PitLane plan-3 frozen pre-race model: latent cell 111, reverse likelihood, car race-pace history; "
    "simulator S3 and decoder D0, config sha256 {sha}."
)
NOTE_ACCURACY = (
    "Dev accuracy (2021-23, 66 races): Spearman rho 0.663, exact-position rate 0.151 against starting-grid order 0.164. "
    "Read the ordering, not the exact slot."
)
NOTE_CONFIDENCE = (
    "Probabilities, expected position and expected points come from the simulator's position distribution; confidence is "
    "1 - normalised entropy of that distribution and overallConfidence is the mean across drivers. The values are low "
    "because the model is genuinely unsure of the exact slot, which matches its ~15% exact-position rate."
)
NOTE_INPUTS = (
    "Scored from the model's own walk-forward tables (grid, qualifying, practice, circuit and car history) up to this "
    "race; the championship snapshot in the request is not an input."
)
NOTE_HOLDOUT = (
    "This round sits after the plan-3 freeze (2026 R20): descriptive only, the scored fresh holdout has n = 0."
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _confidence(matrix: np.ndarray) -> np.ndarray:
    """1 - normalised entropy of each driver's position distribution (0 = uniform, 1 = certain)."""
    n_positions = matrix.shape[1]
    if n_positions < 2:
        return np.ones(matrix.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(matrix > 0, matrix * np.log(matrix), 0.0)
    return np.clip(1.0 + terms.sum(axis=1) / np.log(n_positions), 0.0, 1.0)


def _points_vector(n_positions: int) -> np.ndarray:
    points = np.zeros(n_positions)
    for position, value in enumerate(POINTS_BY_POSITION[:n_positions], start=1):
        points[position - 1] = value
    return points


class ServingModel:
    """Loads the frozen model once and answers contract-shaped predictions from it."""

    def __init__(
        self,
        data_dir: Path | str | None = None,
        config_path: Path | str | None = None,
        freeze_path: Path | str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else ROOT / "data"
        self.config_path = Path(config_path) if config_path else ROOT / "methodologies" / "P3_final" / "frozen_config.yaml"
        self.freeze_path = Path(freeze_path) if freeze_path else ROOT / "methodologies" / "P3_final" / "FREEZE.md"

        self._lock = Lock()
        self._cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._loaded = False

    # ------------------------------------------------------------------------------ loading
    def load(self) -> None:
        from pitlane.config import load_yaml

        try:
            self.sha256 = F.verify_freeze(self.config_path, self.freeze_path)
        except (RuntimeError, ValueError) as error:
            raise ServeError("UNAVAILABLE", f"The frozen model cannot be served: {error}") from error

        self.cfg = load_yaml(self.config_path)
        self.model_version = f"{MODEL_VERSION_PREFIX}{self.sha256[:8]}"
        horizon = self.cfg["horizons"]["H2"]
        if "simulator" not in horizon:
            raise ServeError("UNAVAILABLE", "The frozen config has no H2 simulator; the contract's probabilities need it.")
        self.simulator = horizon["simulator"]
        self.n_warm = int(self.cfg["walk_forward"]["n_warm"])
        self.refit_every = int(self.cfg["walk_forward"]["refit_every"])
        self.dnf_c = float(self.cfg["retirement_model"]["C"])

        entries_path = self.data_dir / "processed" / "entries2.parquet"
        latent_path = self.data_dir / "processed" / "latent_strengths.parquet"
        interim = self.data_dir / "interim" / "plan3"
        for path in (entries_path, latent_path, interim / "laps.parquet", interim / "pits.parquet"):
            if not path.exists():
                raise ServeError("UNAVAILABLE", f"Serving data snapshot is incomplete: {path} is missing.")

        entries = pd.read_parquet(entries_path).reset_index(drop=True)
        latent = pd.read_parquet(latent_path).reset_index(drop=True)
        entries = self._join_latent(entries, latent)
        self.entries = entries
        self.pace = F.build_pace_table(self.cfg["pace_feature"], interim=interim)

        last = entries.loc[entries["race_id"].idxmax()]
        self.cutoff = {"season": int(last["season"]), "round": int(last["round"]), "raceId": int(last["race_id"])}
        self.loaded_at = _utc_now()
        self._loaded = True

    @staticmethod
    def _join_latent(entries: pd.DataFrame, latent: pd.DataFrame) -> pd.DataFrame:
        """`pitlane.pipeline.add_latent_strengths` with the cache passed in and the positional join guarded.

        The research helper reads the cache from the package's own `PROCESSED` path and concatenates it positionally, so
        a row-count mismatch would silently misalign driver strengths with drivers. Guard first, then join.
        """
        if len(latent) != len(entries):
            raise ServeError(
                "UNAVAILABLE",
                f"latent_strengths.parquet has {len(latent)} rows but entries2.parquet has {len(entries)}; the snapshot is "
                "inconsistent, so driver strengths cannot be joined safely.",
            )
        missing = [column for column in LATENT_COLS if column not in latent.columns]
        if missing:
            raise ServeError("UNAVAILABLE", f"latent_strengths.parquet is missing {', '.join(missing)}.")
        last_rows = entries["race_id"] == entries["race_id"].max()
        nulls = latent.loc[last_rows, list(LATENT_COLS)].isna().any(axis=1).sum()
        if nulls:
            raise ServeError(
                "UNAVAILABLE",
                f"latent_strengths.parquet has {int(nulls)} driver rows with no strength for the newest race; rebuild the "
                "latent cache before serving this snapshot.",
            )
        shared = [column for column in latent.columns if column in entries.columns]
        return pd.concat([entries.drop(columns=shared), latent], axis=1)

    # ------------------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        if not self._loaded:
            return {"status": "loading", "modelVersion": None}
        return {
            "status": "ok",
            "modelVersion": self.model_version,
            "configSha256": self.sha256,
            "configPath": str(self.config_path),
            "dataDir": str(self.data_dir),
            "dataCutoff": self.cutoff,
            "rows": {"entries": int(len(self.entries)), "pace": int(len(self.pace))},
            "frozenLastRaceId": FROZEN_LAST_RACE_ID,
            "loadedAt": self.loaded_at,
            "cachedRounds": len(self._cache),
        }

    # ------------------------------------------------------------------------------ prediction
    def predict(self, request: PredictionRequestView) -> dict[str, Any]:
        if not self._loaded:
            raise ServeError("UNAVAILABLE", "The model is not loaded yet.")
        key = (request.season, request.round)
        started = time.perf_counter()
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                cached = self._score(request.season, request.round)
                self._cache[key] = cached
        result = self._to_result(request, cached)
        # What this call cost: near zero on a memoised round, the full walk-forward on a cold one.
        result["latencyMs"] = int((time.perf_counter() - started) * 1000)
        return result

    def _score(self, season: int, round_: int) -> dict[str, Any]:
        """Run the frozen H2 pipeline for one race and keep the matrix-derived numbers."""
        started = datetime.now(timezone.utc)
        hit = self.entries[(self.entries["season"] == season) & (self.entries["round"] == round_)]
        if hit.empty:
            raise ServeError(
                "UNKNOWN_ROUND",
                f"Season {season} round {round_} is not in the serving snapshot (data through "
                f"{self.cutoff['season']} R{self.cutoff['round']}). Ingest the race, refresh serve/data/ and redeploy.",
            )
        race_id = int(hit["race_id"].iloc[0])

        try:
            ent = F.prepare_pre_race(self.entries, race_id)
            ent = F.add_pace_hist(ent, self.pace, self.cfg["pace_feature"])
            model = F.build_model(self.cfg["horizons"]["H2"]["model"], ent)
            races = sorted(int(value) for value in ent["race_id"].unique())
            targets = [value for value in races if value < race_id][-self.n_warm:] + [race_id]
            scores = F.forward_scores(ent, model, targets, self.refit_every)
            frame = ent.loc[(ent["race_id"] == race_id).to_numpy()].copy()
            frame["score"] = scores[(ent["race_id"] == race_id).to_numpy()]
            frame["p_dnf"] = F.p_dnf_for_race(ent, race_id, self.dnf_c)
            matrix = F.simulate_race_matrix(frame, self.simulator)
        except ServeError:
            raise
        except Exception as error:  # noqa: BLE001 - surfaced as a 503 with the reason, never as a fake forecast
            raise ServeError("UNAVAILABLE", f"Scoring {season} R{round_} failed: {type(error).__name__}: {error}") from error

        n = len(frame)
        expected_position = DEC.expected_position(matrix)
        utility = DEC.break_ties(-expected_position, frame["driverId"].to_numpy())
        order = np.argsort(-utility, kind="stable")
        pred_place = np.empty(n, dtype=int)
        pred_place[order] = np.arange(1, n + 1)
        confidence = _confidence(matrix)
        expected_points = matrix @ _points_vector(matrix.shape[1])

        frame = frame.assign(
            expected_position=expected_position,
            pred_place=pred_place,
            p_win=matrix[:, 0],
            p_podium=matrix[:, :3].sum(axis=1),
            p_points=matrix[:, : min(10, n)].sum(axis=1),
            expected_points=expected_points,
            confidence=confidence,
        )
        return {
            "raceId": race_id,
            "season": season,
            "round": round_,
            "frame": frame,
            "computeMs": int((datetime.now(timezone.utc) - started).total_seconds() * 1000),
        }

    def _to_result(self, request: PredictionRequestView, scored: dict[str, Any]) -> dict[str, Any]:
        frame: pd.DataFrame = scored["frame"]
        requested = request.driver_map()
        present = frame[frame["driverId"].isin(requested.keys())]
        absent = sorted(set(requested) - set(present["driverId"].tolist()))

        if present.empty:
            raise ServeError(
                "UNKNOWN_ROUND",
                f"No driver in the request appears in the model's field for {request.season} R{request.round}.",
            )

        rows = present.sort_values("pred_place", kind="stable")
        entries = []
        for row in rows.itertuples(index=False):
            driver = requested[row.driverId]
            win = float(np.clip(row.p_win, 0.0, 1.0))
            podium = float(np.clip(max(row.p_podium, win), 0.0, 1.0))
            points_probability = float(np.clip(max(row.p_points, podium), 0.0, 1.0))
            entries.append(
                {
                    "driverId": row.driverId,
                    "driverNumber": driver.driver_number,
                    "code": driver.code,
                    "expectedPosition": round(float(row.expected_position), 2),
                    "winProbability": round(win, 4),
                    "podiumProbability": round(podium, 4),
                    "pointsProbability": round(points_probability, 4),
                    "expectedPoints": round(float(row.expected_points), 1),
                    "confidence": round(float(row.confidence), 4),
                }
            )

        confidence = [entry["confidence"] for entry in entries]
        notes = [
            NOTE_MODEL.format(sha=self.sha256),
            NOTE_ACCURACY,
            NOTE_CONFIDENCE,
            NOTE_INPUTS,
            f"Serving snapshot: data through {self.cutoff['season']} R{self.cutoff['round']} (race_id "
            f"{self.cutoff['raceId']}); this race is race_id {scored['raceId']}.",
        ]
        if scored["raceId"] > FROZEN_LAST_RACE_ID:
            notes.append(NOTE_HOLDOUT)
        if absent:
            notes.append(
                "No model row for "
                + ", ".join(absent)
                + ": not on the entry list of this race, so they are omitted rather than given a made-up forecast."
            )

        return {
            "schemaVersion": SCHEMA_VERSION,
            "modelVersion": self.model_version,
            "provider": "http",
            "isMock": False,
            "generatedAt": _utc_now(),
            "target": request.target,
            "season": request.season,
            "round": request.round,
            "entries": entries,
            "overallConfidence": round(sum(confidence) / len(confidence), 4) if confidence else 0.0,
            "notes": notes,
        }
