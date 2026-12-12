"""Freeze invariants: what the plan-3 freeze preserved, and what the rebuilt data does and does not reproduce.

These tests encode the reconciliation result, not a hope. They fail loudly if the data files change again
without a new, adjudicated freeze — which is the point of a freeze.

Run with the project interpreter; the digest itself is pandas-version dependent, so the freeze-era
environment (pandas 2.3.3) reproduces it exactly and a newer one does not. The `date` dtype fix below is
what makes the comparison valid on pandas 3 rebuilt files.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "methodologies/P3_final/freeze_rowhash.json").read_text(encoding="utf-8"))
LAST = SPEC["last"]


def _digest(h: np.ndarray) -> str:
    return hashlib.sha256(np.sort(h.astype("<u8")).tobytes()).hexdigest()


def _groups(df: pd.DataFrame, cols: list[str], gc: list[str]) -> dict[str, str]:
    h = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    out = {}
    for k, ix in df.groupby(gc, sort=True).indices.items():
        key = "-".join(str(int(x)) for x in (k if isinstance(k, tuple) else (k,)))
        out[key] = _digest(h[ix])
    return out


def _restrict(df: pd.DataFrame) -> pd.DataFrame:
    if "race_id" in df.columns:
        return df[df["race_id"] <= int(LAST["race_id"])]
    s, r = df["season"], df["round"]
    return df[(s < int(LAST["season"])) | ((s == int(LAST["season"])) & (r <= int(LAST["round"])))]


def _norm_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype) == "datetime64[us]":
            df[c] = df[c].astype("datetime64[ns]")
    return df


def test_spec_covers_the_frozen_files():
    assert set(SPEC["parquet"]) == {
        "data/processed/entries2.parquet", "data/processed/entries.parquet",
        "data/interim/plan3/laps.parquet", "data/interim/plan3/pits.parquet"}
    assert len(SPEC["csv"]) == 4
    assert SPEC["last"] == {"race_id": 271, "round": 20, "season": 2026}


@pytest.mark.skipif(not (ROOT / "data/processed/entries.parquet").exists(), reason="data not built")
def test_entries_reproduce_except_one_row_in_race_200():
    """After normalising `date` to ns (the freeze build's resolution), 271/272 groups match exactly."""
    rel = "data/processed/entries.parquet"
    s = SPEC["parquet"][rel]
    df = _norm_dates(_restrict(pd.read_parquet(ROOT / rel)))
    now = _groups(df, s["columns"], s["group_cols"])
    bad = sorted(k for k in set(now) | set(s["groups"]) if now.get(k) != s["groups"].get(k))
    assert bad == ["200"], f"unexpected groups differ: {bad}"
    assert int((df["race_id"] == 200).sum()) == 20           # 19 at freeze + the added Alonso row


@pytest.mark.skipif(not (ROOT / "data/processed/entries.parquet").exists(), reason="data not built")
def test_entries_date_dtype_is_the_only_encoding_difference():
    """Raw digest differs; the ns-normalised digest matches all but one group — that is the whole cause."""
    rel = "data/processed/entries.parquet"
    s = SPEC["parquet"][rel]
    raw = _restrict(pd.read_parquet(ROOT / rel))
    assert str(raw["date"].dtype) == "datetime64[us]"        # what pandas 3 writes
    now_raw = _groups(raw, s["columns"], s["group_cols"])
    n_raw_bad = sum(1 for k in s["groups"] if now_raw.get(k) != s["groups"][k])
    now_ns = _groups(_norm_dates(raw), s["columns"], s["group_cols"])
    n_ns_bad = sum(1 for k in s["groups"] if now_ns.get(k) != s["groups"][k])
    assert n_raw_bad == len(s["groups"]) == 272
    assert n_ns_bad == 1


@pytest.mark.skipif(not (ROOT / "data/interim/plan3/pits.parquet").exists(), reason="data not built")
def test_pits_reproduce_byte_identically():
    rel = "data/interim/plan3/pits.parquet"
    s = SPEC["parquet"][rel]
    df = _restrict(pd.read_parquet(ROOT / rel))
    now = _groups(df, s["columns"], s["group_cols"])
    assert len(df) == s["n_rows"]
    assert all(now.get(k) == s["groups"][k] for k in s["groups"])


@pytest.mark.parametrize("rel", ["data/external/lineage.csv", "data/external/circuits.csv",
                                 "data/external/power_units.csv", "data/external/scheduled_laps.csv"])
def test_external_tables_reproduce_row_for_row(rel):
    s = SPEC["csv"][rel]
    d = pd.read_csv(ROOT / rel, dtype=str, keep_default_na=False)
    rows = ["\x1f".join(r) for r in d.itertuples(index=False, name=None)]
    hs = [hashlib.sha256(r.encode("utf-8")).hexdigest() for r in rows]
    assert list(d.columns) == s["columns"]
    assert len(hs) == s["n_rows"]
    assert hs == s["row_hashes"]


@pytest.mark.skipif(not (ROOT / "data/interim/plan3/laps.parquet").exists(), reason="data not built")
def test_laps_schema_mismatch_is_recorded_not_silent():
    """The freeze expects `position`; the rebuilt table does not have it, and rows are far short."""
    rel = "data/interim/plan3/laps.parquet"
    s = SPEC["parquet"][rel]
    df = pd.read_parquet(ROOT / rel)
    assert "position" in s["columns"]
    assert "position" not in df.columns
    assert len(df) < s["n_rows"] / 2          # 2014-2022 never re-downloaded
    assert set(df["season"].unique()) == {2023, 2024, 2025, 2026}
