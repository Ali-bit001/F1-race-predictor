"""E4b calibration causality: offsets for race r use races < r only (protocol §3, §7).

Replicates the offset formula from `walk_offsets` in
`methodologies/E4b_dispersion/run.py` (residual = place - pos over strictly earlier
races, offset = sum / (count + lam), utility = -place + offset with DEC.break_ties on
driverId) on a small synthetic panel; the script itself is not imported or re-run.
For a mid-panel race r the offsets — and therefore race r's calibrated output — must be
bit-identical when every race >= r is dropped or its outcomes are scrambled. A
controls-by-construction block (offset from <= r) proves the test would catch leakage.
"""
import numpy as np
import pandas as pd

from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import decode as DEC

LAM = 5
# Six races x four drivers, rows in finishing order (pos 1..4), one driver per lineage.
DRIVERS = ["a1", "b1", "c1", "d1"]
LINEAGE = {"a1": "A", "b1": "B", "c1": "C", "d1": "D"}
# Predicted place per (race, driver), by finishing row; champion's stored-style scores.
PRED_PLACE = {
    1: [1, 2, 3, 4], 2: [2, 1, 3, 4], 3: [1, 2, 4, 3],
    4: [3, 1, 2, 4], 5: [2, 3, 1, 4], 6: [4, 1, 3, 2],
}
RACES = sorted(PRED_PLACE)
R = 4                     # target race: two earlier, two later; every lineage seen before it


def _panel() -> pd.DataFrame:
    rows = []
    for rid in RACES:
        for i, drv in enumerate(DRIVERS):
            rows.append(dict(race_id=rid, driverId=drv, lineage=LINEAGE[drv],
                             pos=float(i + 1), classified=True,
                             place=float(PRED_PLACE[rid][i]),
                             score=float(-PRED_PLACE[rid][i])))
    return pd.DataFrame(rows)


def _offsets_for(panel: pd.DataFrame, rid: int) -> dict:
    """Strictly-earlier offsets for race rid, by explicit loop."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for _, row in panel[panel["race_id"] < rid].iterrows():
        lin = row["lineage"]
        sums[lin] = sums.get(lin, 0.0) + float(row["place"] - row["pos"])
        counts[lin] = counts.get(lin, 0) + 1
    return {c: sums[c] / (counts[c] + LAM) for c in sums}


def _calibrated(panel: pd.DataFrame, rid: int, off: dict) -> np.ndarray:
    """run.py's utility for race rid: -place + offset, driverId tie-break via DEC.break_ties."""
    cur = panel[panel["race_id"] == rid].sort_values("driverId")
    util = -cur["place"].to_numpy(float) + cur["lineage"].map(off).fillna(0.0).to_numpy(float)
    return DEC.break_ties(util, cur["driverId"].to_numpy())


def _scramble_from(panel: pd.DataFrame, rid: int, seed: int = 0) -> pd.DataFrame:
    """Reverse finishing order within every race >= rid (outcomes of rid itself included)."""
    out = panel.copy()
    for r in RACES:
        if r >= rid:
            idx = out.index[out["race_id"] == r].to_numpy()
            out.loc[idx, "pos"] = out.loc[idx, "pos"].to_numpy()[::-1]
    return out


def test_offsets_for_race_r_ignore_r_and_later_races():
    panel = _panel()
    # place must be the rank of the stored score, as run.py's with_place derives it
    for rid in RACES:
        g = panel[panel["race_id"] == rid]
        assert np.array_equal(pred_rank(g["score"].to_numpy(float)), g["place"].to_numpy(float))

    base_off = _offsets_for(panel, R)
    base_out = _calibrated(panel, R, base_off)
    assert set(base_off) == {"A", "B", "C", "D"}            # every lineage seen before R
    assert all(v != 0.0 for v in base_off.values())         # offsets are real, not a no-op

    # (a) drop every race >= R except R itself: R's offsets and output are bit-identical
    kept = panel[panel["race_id"] <= R]
    assert _offsets_for(kept, R) == base_off
    assert np.array_equal(_calibrated(kept, R, _offsets_for(kept, R)), base_out)

    # (b) scramble the outcomes of R and every later race (structure unchanged)
    scr = _scramble_from(panel, R)
    assert not (scr["pos"].to_numpy() == panel["pos"].to_numpy()).all()
    assert _offsets_for(scr, R) == base_off
    assert np.array_equal(_calibrated(scr, R, _offsets_for(scr, R)), base_out)

    # (c) scramble only later races: earlier outputs (races < R) are also unchanged
    late = panel.copy()
    for r in RACES:
        if r > R:
            idx = late.index[late["race_id"] == r].to_numpy()
            late.loc[idx, "pos"] = late.loc[idx, "pos"].to_numpy()[::-1]
    for rid_below in (1, 2, 3):
        assert _offsets_for(late, rid_below) == _offsets_for(panel, rid_below)

    # control: fitting on races <= R (own race included) WOULD move R's offsets,
    # so the equalities above are not vacuous — a leaky formula fails this test.
    def leaky_offsets(p: pd.DataFrame, rid: int) -> dict:
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for _, row in p[p["race_id"] <= rid].iterrows():
            lin = row["lineage"]
            sums[lin] = sums.get(lin, 0.0) + float(row["place"] - row["pos"])
            counts[lin] = counts.get(lin, 0) + 1
        return {c: sums[c] / (counts[c] + LAM) for c in sums}

    assert leaky_offsets(panel, R) != base_off
