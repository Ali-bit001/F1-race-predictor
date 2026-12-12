"""E4b rung A invariance: per-race strictly increasing transforms cannot move order metrics.

Pins the property E4b rung A relies on (plan §1, E4B_REPORT.md §2): `race_metrics` and the
predicted order are functions of the ranking of the score vector only, so temperature
(`u/T`), power (`sign(u)|u|^p`), variance expansion about the race mean, rank->normal
quantile mapping and isotonic-on-score leave the predicted order and every `race_metrics`
value bit-identical. The transform formulas replicate `transform` in
`methodologies/E4b_dispersion/run.py` on one fixed synthetic race; E4b's dev numbers are
not pinned here (the stored rung-A artifact is cross-checked at the end when present).

Scope limit, stated plainly: all scores are distinct. A pooled isotonic fit whose fitted
values tie is not strictly increasing and is outside this property; here the isotonic fit
is PAVA on the score's own ranks, which is strictly increasing for distinct scores.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from pitlane.config import ROOT
from pitlane.evaluation.metrics import pred_rank, race_metrics
from pitlane.plan3 import attribution as A
from pitlane.plan3 import runutil as U

# One fixed synthetic race: rows in finishing order (pos 1..20), last five retired.
POS = np.arange(1, 21, dtype=float)
CLS = POS <= 15
# Predicted places by finishing row (adjacent swaps): hits and misses in every band.
PRED_PLACE = np.array([1, 3, 2, 5, 4, 6, 8, 7, 9, 10,
                       12, 11, 13, 15, 14, 17, 16, 19, 18, 20], dtype=float)
# Utility strictly decreasing in predicted place and crossing zero, so the sign
# handling in sign(u)*|u|^p and division by T is genuinely exercised.
U_SCORE = 6.0 - 0.5 * PRED_PLACE


def _rank_normal(s: np.ndarray) -> np.ndarray:
    """run.py rung A, verbatim: ordinal rank -> normal quantile, negated (higher = better)."""
    r = stats.rankdata(s, method="ordinal")
    return -stats.norm.ppf((len(s) - r + 0.5) / len(s))


def _pava(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators isotonic (nondecreasing) fit of a 1-D sequence."""
    blocks: list[list[float]] = []          # [block mean, block count]
    for v in y:
        mean, count = float(v), 1.0
        while blocks and blocks[-1][0] > mean:
            m, c = blocks.pop()
            mean, count = (m * c + mean * count) / (c + count), c + count
        blocks.append([mean, count])
    return np.concatenate([np.full(int(c), m) for m, c in blocks])


def _isotonic(s: np.ndarray) -> np.ndarray:
    """Isotonic regression of the score's ranks on the score (fitted values in row order)."""
    order = np.argsort(s, kind="stable")
    fitted_sorted = _pava(stats.rankdata(s, method="ordinal")[order].astype(float))
    out = np.empty(len(s))
    out[order] = fitted_sorted
    return out


def _transforms(s: np.ndarray) -> dict[str, np.ndarray]:
    """The five rung-A families at run.py's parameters (T=1 excluded: it is the identity)."""
    mean = s.mean()
    return {
        "temperature_0.5": s / 0.5,
        "temperature_2": s / 2.0,
        "temperature_4": s / 4.0,
        "power_0.5": np.sign(s) * np.abs(s) ** 0.5,
        "power_2": np.sign(s) * np.abs(s) ** 2.0,
        "variance_1.5": mean + 1.5 * (s - mean),
        "variance_2": mean + 2.0 * (s - mean),
        "rank_normal": _rank_normal(s),
        "isotonic": _isotonic(s),
    }


def test_per_race_monotone_transforms_preserve_order_and_metrics():
    assert len(set(U_SCORE.tolist())) == len(U_SCORE)   # distinct: strictly increasing applies
    base_rank = pred_rank(U_SCORE)
    base_order = np.argsort(-U_SCORE, kind="stable")
    base = race_metrics(POS, U_SCORE, CLS)
    # non-vacuity: the base prediction is neither perfect nor fully wrong, and its order
    # is not the finishing order, so equality below cannot pass trivially
    assert 0.0 < base["exact"] < 1.0 and base["mae"] > 0.0
    assert not np.array_equal(base_order, np.argsort(POS, kind="stable"))

    transforms = _transforms(U_SCORE)
    vecs = list(transforms.values())
    for i in range(len(vecs)):                          # families genuinely differ from each other
        for j in range(i + 1, len(vecs)):
            assert not np.allclose(vecs[i], vecs[j])

    # the harness path run.py uses (outcome_free tie-break + race_table) on a tiny frame
    frame = lambda score: U.outcome_free(
        pd.DataFrame(
            dict(race_id=1, season=2022, driverId=[f"d{i:02d}" for i in range(len(POS))],
                 pos=POS, classified=CLS, score=score)), "driverId")
    base_table = A.race_table(frame(U_SCORE)).iloc[0]

    for name, v in transforms.items():
        assert not np.array_equal(v, U_SCORE), name     # transform actually moved the scores
        assert np.array_equal(np.argsort(-v, kind="stable"), base_order), name
        assert np.array_equal(pred_rank(v), base_rank), name
        got = race_metrics(POS, v, CLS)
        assert got.keys() == base.keys(), name
        for k in base:                                  # bit-identical, not merely close
            assert got[k] == base[k], (name, k)
        row = A.race_table(frame(v)).iloc[0]
        for k in ("exact", "mae", "spearman", "win_hit"):
            assert row[k] == base_table[k], (name, k)

    # stored rung-A artifact, when the run folder is present: all ten transforms at 0.0
    metrics = ROOT / "methodologies/E4b_dispersion/results/20261212-0417_e4b_dispersion_dev/metrics.json"
    if metrics.exists():
        rows = json.loads(metrics.read_text(encoding="utf-8"))["rung_a"]
        assert len(rows) == 10 and all(r["max_abs_diff"] == 0.0 for r in rows)
