"""Plan-4 E0 five-band audit: band-splitting regression test (pitlane-tester).

Pins the property E0's `per_race_bands` relies on but no existing test covers:
the FIVE bands (1-3, 4-6, 7-10, 11-15, 16+) recompose (a) the repo's 3-band
`exact_by_band` values (1-3 direct; 4-6/7-10 -> 4-10; 11-15/16+ -> 11+) and
(b) the overall exact rate, when weighted by band entry counts.

Existing coverage stops at the 3-band helper (`test_plan3_decode.py`):
`test_exact_bands_partition_and_perfect` pins 3-band recomposition only. The
5-way split lives in `methodologies/E0_band_audit/run.py` (untracked) and was
previously verified only by E0's own runtime asserts. This test recomputes the
subdivision with plain loops (no E0 import) on a fixed synthetic race, so an
off-by-one at a cut (6/7 or 15/16) or a wrong band denominator fails here even
if E0's asserts are never run.
"""
import numpy as np
import pytest

from pitlane.plan3 import attribution as A

BANDS5 = {"exact_1_3": (1, 3), "exact_4_6": (4, 6), "exact_7_10": (7, 10),
          "exact_11_15": (11, 15), "exact_16p": (16, 10_000)}

# One synthetic race, 20 entries. Rows are in FINISHING order (pos = 1..20),
# as stored predictions are; `score` is a utility (higher = predicted better)
# with no ties. score = -predicted place, where the predicted places (by
# finishing position 1..20) are [1,3,2,5,4,6,8,7,9,10,12,11,13,15,14,17,16,19,18,20]:
# adjacent swaps plus two crossings into 4-6/7-10, so every band has both a
# hit and a miss (1-3: 1/3, 4-6: 1/3, 7-10: 2/4, 11-15: 1/5, 16+: 1/5).
POS = np.arange(1, 21, dtype=float)
SCORE = np.array([-1, -3, -2, -5, -4, -6, -8, -7, -9, -10,
                  -12, -11, -13, -15, -14, -17, -16, -19, -18, -20], dtype=float)
CLS = POS <= 15  # last five retired; all entries still scored, as in plan 3


def _hand_ranks(score):
    """Predicted places by hand: sort by score desc (no ties in this fixture)."""
    order = sorted(range(len(score)), key=lambda i: -score[i])
    rk = np.empty(len(score))
    for place, i in enumerate(order, start=1):
        rk[i] = place
    return rk


def _band_rate_loops(rk, pos, lo, hi):
    """Exact rate for actual places in [lo, hi], by explicit loop (no helper)."""
    hits = n = 0
    for r, p in zip(rk, pos):
        if lo <= p <= hi:
            n += 1
            hits += int(r == p)
    return (hits / n if n else float("nan")), n, hits


def test_five_bands_recompose_three_band_and_overall():
    rk_hand = _hand_ranks(SCORE)
    # cross-check the hand ranks against the repo ranking (no ties here)
    from pitlane.evaluation.metrics import pred_rank
    assert np.array_equal(rk_hand, pred_rank(SCORE))

    five = {}
    for name, (lo, hi) in BANDS5.items():
        rate, n, hits = _band_rate_loops(rk_hand, POS, lo, hi)
        five[name] = (rate, n, hits)

    # band sizes for a 20-car race
    assert [five[k][1] for k in BANDS5] == [3, 3, 4, 5, 5]

    b3 = A.exact_by_band(rk_hand, POS, CLS)
    # (a) 1-3 is the helper's band verbatim
    assert five["exact_1_3"][0] == pytest.approx(b3["exact_1_3"], abs=1e-12)
    # (a) 4-6 / 7-10 recompose 4-10 (count-weighted)
    rec410 = (five["exact_4_6"][2] + five["exact_7_10"][2]) / (five["exact_4_6"][1] + five["exact_7_10"][1])
    assert rec410 == pytest.approx(b3["exact_4_10"], abs=1e-12)
    # (a) 11-15 / 16+ recompose 11+
    rec11p = (five["exact_11_15"][2] + five["exact_16p"][2]) / (five["exact_11_15"][1] + five["exact_16p"][1])
    assert rec11p == pytest.approx(b3["exact_11p"], abs=1e-12)
    # (b) all five recompose the overall exact rate (denominator = all 20 entries)
    total_hits = sum(v[2] for v in five.values())
    assert total_hits / len(POS) == pytest.approx(float((rk_hand == POS).mean()), abs=1e-12)
    # the fixture must actually exercise hits and misses in every band group,
    # otherwise the recomposition asserts above would be vacuous
    assert total_hits > 0 and total_hits < len(POS)
    assert five["exact_4_6"][2] > 0 and five["exact_7_10"][2] > 0
    assert five["exact_11_15"][2] > 0 and five["exact_16p"][2] > 0
    assert five["exact_1_3"][2] < five["exact_1_3"][1]  # at least one miss up front
