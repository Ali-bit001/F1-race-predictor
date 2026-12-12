"""E4 expected-place decoder coherence (protocol §4), aligned with the corrected decoder.

The protocol's literal rule "a car with p = 0 must keep its champion place" cannot hold together with
any retirement reordering: if the car ahead is certain to retire, everyone behind moves up a place in
expectation. Two real defects were also found and fixed in the decoder while this test was written:
finisher ranks were scaled so that E[place] fell below 1, and tied probabilities were ranked by input
row order — which is the finishing order, i.e. leakage.

Properties actually required, asserted here:
  1. the output is a permutation of all entries — nobody dropped, nobody duplicated;
  2. with p = 0 everywhere the champion order is reproduced exactly;
  3. E[place] is bounded to [1, n] for every entry and probability vector;
  4. entries with p = 0 keep their relative order;
  5. a constant hazard does not resolve ties by row order (outcome-free tie-break on driverId).

Formula under test (methodologies/E4_retirement/run.py, `expected_place`):
    n_fin    = clamp(round(sum(1 - p)), 1, n)
    rank_fin = 1 + (rank(u) - 1) * (n_fin - 1) / (n - 1)
    rank_ret = rank of -p, driverId ties
    E[place] = (1 - p) * rank_fin + p * (n_fin + (n - n_fin) * rank_ret / n)
"""
import numpy as np

from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import decode as DEC

DRIVERS = np.array(["A", "B", "C", "D", "E"])
SCORES = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
CHAMPION_PLACE = pred_rank(SCORES)                     # [1, 2, 3, 4, 5]


def _expected_place(u: np.ndarray, p: np.ndarray, key=None) -> np.ndarray:
    u, p = np.asarray(u, float), np.asarray(p, float)
    n = len(u)
    n_fin = float(min(max(float(np.round((1.0 - p).sum())), 1.0), n))
    rk = pred_rank(u)
    fin_rank = 1.0 + (rk - 1.0) * ((n_fin - 1.0) / (n - 1.0)) if n > 1 else np.ones(n)
    r = pred_rank(DEC.break_ties(-p, key))
    e_ret = n_fin + (n - n_fin) * (r / n)
    return (1.0 - p) * fin_rank + p * e_ret


def _decode_places(u: np.ndarray, drivers: np.ndarray, p: np.ndarray) -> np.ndarray:
    util = DEC.break_ties(-_expected_place(u, p, drivers), drivers)
    return pred_rank(util)


def test_decoder_is_a_bounded_permutation():
    n = len(DRIVERS)
    p_cases = {
        "all_zero": np.zeros(n),
        "uniform_0.2": np.full(n, 0.2),
        "only_A_certain_retiree": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        "only_E_certain_retiree": np.array([0.0, 0.0, 0.0, 0.0, 1.0]),
        "front_loaded": np.array([0.9, 0.1, 0.0, 0.0, 0.0]),
        "back_loaded": np.array([0.0, 0.0, 0.0, 0.1, 0.9]),
        "all_certain_retirees": np.ones(n),
        "mixed": np.array([0.05, 0.35, 0.15, 0.55, 0.25]),
    }
    for name, p in p_cases.items():
        got = _decode_places(SCORES, DRIVERS, p)
        assert len(got) == n and len(set(got.tolist())) == n, name
        assert np.array_equal(np.sort(got), np.arange(1, n + 1.0)), name
        e = _expected_place(SCORES, p, DRIVERS)
        assert np.all(e >= 1.0 - 1e-9) and np.all(e <= n + 1e-9), (name, e)

    # p = 0 everywhere reproduces the champion exactly
    assert np.array_equal(_decode_places(SCORES, DRIVERS, np.zeros(n)), CHAMPION_PLACE)


def test_p_zero_entries_keep_relative_order():
    """A p = 0 car is never penalised relative to another p = 0 car, whatever the others do."""
    for others in (np.array([0.9, 0.1, 0.0, 0.0]), np.array([0.0, 0.0, 0.9, 0.1]),
                   np.array([0.5, 0.5, 0.5, 0.5])):
        p = np.concatenate([[0.0], others])               # entry A has p = 0
        e = _expected_place(SCORES, p, DRIVERS)
        zero = np.flatnonzero(p == 0.0)
        assert np.array_equal(np.argsort(e[zero]), np.argsort(-SCORES[zero]))

    # front-loaded hazard: the p = 0 cars keep their order among themselves
    p = np.array([0.9, 0.1, 0.0, 0.0, 0.0])
    e = _expected_place(SCORES, p, DRIVERS)
    assert e[2] < e[3] < e[4]


def test_constant_hazard_is_outcome_free():
    """With a constant hazard the decoded order must depend on driverId, never on input row order."""
    p = np.full(len(DRIVERS), 0.2)
    base = _decode_places(SCORES, DRIVERS, p)
    perm = np.array([4, 3, 2, 1, 0])                       # reverse the row order
    got = _decode_places(SCORES[perm], DRIVERS[perm], p)
    by_driver = dict(zip(DRIVERS[perm], got))
    assert [by_driver[d] for d in DRIVERS] == base.tolist()
