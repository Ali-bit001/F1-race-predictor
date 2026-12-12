"""E4 expected-place decoder coherence (protocol §4): permutation, no drop/dup, p=0 keeps champion place.

Replicates the formula from `expected_place` / `decode` in
`methodologies/E4_retirement/run.py` (lines 139-163) in-test on a synthetic race;
the script itself is not imported or re-run:

    rk       = pred_rank(u)                                  # champion place if the car finishes
    n_fin    = max(1, round(sum(1 - p)))                     # expected number of finishers
    ret_rank = pred_rank(-p)                                 # 1 = most likely to retire
    e_ret    = n_fin + (ret_rank + 1) / 2
    E[place] = (1 - p) * rk + p * e_ret
    utility  = -E[place], ties broken by driverId (DEC.break_ties); decoded place = pred_rank(utility)

The protocol's coherence rules (§4): "the decoder must produce a permutation of all entries; every
entry appears exactly once; a car with p = 0 must keep its champion place."
"""
import numpy as np
import pandas as pd

from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import decode as DEC

# One synthetic race: champion utility order A > B > C > D > E (scores strictly decreasing).
DRIVERS = np.array(["A", "B", "C", "D", "E"])
SCORES = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
CHAMPION_PLACE = pred_rank(SCORES)                     # [1, 2, 3, 4, 5]


def _expected_place(u: np.ndarray, p: np.ndarray) -> np.ndarray:
    """run.py `expected_place`, replicated exactly (numpy core; the script wraps it in a Series)."""
    u = np.asarray(u, float)
    p = np.asarray(p, float)
    rk = pred_rank(u)                                  # where the car finishes if it finishes
    n_fin = max(1.0, float(np.round((1.0 - p).sum())))
    ret_rank = pred_rank(-p)                           # 1 = most likely to retire
    e_ret = n_fin + (ret_rank + 1.0) / 2.0
    return (1.0 - p) * rk + p * e_ret


def _decode_places(u: np.ndarray, drivers: np.ndarray, p: np.ndarray) -> np.ndarray:
    """run.py `decode` with lam=None: utility = -E[place], DEC.break_ties on driverId; place = pred_rank."""
    util = -_expected_place(u, p)
    util = DEC.break_ties(util, drivers)
    return pred_rank(util)


def test_e4_decoder_permutation_and_p0_keeps_champion_place():
    n = len(DRIVERS)
    # --- permutation / no drop / no duplicate, across hazard shapes -------------------------------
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
        assert len(got) == n and len(set(got.tolist())) == n, name          # nobody dropped or duplicated
        assert np.array_equal(np.sort(got), np.arange(1, n + 1.0)), name    # a permutation of 1..n

    # --- p = 0 everywhere is the identity (champion ordering unchanged) ---------------------------
    assert np.array_equal(_decode_places(SCORES, DRIVERS, np.zeros(n)), CHAMPION_PLACE)

    # --- a p = 0 entry keeps its champion place, others held at p = 0.2 ---------------------------
    # (with a single zero, probe-verified on this fixture: C keeps 3, A keeps 1, E keeps 5)
    for i in range(n):
        p = np.full(n, 0.2)
        p[i] = 0.0
        got = _decode_places(SCORES, DRIVERS, p)
        assert np.array_equal(np.sort(got), np.arange(1, n + 1.0))
        assert got[i] == CHAMPION_PLACE[i], (DRIVERS[i], got.tolist())

    # --- the general coherence rule: EVERY p = 0 entry keeps its champion place -------------------
    # Front-loaded hazard: the champion's favourite is (near-)certain to retire, everyone else
    # is a certain finisher. The three p=0 cars must stay at places 3, 4, 5.
    p = np.array([0.9, 0.1, 0.0, 0.0, 0.0])
    got = _decode_places(SCORES, DRIVERS, p)
    assert np.array_equal(np.sort(got), np.arange(1, n + 1.0))               # still a permutation
    for i in (2, 3, 4):
        assert got[i] == CHAMPION_PLACE[i], (DRIVERS[i], got.tolist())
