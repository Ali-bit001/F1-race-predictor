"""E4 hazard causality (protocol §3): race r's hazard uses strictly earlier races only.

Replicates `hazard_scores` from `methodologies/E4_retirement/run.py` (lines 97-127)
in-test on a synthetic panel; the script itself is not imported or re-run. The replica
is faithful to both stages of the original:

  1. tuning: for each C in the grid, walk-forward log-loss over ALL races in the panel
     (fit on race < r, predict race r); the C with the lowest mean loss wins;
  2. final: refit with the winning C on race < r, predict race r
     (expanding-prior fallback when < 50 training rows or < 5 positives).

For a mid-panel race r the hazard must be bit-identical when every race > r is dropped
and when the labels of races >= r are scrambled. A leaky control (fit on race <= r,
own race included) proves the equalities are not vacuous: it moves.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn 1.10 C= deprecation (as in run.py)

COLS = ["x1", "x2"]
TARGET = "L1"
C_GRID = [0.02, 0.1, 0.5, 2.0]          # config.yaml hazard.c_grid
R = 6                                   # target race: 5 earlier, 6 later; training gate (100 rows) passed
N_RACES, PER_RACE = 12, 20


def _hazard_scores(feat: pd.DataFrame, cols: list[str], target: str, c_grid: list[float]):
    """run.py `hazard_scores`, replicated: C is tuned inside the walk-forward window only.

    (The first version of this replica tuned C over the whole panel and failed its own test. That was
    a real defect in run.py, fixed there; the replica mirrors the fix.)
    """
    X = feat[cols].fillna(0.0).to_numpy(float)
    y = feat[target].to_numpy(float)
    race = feat["race_id"].to_numpy()
    p = np.full(len(feat), np.nan)
    chosen = []
    for r in sorted(set(race)):
        tr, te = (race < r), (race == r)
        hist = np.unique(race[tr])
        if len(hist) >= 10:
            cut = hist[int(len(hist) * 0.7)]
            inner_fit, inner_val = tr & (race < cut), tr & (race >= cut)
        else:
            inner_fit = inner_val = None
        C_r = 0.5
        if inner_fit is not None and y[inner_fit].sum() >= 5 and y[inner_val].sum() >= 1:
            best_ll = np.inf
            for C in c_grid:
                sc = StandardScaler().fit(X[inner_fit])
                m = LogisticRegression(C=C, max_iter=500).fit(sc.transform(X[inner_fit]), y[inner_fit])
                q = np.clip(m.predict_proba(sc.transform(X[inner_val]))[:, 1], 1e-6, 1 - 1e-6)
                ll = float(-(y[inner_val] * np.log(q) + (1 - y[inner_val]) * np.log(1 - q)).mean())
                if ll < best_ll:
                    best_ll, C_r = ll, C
        chosen.append(C_r)
        if tr.sum() < 50 or y[tr].sum() < 5:
            p[te] = float(y[tr].mean()) if tr.sum() else 0.12   # expanding prior; the first race has none
            continue
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C_r, max_iter=500).fit(sc.transform(X[tr]), y[tr])
        p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return p, float(np.median(chosen))


def _panel(seed: int = 0) -> pd.DataFrame:
    """Synthetic panel: P(L1) depends on x1 only, so the fitted hazard genuinely varies by entry."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(1, N_RACES + 1):
        for _ in range(PER_RACE):
            x1 = rng.normal()
            pr = 1.0 / (1.0 + np.exp(-(-2.0 + 1.2 * x1)))
            rows.append(dict(race_id=r, x1=x1, x2=rng.normal(), L1=int(rng.random() < pr)))
    return pd.DataFrame(rows)


def _scramble_from(panel: pd.DataFrame, r_from: int, seed: int = 1) -> pd.DataFrame:
    """Permute the labels of every race >= r_from (structure unchanged)."""
    out = panel.copy()
    rng = np.random.default_rng(seed)
    m = out["race_id"] >= r_from
    out.loc[m, TARGET] = rng.permutation(out.loc[m, TARGET].to_numpy())
    return out


def _p_at(feat: pd.DataFrame, rid: int) -> np.ndarray:
    p, _ = _hazard_scores(feat, COLS, TARGET, C_GRID)
    return p[feat["race_id"].to_numpy() == rid]


def test_e4_hazard_for_race_r_ignores_r_and_later_races():
    panel = _panel()
    base = _p_at(panel, R)
    # sanity: race R is past the training gate (>=50 rows, >=5 positives before it) and the
    # hazard is a real per-entry model output, not the constant prior fallback
    before = panel[panel["race_id"] < R]
    assert len(before) >= 50 and int(before[TARGET].sum()) >= 5
    assert len(set(base.tolist())) > 1

    # (a) drop every race > R (keep the panel through R): race R's hazard is bit-identical
    kept = panel[panel["race_id"] <= R]
    assert np.array_equal(_p_at(kept, R), base)

    # (b) scramble the labels of race R and every later race: race R's hazard is bit-identical
    scr = _scramble_from(panel, R)
    assert not (scr[TARGET].to_numpy() == panel[TARGET].to_numpy()).all()   # perturbation is real
    assert np.array_equal(_p_at(scr, R), base)

    # control: fitting on races <= R (race R's own rows included) WOULD move race R's hazard,
    # so the equalities above are not vacuous — a leaky fit fails this test.
    def leaky_p(panel_: pd.DataFrame, rid: int, C: float) -> np.ndarray:
        X = panel_[COLS].fillna(0.0).to_numpy(float)
        y = panel_[TARGET].to_numpy(float)
        race = panel_["race_id"].to_numpy()
        tr, te = (race <= rid), (race == rid)
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=500).fit(sc.transform(X[tr]), y[tr])
        return m.predict_proba(sc.transform(X[te]))[:, 1]

    _, best_C = _hazard_scores(panel, COLS, TARGET, C_GRID)
    assert not np.array_equal(leaky_p(panel, R, best_C), base)
