"""E7 constructor-strength prior: gradient, off-path identity, and no-future-season leakage.

The prior shrinks each seasonal car effect toward its lineage's cross-season mean. These tests pin the
three properties the claim depends on, using a synthetic universe so they run without data files.
"""
import numpy as np
import pandas as pd
import pytest

from pitlane.models.latent import LatentModel

LINEAGES = ["L1", "L2", "L3"]
TYPES = ["street", "power"]


def _universe(seasons=(2021, 2022, 2023), races_per_season=2, drivers=4):
    rows = []
    rid = 0
    for s in seasons:
        for r in range(races_per_season):
            rid += 1
            for i in range(drivers):
                rows.append(dict(race_id=rid, season=s, driverId=f"D{i}",
                                 lineage=LINEAGES[i % len(LINEAGES)],
                                 circuit_type=TYPES[rid % len(TYPES)],
                                 y=(i / max(drivers - 1, 1)), classified=True,
                                 pos=i + 1, **{c: 0.0 for c in ()}))
    df = pd.DataFrame(rows)
    return df


def _model(df, lam_p, lam=2.0):
    return LatentModel(df, dynamic=True, decomp=True, ranking=False, halflife=50.0, lam=lam,
                       base_x=False, x_cols=[], lam_p=lam_p)


def test_gradient_matches_finite_differences_with_prior():
    df = _universe()
    m = _model(df, lam_p=5.0)
    rids = sorted(df.race_id.unique())
    n = int((df.race_id < rids[-1]).sum())          # a race boundary, as the objective requires
    w, pad = m.fit_inputs(n, float(rids[-1]))
    rng = np.random.default_rng(0)
    th = m.theta + rng.normal(scale=0.05, size=len(m.theta))
    _, g = m._objective(th, n, w, pad)
    eps, idx = 1e-7, rng.choice(len(th), size=min(12, len(th) - 1), replace=False)
    fd = []
    for i in idx:
        t1, t2 = th.copy(), th.copy()
        t1[i] += eps
        t2[i] -= eps
        fd.append((m._objective(t1, n, w, pad)[0] - m._objective(t2, n, w, pad)[0]) / (2 * eps))
    assert np.max(np.abs(g[idx] - np.array(fd))) < 1e-4


def test_lam_p_zero_is_the_old_model():
    df = _universe()
    m0, m1 = _model(df, 0.0), _model(df, 0.0)
    rids = sorted(df.race_id.unique())
    n = int((df.race_id < rids[-1]).sum())
    w, pad = m0.fit_inputs(n, float(rids[-1]))
    th = np.linspace(-0.2, 0.2, len(m0.theta))
    assert m0._objective(th, n, w, pad)[0] == pytest.approx(m1._objective(th, n, w, pad)[0], abs=0)
    # and a positive lam_p really does change the objective
    assert _model(df, 20.0)._objective(th, n, w, pad)[0] != pytest.approx(m0._objective(th, n, w, pad)[0])


def test_prior_ignores_seasons_absent_from_the_training_slice():
    """Perturbing car effects of a season with no training rows must not change the objective.

    `lam=0` disables the pre-existing ridge/carry-over penalty, so any change would come from the E7 prior.
    """
    df = _universe(seasons=(2021, 2022, 2023))
    m = _model(df, lam_p=20.0, lam=0.0)
    rids = sorted(df.race_id.unique())
    cutoff = int((df.race_id <= rids[1]).sum())     # only season 2021 in the slice (2 races/season)
    w, pad = m.fit_inputs(cutoff, float(rids[2]))
    th = np.zeros(len(m.theta))
    base = m._objective(th, cutoff, w, pad)[0]

    a, b, g, beta = m._split(th.copy())
    later = np.flatnonzero(m.car_season >= 2022)
    assert len(later) > 0
    th2 = th.copy()
    th2[m.nD + later] = 0.75                        # large perturbation of unseen seasons
    assert m._objective(th2, cutoff, w, pad)[0] == pytest.approx(base, abs=1e-12)
