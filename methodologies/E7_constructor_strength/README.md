# E7 — constructor-strength challenger

**Status:** done (dev, exploratory). **Verdict: FAIL** — no credible improvement; champion retained.

## Hypothesis

A7 found persistent constructor-level bias among classified finishers (7/10 lineages Holm-significant,
same sign across seasons). Hypothesis: the likelihood under-states persistent constructor differences
because each `b[lineage, season]` is learned from one season and shrunk toward zero (or the previous
season), so a lineage's persistent level is re-learned from little data every year.

## Method

One additive penalty in `src/pitlane/models/latent.py` (`lam_p`, default 0 = old model, bitwise):

```
penalty += lam_p · Σ_lineage Σ_season ( b[l,s] − mean_s b[l,·] )²
```

- Residuals sum to zero, so `d/db = 2·lam_p·(b − mean)` exactly; verified against finite differences.
- The mean is taken over seasons **present in the training slice** only (`car_season` mask), so no future
  season can enter. Pinned by `tests/test_e7_constructor_prior.py`.
- Fitted with the existing `finishers_only=True` switch, so retirement rows never contribute.
- Fixed grid `lam_p ∈ {2, 5, 20, 50}`; two control arms (`plain`, `fin`).

## Results (dev, 66 races, walk-forward refit every race)

| Variant | exact | MAE | ρ |
|---|---|---|---|
| `plain` (cell 111) | 0.1379 | 3.3650 | 0.6451 |
| `fin` (finishers-only) | 0.1579 | 3.3005 | 0.6465 |
| `chall_p2` | 0.1541 | 3.3144 | 0.6454 |
| `chall_p5` | **0.1594** | 3.3128 | 0.6442 |
| `chall_p20` | **0.1594** | 3.3356 | 0.6409 |
| `chall_p50` | 0.1586 | 3.3463 | 0.6389 |

Paired vs the **finishers-only control** (the honest contrast — it isolates `lam_p`):

| Variant | exact | MAE | ρ |
|---|---|---|---|
| p2 | −0.39 pts [−0.78, 0.00] | **−0.014 [−0.026, −0.003]** | −0.0011 |
| p5 | +0.14 pts [−0.77, +1.13] | −0.012 [−0.031, +0.006] | **−0.0023 [−0.0044, −0.0004]** |
| p20 | +0.14 pts [−1.09, +1.44] | **−0.035 [−0.064, −0.007]** | **−0.0056 [−0.0092, −0.0021]** |
| p50 | +0.07 pts [−1.26, +1.41] | **−0.046 [−0.079, −0.013]** | **−0.0076 [−0.0120, −0.0034]** |

Every positive exact estimate has an interval including 0; three of four λ make MAE and ρ **significantly
worse**. Season split for the best arm (p20): 2021 **+4.3 pts**, 2022 −0.2, 2023 −1.7 — sign-unstable.

## The finding that matters more than the challenger

**The base model no longer reproduces on the rebuilt data.** `plain` gives exact 0.1379 against the stored
`latent_111` 0.1397, with a max per-race difference of **0.116** and winner hit −19.7 pts. The only change
to the data was the re-ingestion in this session. So:

- comparisons against the *stored* champion are confounded by the data rebuild, and the +0.82 pts exact
  seen "vs champion" [−1.70, +3.42] is not interpretable as a model effect;
- the rebuild shifts dev results by ~1.3 pts exact and ~0.13 MAE on an unchanged model — an independent
  quantification of the freeze/data divergence already blocking the holdout.

## Leakage checks

Finishers-only enforced by the existing switch; walk-forward refit before every race; the prior's mean is
masked to training seasons (test); `lam_p = 0` is bitwise the old model (test); analytic gradient matches
finite differences (test, 3 passing). No holdout row was read; `race_id ≤ 203` asserted.

## Decision

**FAIL.** The prior does not improve the order: it buys at most 0.14 points of exact rate inside the noise
and pays with MAE and ρ regressions that are outside it. Champion retained; no further tuning. Per the
protocol's gate, the tester and skeptic passes were **not** run — the experiment failed before that stage.

## Files

`src/pitlane/models/latent.py` (one optional penalty, default off), `methodologies/E7_constructor_strength/
{README.md,config.yaml,run.py,results/20261212-0730_e7_constructor_dev/}`, `tests/test_e7_constructor_prior.py`.
