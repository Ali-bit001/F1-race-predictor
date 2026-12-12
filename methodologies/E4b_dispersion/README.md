# E4b — dispersion calibration (post-hoc, exploratory)

**Status:** in progress
**Plan reference:** `docs/plans/plan-4.md` §7 (D0 gate) and the E4b protocol
**Factors:** none — this is a post-hoc recalibration of the existing champion's stored out-of-sample scores

## Hypothesis

D0 found a systematic front/back bias (front teams over-rated by ~1.4–2.0 places per row, back teams
under-rated by ~1.3–1.8) in every season. If that bias is a *calibration* defect, a lightweight
correction should improve exact-position accuracy and MAE, especially for back-field finishers.

## The invariance result (stated before running)

Order metrics — exact, MAE, Spearman ρ, winner hit, band rates — are functions of the predicted
**order** only. The champion's order is the ranking of its score vector. Therefore any per-race
strictly increasing transform of the score (temperature, power, variance expansion, z-score,
rank→normal, isotonic) leaves the order unchanged and moves those metrics by **exactly 0**.

That is why rung A is a falsification check, not a hope: a non-zero result would mean the harness is
not ranking what we think. The bias D0 measured is a *location* error per car, so only a correction
that changes the ordering can address it — rungs B (band offsets) and C (lineage offsets), both fitted
walk-forward on strictly earlier races.

## Method

- Input: the champion's stored dev predictions (66 races, 1,311 entries) and the stored baselines. No
  model is refitted; nothing outside dev is read (`race_id <= 203`, asserted).
- **A:** apply each monotone transform per race; assert the predicted order is identical; report the max
  metric difference.
- **B:** for scored race *r*, estimate a shrunken mean residual per predicted band from races < *r*,
  `offset_c = Σresidual / (n_c + λ)`, residual = predicted place − actual place; adjust
  `utility = −predicted_place + offset`, re-rank with `driverId` ties. λ ∈ {1, 5, 20, 50}.
- **C:** identical construction, grouped by `lineage` instead of band. Offsets are data, never
  constants; they are exported so the correction is auditable.

## Leakage notes

Calibration for race *r* uses only races strictly before *r*; the scored race never enters its own
offset. No 2024–26 race is read. No feature is recomputed — the champion's scores are already
out-of-sample per race.

## Results

Run `results/20261212-0432_e4b_dispersion_dev`. Full report: `results/plan4/E4B_REPORT.md`.
**Verdict: FAIL — champion retained.**

| Rung | Best variant | exact | MAE | ρ | winner |
|---|---|---|---|---|---|
| champion | — | 0.1512 | 3.2358 | 0.6632 | 0.636 |
| A (monotone) | any | 0.0000 diff | 0.0000 | 0.0000 | 0.0000 |
| B (bands) | λ=50 | −0.33 pts | −0.019 | +0.0001 | 0.000 |
| C (lineage) | λ=5 | +0.60 pts [−1.50, +2.81] | −0.104 [−0.160, −0.047] | −0.0136 [−0.0214, −0.0056] | −0.030 |
| C finishers-only (diagnostic) | λ=5 | **0.1435** | — | — | — |

## What we learned

- **Dispersion calibration cannot exist in this architecture.** Ten per-race monotone transforms of the
  champion score leave every order metric identical to 0.0, because the order *is* the ranking. The
  compression D0 measured is a location error per car, not a spread error.
- Band offsets (B) are worse on every rung. Shrunken lineage offsets (C) buy +0.6 points of exact rate and
  pay with worse MAE, worse ρ, a worse winner hit and a worse back-field rate; dropping one race leaves
  +0.23 points. The exact interval includes 0.
- The failure is informative: it rules out the whole "make the distribution look right" family, which was
  the most natural reading of D0's compression finding.

## Open questions

Only a mechanism that changes *which* entries are ranked — the retirement channel (E4) — remains
unexplored. Confirmation, if any, requires the pre-registered holdout test at n ≥ 40.
