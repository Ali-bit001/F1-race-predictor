# E3 — Offline matrix recalibration (one global temperature on the stored S3 matrices)

**Status:** done (dev, post-hoc, exploratory)
**Plan reference:** docs/plans/plan-4.md §1, §3 E3 (acceptance: gain with CI; RPS reported; failure: cannot exceed 16.54%)
**Factors:** F1 dynamic = n/a · F2 decomposition = n/a · F3 ranking = recalibration + decoding of the frozen plan-2 S3 simulator output

> Exploratory only. This is a post-hoc transformation of matrices that were already scored on the
> same 66 dev races. It is **not a finding** and carries no decision weight (plan-4 §3, §5).
> The only clean test is the fresh holdout; nothing here was scored on 2024–26.

## Hypothesis

The stored plan-2 S3 matrix assigns 11.78% mass to the grid slot where 16.38% is realised
(plan-4 §1), and its own expected exact rate (14.90%) is already below grid order's realised
16.38% (0.1638), so no decoder of the uncalibrated matrix can reach grid. If sharpening the
matrix with one global temperature moves mass onto the grid slot, D0/D2 decoded from the
tempered matrix should raise the exact rate toward/above grid **on races the temperature
never saw (2022–23)**, without damaging RPS. Failure (plan-4 §3): the recalibrated exact
rate cannot exceed the 16.54% in-sample blend number / its interval vs grid includes 0.

## Method

Stored inputs only — no simulator refit, no ingestion:

| Artifact | Content |
|---|---|
| `methodologies/M17_decoding/results/20261116-2028_m17_D0_dev/position_matrices.npz` | 66 dev races keyed by `race_id`, 20×20 (19×19 for 19-entry races), doubly stochastic, 1,000 draws |
| `methodologies/M17_decoding/results/20261116-2028_m17_D0_dev/predictions.parquet` | entry metadata (`pos`, `grid`, `driverId`, `classified`, `season`), row-aligned with the matrices |

Alignment is verified in `run.py`: stored `score` equals −E[position] of the stored matrix
(max diff 0.0 over all 1,311 entries), every matrix is doubly stochastic, and `pos` is a
permutation 1..n per race. Row order is finishing order (the outcome) and is **never** used
for ranking: every tie-break keys on `driverId`.

**Tempering:** `P' ∝ P^(1/T)` per row, one global `T`, computed in log space so zero cells
stay zero and no row underflows to all-zero. `T = 1` is the stored matrix.

**Fit/eval split (the point of the exercise):**

- **Fit block: 2021 only** (22 races, 437 entries).
- **Primary eval block: 2022–23** (44 races) — out-of-sample for `T`.
- **All-dev (66 races)** is reported separately and labelled **optimistic**: it contains the
  fit block.
- The 2021 read is in-sample for `T` and is shown only to expose what the fit did.

**How `T` is fitted — and why it is not the moment rule.** The E3 brief's rule ("choose `T`
so predicted mean grid-slot mass equals the realised rate on the fit block") has **no
solution on 2021**: as `T → 0` the tempered slot mass tends to the share of drivers whose
grid slot is a (tied) row-argmax of `P`, which on 2021 is **0.2174 pooled**, below the
realised 2021 rate **0.2288**. Tempering can never put enough mass on the 2021 grid slot
because in 2021 the realised slot hits often had their grid cell outside the row's argmax.
`T` is therefore fitted by maximising the Bernoulli log-likelihood of the realised
grid-slot indicator under the tempered slot probabilities on 2021 entries (pooled; the
mean-of-races variant gives 0.68735 vs 0.68737 — immaterial). This is the proper-scoring
analogue of the same calibration target, and the shortfall is reported in the table below
rather than hidden. **Fitted `T = 0.687372`** (slot NLL 0.5642 vs 0.5718 at `T = 1`).

**Decoders (outcome-free):** D0 = sort by −E[position] of the (tempered) matrix
(`decode_d1(P, driverId)`); D2 = assignment maximising summed exact-place probability
(`decode_d2(P, driverId)`, `driverId` tie key per the E3 brief). Grid order =
`grid_utility(grid, driverId)`. At `T = 1` these reproduce M17 exactly (D0_free 0.1357,
D2 0.1390, grid_free 0.1638; see reproduction checks in `metrics.json`).

**Metrics:** mean per-race exact rate, bands 1–3 / 4–10 / 11+ via
`pitlane.plan3.attribution.exact_by_band` (share of entries whose *actual* place is in the
band predicted exactly there), and RPS (`pitlane.evaluation.metrics.rps_score`) of the
tempered matrix. RPS is a property of the matrix, not the decoder — it is identical for
D0/D2 at the same `T`, and the grid row's RPS merely repeats the matrix's (grid has no
probabilities of its own; not interpreted). Paired gains use `attribution.paired_gain`
(10,000 resamples, seed 0), positive = candidate better.

**Blend diagnostic:** the M17 grid blend `(1−w)·P + w·(point mass at grid slot)`, `w = 0.20`,
decoded with D2 (`calibration.blend_with_grid` + `decode_d2`, driverId ties), now **with
paired 95% CIs** — the M17 README reports 16.54% at `w = 0.20` with no interval. Note `w`
itself was picked in-sample on all-dev by M17, so even the 2022–23 blend read below is
descriptive, not clean out-of-sample evidence for the blend.

## Leakage notes

- **No simulator refit.** The matrices are the frozen plan-2 S3 output stored by M17; every
  entry's pre-race inputs were fixed before its race (plan-2 walk-forward protocol). E3
  applies a race-independent algebraic transform and decoders that use only the matrix,
  the starting grid (known at the start) and `driverId` for ties.
- **`T` is fitted on 2021 only**, using 2021 outcomes (the realised grid-slot indicator).
  That is legal for 2022–23 scoring but makes the 2021 and all-dev reads in-sample —
  hence the explicit labelling above. No 2022–23 outcome influences `T`, the bounds
  `[0.02, 3.0]`, or any other choice; the moment-vs-MLE fallback was decided by the 2021
  support calculation alone.
- **No test-block tuning.** No 2024–26 (third-look/test) race, matrix or outcome is read
  anywhere in `run.py`; there is nothing to tune on and nothing was.
- Residual post-hoc leakage is selection-level: the whole E3 idea was motivated by dev
  diagnostics (the 11.78% vs 16.38% gap) computed on these same 66 races, and `w = 0.20`
  for the blend was selected on all-dev by M17. That is why this carries no decision weight.

## How to run

```
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe methodologies\E3_matrix_calib\run.py --config methodologies\E3_matrix_calib\config.yaml
```

Writes `results/20261212-0336_e3_matrix_calib_dev/` (`config.yaml`, `metrics.json`,
`per_race_metrics.csv`, `grid_slot_mass.csv`, `predictions.parquet`, `paired_gains.csv`,
`blend_w020_per_race.csv`, `git_commit.txt`). `predictions.parquet` holds all five variants
(`D0_base`, `D0_cal`, `D2_base`, `D2_cal`, `grid`) so every number below can be recomputed
from the file with `race_table` (RPS excepted — it needs the matrix/`grid_slot_mass.csv`).

## Results

Run `20261212-0336_e3_matrix_calib_dev`. Fitted temperature (2021 only): **T = 0.687372**.
Reproduction at `T = 1`: slot mass 0.1178 pooled vs 0.1640 realised; D0_free exact 0.1357;
D2 0.1390; grid_free 0.1638 — all match M17/plan-4 §1 (stored D0 plan-2 convention 0.1357,
grid 0.1638). Exact rates are mean per-race rates; gains are paired per-race bootstrap
(10,000 resamples, seed 0).

### Grid-slot mass: predicted before → after vs realised (pooled; mean-of-races in `metrics.json`)

| Block | Role | T = 1 | T = 0.687372 | Realised |
|---|---|---|---|---|
| 2021 (22) | fit (in-sample) | 0.1228 | 0.1433 | 0.2288 |
| 2022–23 (44) | **primary eval** | 0.1152 | **0.1333** | 0.1316 |
| All-dev (66) | optimistic (contains fit block) | 0.1178 | 0.1367 | 0.1640 |

On 2021 no temperature can match the realised rate (ceiling 0.2174 < 0.2288, see Method);
the fitted `T` closes only part of that gap. On the held-out 2022–23 block it lands the
slot mass almost exactly on the realised rate (0.1333 vs 0.1316) — an out-of-sample
observation, not a fit: 2022–23 needed far less sharpening than 2021 did.

### Exact rate and bands, before vs after (mean per-race rates)

| Block | Variant | exact | 1–3 | 4–10 | 11+ | RPS |
|---|---|---|---|---|---|---|
| 2021 (fit) | D0 base → cal | 0.1435 → 0.1391 | 0.2121 → 0.1818 | 0.1494 → 0.1494 | 0.1192 → 0.1192 | 0.1170 → 0.1185 |
| 2021 (fit) | D2 base → cal | 0.1532 → 0.1510 | 0.1515 → 0.1515 | 0.1558 → 0.1623 | 0.1520 → 0.1429 | 0.1170 → 0.1185 |
| 2021 (fit) | grid | 0.2285 | 0.4394 | 0.2273 | 0.1657 | — |
| **2022–23 (eval)** | **D0 base → cal** | **0.1318 → 0.1421** | 0.3106 → 0.3182 | 0.1364 → 0.1494 | 0.0735 → 0.0828 | 0.1221 → 0.1249 |
| **2022–23 (eval)** | **D2 base → cal** | **0.1319 → 0.1364** | 0.3485 → 0.3485 | 0.1104 → 0.1169 | 0.0813 → 0.0856 | 0.1221 → 0.1249 |
| **2022–23 (eval)** | **grid** | **0.1315** | 0.3182 | 0.1136 | 0.0879 | — |
| All-dev (optimistic) | D0 base → cal | 0.1357 → 0.1411 | 0.2778 → 0.2727 | 0.1407 → 0.1494 | 0.0887 → 0.0949 | 0.1204 → 0.1228 |
| All-dev (optimistic) | D2 base → cal | 0.1390 → 0.1413 | 0.2828 → 0.2828 | 0.1255 → 0.1320 | 0.1049 → 0.1047 | 0.1204 → 0.1228 |
| All-dev (optimistic) | grid | 0.1638 | 0.3586 | 0.1515 | 0.1138 | — |

### Paired gains (points; 95% bootstrap CI; positive = candidate better)

| Contrast | 2021 fit (in-sample) | **2022–23 eval (primary)** | All-dev (optimistic) |
|---|---|---|---|
| D0_cal vs grid (exact) | −8.94 [−16.50, −2.78] | **+1.06 [−1.79, +3.83]** | −2.27 [−5.55, +0.76] |
| D2_cal vs grid (exact) | −7.75 [−16.36, −0.66] | **+0.49 [−2.39, +3.36]** | −2.26 [−5.85, +0.93] |
| D0_cal vs D0_base (exact) | −0.44 [−1.82, +0.71] | **+1.03 [+0.22, +1.94]** | +0.54 [−0.22, +1.29] |
| D2_cal vs D2_base (exact) | −0.23 [−1.82, +0.91] | **+0.45 [−0.25, +1.25]** | +0.22 [−0.53, +0.91] |
| D2_cal vs D0_cal (exact) | +1.18 [−2.05, +4.41] | −0.57 [−3.39, +2.16] | +0.02 [−2.20, +2.15] |
| Tempered vs base (RPS, + = better) | −0.0015 [−0.0051, +0.0013] | **−0.0028 [−0.0042, −0.0014]** | −0.0024 [−0.0038, −0.0010] |

Against plan-4 §2's dev gate (point estimate ≥ grid and ≥ +1.0 point vs grid): on the
primary 2022–23 block D0_cal is +1.06 pts vs grid — at the gate threshold as a point
estimate — but the interval includes 0, and on all-dev (the gate's stated block) both
calibrated decoders sit **below** grid (−2.27 / −2.26 pts). By the §3 E3 failure wording
("cannot exceed 16.54%"): all-dev calibrated exact (0.1411 / 0.1413) is far below 0.1654;
only the in-sample blend diagnostic (below) exceeds it, with an interval covering 0 vs grid.

### M17 grid-blend diagnostic, w = 0.20, with the CI M17 did not report

D2 on `(1−w)·P + w·(grid point mass)`, driverId ties. M17 (key=None row-content ties)
reported 16.54% all-dev; with driverId ties it is 16.62%.

| Block | blend exact | vs D2_base (pts) | vs grid (pts) |
|---|---|---|---|
| 2021 (22) | 0.2262 | +7.30 [+0.23, +15.98] | −0.23 [−1.36, +0.68] |
| 2022–23 (44) | 0.1362 | +0.42 [−2.40, +3.19] | +0.47 [−0.00, +1.17] |
| All-dev (66) | 0.1662 | +2.72 [−0.40, +6.23] | +0.24 [−0.30, +0.79] |

The blend's apparent all-dev edge over grid (+0.24 pts) is concentrated in 2021's
grid-order strength and is indistinguishable from 0; on 2022–23 it is +0.47 pts with the
interval just touching 0. Since `w = 0.20` was itself selected on all-dev, none of this is
out-of-sample evidence for the blend — with intervals attached, the M17 diagnostic reads
as parity with grid at best, not a beat.

## What we learned

- **Verdict: parity (undetermined vs grid) — recalibration does not beat grid order.**
  On the only honest block (2022–23, `T` fitted on 2021 only), D0_cal is +1.06 pts vs grid
  [−1.79, +3.83] and D2_cal +0.49 [−2.39, +3.36]: point estimates above grid, intervals
  covering 0. On all-dev both remain ~2.3 pts **below** grid (0.1638), because 2021 grid
  order (0.2285) is unreachable by any tempering of this matrix. Neither "beats grid" nor
  a significant loss can be claimed on 2022–23 — hence parity/undetermined, and a failure
  by the §3 criterion (interval includes 0; all-dev cannot exceed 16.54%).
- The calibration itself transfers better than the exact rate: the 2021-fitted `T` puts
  2022–23 slot mass at 0.1333 vs 0.1316 realised (from 0.1152). But slot-mass calibration
  is not exact-rate gains: tempering mostly reshuffles within-row mass, D0's ordering
  changes little (2022–23 D0 +1.03 pts [+0.22, +1.94] vs its own base is the one interval
  excluding 0 — the recalibration helps D0 relative to *itself*), and D2 barely moves.
- The moment rule in the brief is infeasible on the fit block (2021 ceiling 0.2174 <
  realised 0.2288): the 2021 grid-slot shortfall is not a pure sharpness problem. Any
  future "calibrate to slot mass" design must check the `T → 0` support ceiling first.
- RPS gets measurably worse under the fitted temperature on 2022–23 (−0.0028
  [−0.0042, −0.0014]; 0.1221 → 0.1249): sharpening buys slot mass at the cost of the full
  distribution. The exact-rate point gain is paid for in probability quality — exactly
  the trade plan-4 §5 warns about — so even the parity read is not free.
- The blend diagnostic with CIs deflates the M17 number: 16.62% all-dev is +0.24 pts vs
  grid [−0.30, +0.79], and its 2022–23 read (+0.47 [−0.00, +1.17]) inherits `w`'s
  in-sample selection. The blend is grid-order in disguise where grid is strong (2021)
  and adds little where it is not.

## Open questions / next tries

- None within E3's scope (one global `T`; no second parameter, no per-band temperatures —
  per plan-4 §3 E3 is the single-temperature offline check). If matrix recalibration is
  ever carried forward, it needs the fresh holdout (`T4`, n ≥ 40) with `T` re-fitted on
  pre-holdout races only; dev cannot resolve a ~1-pt effect (plan-4 §2, §5).
- The structural finding stands (M17): the fix for grid-slot attachment is in the simulator
  (noise/stickiness fitted on exact-slot loss, retirement channel — plan-4 E4), not in a
  post-hoc temperature. Tempering cannot create mass where the row argmax is elsewhere.
