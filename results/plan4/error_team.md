# D0-team — constructor/lineage-level error analysis (read-only)

Work package D0 (constructor level) of `docs/plans/plan-4.md` / f1-accuracy-research-plan §2.
Nothing was fitted or retrained; `src/`, leaderboards, `attribution.csv` and `experiments/LOG.md`
were not touched. All numbers below are descriptive recomputations over stored predictions.

## Sources and method

- Dev (`final`, 66 races 2021–23):
  `methodologies/P3_final/results/20261118-0705_p3_final_model_dev/predictions.parquet` (n=1,311 rows).
- Third look, descriptive only (`final`, 68 races 2024–26, rounds 1–20 in 2026):
  `methodologies/P3_final/results/20261118-1407_p3_R15_score/predictions.parquet`, model=`final` (n=1,384 rows).
  Per-race-mean exact rate reproduces plan-4 E0 exactly (dev model 0.1512, grid 0.1586; third model 0.1414, grid 0.1627),
  which verifies the ranking procedure below.
- Outcome-free ranks: `pitlane.plan3.runutil.outcome_free(preds, "driverId")`, then rank 1 = highest score
  within race. Signed rank error = `pred_rank − pos` (negative = predicted too high / under-rated by the model…
  precisely: a negative value means the model placed the car *ahead* of its finish, i.e. the car is over-rated).
  Convention used here: **negative bias = over-rated** (predicted better than achieved); **positive bias = under-rated**
  (predicted worse than achieved). MAE share = Σ|error| of the cell / 8,572 (total Σ|error| over n=2,695 rows).
- Stored strengths: `results/plan3/strengths.csv` (`quali_in`, car kind, season-end snapshots — in-sample descriptions,
  per A5 README) and `results/plan3/cars_final_fit.csv` (final fit through 2026 R20; snapshot vs final car-est
  correlation 0.937, max |Δ| 0.117, so the two are not interchangeable — snapshots are used for the drift test).
  `a5_summary.json` confirms fits stop with only races up to that season's end for snapshots.
- Lineage map `data/external/lineage.csv` (Toro Rosso/AlphaTauri/RB → `rb_lineage`, etc.) — the predictions already
  carry `lineage`; the map was checked against the 11 lineages present (2021–26). `data/external/circuits.csv` was
  read but is not used at lineage level.
- Phases per season: `first5` = rounds 1–5, `last5` = final 5 rounds of that season, otherwise `mid`.
- Row-level MAEs are pooled over rows; race-level contrasts (regulation check) use per-race MAEs with a 10,000-draw
  bootstrap over races (seed 0). Lineage-season bias tests are one-sample t-tests on row errors, Holm-adjusted over
  the 61 lineage-seasons. Row errors within a race are dependent, so these p-values are optimistic — stated wherever used.

## 1. Per lineage and season: who is systematically over/under-rated?

Pooled over 2021–26 (n=2,695; MAE share denominator 8,572):

| lineage | n | mean signed err | MAE | share % | mean pred rank | mean actual |
|---|---|---|---|---|---|---|
| red_bull | 268 | **−1.96** | 3.21 | 10.03 | 4.04 | 5.99 |
| mercedes | 268 | **−1.83** | 3.15 | 9.85 | 4.41 | 6.24 |
| ferrari | 265 | −1.37 | 3.16 | 9.78 | 5.17 | 6.54 |
| mclaren | 265 | −0.88 | 3.02 | 9.33 | 6.33 | 7.22 |
| alpine_lineage | 266 | +0.16 | 3.29 | 10.21 | 12.19 | 12.03 |
| rb_lineage | 265 | +0.21 | 3.23 | 10.00 | 12.54 | 12.33 |
| aston_lineage | 264 | +0.49 | 3.03 | 9.33 | 12.80 | 12.31 |
| sauber_lineage | 265 | +1.26 | 3.33 | 10.30 | 14.96 | 13.71 |
| williams | 264 | +1.71 | 3.24 | 10.00 | 15.96 | 14.25 |
| haas | 266 | +1.81 | 3.13 | 9.72 | 15.94 | 14.13 |
| cadillac | 39 | +3.00 | 3.26 | 1.48 | 20.95 | 17.95 |

Reading (negative = over-rated): the front teams are systematically **over-rated** (predicted ahead of where they
finish) and the back teams systematically **under-rated** (predicted behind) — a compression pattern: the model's
spread between mean predicted rank and mean actual position is wider at the front than reality delivers, and narrower
at the back. Red Bull −1.96 places/row and Mercedes −1.83 are the largest front biases; Haas +1.81, Williams +1.71,
Sauber +1.26 the largest rear biases. Cadillac (2026 entrant, n=39) is the extreme: +3.00, t=7.58, Holm-adjusted
p<0.001 over 61 cells — the model ranks it last (mean pred 20.9 of ~21) while it actually finishes ~17.9 average.

Per-season extremes that survive Holm (61 tests; 10 cells at adjusted p<0.05):
2026 cadillac +3.00 (adj p=0.000), 2022 williams +3.07 (0.000), 2021 haas +1.88 (0.000), 2021 sauber +1.98 (0.001),
2024 red_bull −3.21 (0.001), 2024 haas +2.35 (0.001), 2025 haas +2.67 (0.002), 2021 williams +1.98 (0.019),
2024 sauber +1.58 (0.037), 2021 mercedes −3.07 (0.047). The next-largest, 2025 red_bull −1.98 (adj p=0.077) and
2023 mercedes −2.91 (0.087), do **not** survive correction — they are reported in the CSV, not claimed.
No lineage is unbiased in every season: Haas is positive (under-rated) in all six seasons (+1.88, +2.16, +1.20,
+2.35, +2.67, +0.32); Red Bull is negative in all six (−2.16, −2.16, −0.80, −3.21, −1.98, −1.25). Williams is
positive in all six seasons. The MAE *shares* are nearly flat (9.3–10.3% for the ten established lineages) because
each contributes ~2 cars × ~134 races; the bias column, not the share, is where the lineage signal lives.

Full table: CSV section `A1_lineage_season` (61 rows) and `A1p_lineage_pooled` (11 rows).

## 2. Car-strength drift within a season: is the model lagging at season start / after updates?

Stored strengths are **season-end snapshots** (`strengths.csv`), not per-race walk-forward values, so a per-update
test ("after a big update") cannot be run from stored files — there is no update timing in any source. What can be
tested is season-start lag: does the early-season bias point the way the car's stored strength just moved?

- Pooled phase contrast (all six seasons): first5 MAE 3.220 (n=600, 30 races) vs last5 MAE 3.232 (n=604, 30 races)
  vs mid 3.144 (n=1,491, 74 races). **No season-start penalty in aggregate** — first5 and last5 are identical to 0.01.
- Lag test: across the 60 lineage-seasons with a previous-season snapshot, corr(Δcar-est vs previous season,
  first5 bias) = **+0.33** (p=0.009, n=60). Sign interpretation: a car whose stored strength *rose* into the season
  tends to have a *positive* early bias (model still ranks it too low → lagging an improvement); a car whose strength
  fell tends negative early bias. This is consistent with mild season-start lag, but the snapshot Δ mixes the previous
  season's in-sample fit with decay (50-race half-life), the rows are not independent, and 60 cells with one
  uncorrected test is weak evidence. It is a correlation over snapshots, not a demonstration of per-race lag.
- Level check instead: corr(car-est snapshot, season bias) = −0.61 (n=61) — stronger cars (higher est) have more
  negative bias (over-rated), weaker cars positive bias (under-rated). Same compression pattern as §1.
- Largest first5-vs-last5 degradations (MAE_first5 − MAE_last5, n≈10 rows per cell — very noisy):
  2022 red_bull +4.70 (bias_first5 −5.10 → bias_last5 −1.00; the model took most of the season to rate the
  RB18 correctly), 2024 haas +3.40 (bias +4.30 → +1.50), 2026 red_bull +2.90 (−4.30 → +1.20), 2026 mclaren +2.34
  (−3.29 → −0.20), 2022 rb_lineage +2.20, 2022 williams +1.80 (+5.30 → +3.10). Counter-examples exist and are
  larger in the other direction: 2024 red_bull −3.40 (MAE *worsens* late in the season: 2.2 → 5.6, bias −2.2 → −4.2),
  2025 mclaren −2.60, 2023 mercedes −2.10. With n≈10 rows/cell these swings are within a couple of bad races;
  they are listed in the CSV (`A2_drift`) and should not be read as update-lag measurements.
- Verdict: **no aggregate lag** (first5 ≈ last5 MAE pooled). The snapshot correlation (+0.33) is the only
  lag-consistent signal and it is weak and confounded; a real answer needs per-race walk-forward strength series,
  which are not stored (only season snapshots and the all-history final fit).

## 3. Regulation-change seasons: 2014, 2017, 2022, 2026

Stored predictions cover 2021–26 only, so **2014 and 2017 have no scored races** — no residual can be quantified
for them from predictions. The stored strengths do cover 2014+; season-to-season car-est churn (mean |Δest|,
snapshot `quali_in`) is 2014: n/a (no prior season), 2017: 0.034 (10 lineages), 2022: 0.046 (10), 2026: 0.056 (11).
Churn is somewhat larger in 2026 than 2022, but these are in-sample snapshot differences, not performance residuals.

For the two regulation seasons with predictions, per-race MAE, first 5 rounds vs the rest of the season
(per-race bootstrap CI over races, seed 0):

| season | model first5 (5 races) | model later (17 / 15 races) | diff | 95% CI | grid first5 | grid later | grid diff |
|---|---|---|---|---|---|---|---|
| 2022 | 4.13 | 3.27 | +0.86 | [+0.00, +1.72] | 3.95 | 3.96 | −0.01 [−0.95, +0.83] |
| 2026 | 3.28 | 3.13 | +0.15 | [−0.87, +1.26] | 3.37 | 3.49 | −0.12 [−1.12, +0.90] |

2022 (row-pooled: first5 MAE 4.141 n=99, exact 0.061; last5 MAE 3.180 n=100, exact 0.180): the model's early-2022
error *is* elevated, but with only **5 races** in the early cell the interval just touches 0, and grid order shows
no early elevation at all (−0.01). The single biggest early-2022 lineage miss is Red Bull (first5 bias −5.10,
MAE 5.70, n=10) — the model kept rating the RB18 as the 2021 car was rated. Honest statement: **suggestive, not
supported** — n=5 races cannot separate a regulation-reset penalty from two or three bad races.

2026 (first5 MAE 3.301 n=103, exact 0.107; last5 MAE 2.917 n=109, exact 0.147): diff +0.15 with CI [−0.87, +1.26]
— **no support** for an early-regime penalty in the sample available (5 vs 15 races). The 2026-specific facts that
*do* survive are Cadillac's +3.00 bias (§1, a new-entrant effect, not a rules effect) and Red Bull's first5 bias
−4.30 (n=10) flipping to +1.20 by the last 5.

Overall the regulation question is **underpowered by construction**: each early cell is 5 races. Nothing here
supports a claim that residuals spike at regulation changes *in general*; 2022 shows a one-season pattern driven
mainly by one lineage.

## 4. Teammate ordering: does the model beat grid?

1,336 teammate pairs (2-car lineage races with distinct finishing positions; 2 pairs excluded for tied grid slots).
Model accuracy 0.701 vs grid 0.693 on the 1,334 non-tied-grid pairs: **+0.75 pp**, discordant pairs 32 model-only
vs 22 grid-only, exact binomial (McNemar) p=0.22. By season the model is ahead in 2022–2026 and behind in 2021
(0.714 vs 0.724). Per lineage (CSV `A4_teammate`): model ahead at Mercedes (+5.2 pp, n=134), Williams (+3.8, n=130),
RB (+1.8), Red Bull (+0.7); behind at Alpine (−1.5), McLaren (−1.5), Sauber (−1.5); level at Ferrari and Haas (0.0);
Cadillac +5.3 pp on n=19 pairs (noise). **Verdict: no — the model does not demonstrably beat grid on teammate
ordering** (+0.75 pp, p=0.22, n=1,334). On the pair the model is essentially reordering the grid slot with its
driver term; where the cars are close (Sauber 0.565 accuracy, Alpine 0.652) it cannot separate them.

## 5. The 5 largest constructor-level error sources

Ranked by share of total absolute rank error (Σ|error| / 8,572), with the bias component separated by a
perfect-debias counterfactual (MAE after subtracting the cell's mean signed error — an upper bound on what a
pure level fix could recover, not a fitted correction):

| # | lineage-season | n | bias | MAE | Σ\|err\| | share | MAE after perfect debias | unclassified rows |
|---|---|---|---|---|---|---|---|---|
| 1 | ferrari 2022 | 44 | −2.30 | 4.57 | 201 | 2.35% | 5.43 (worse — pure spread, not bias) | 9, MAE 15.2 on those |
| 2 | williams 2025 | 47 | +1.81 | 4.15 | 195 | 2.28% | 3.54 | 7, MAE 6.6 |
| 3 | sauber_lineage 2025 | 47 | +1.83 | 3.96 | 186 | 2.17% | 3.66 | 8, MAE 3.9 |
| 4 | mclaren 2023 | 44 | +0.11 | 4.07 | 179 | 2.09% | 4.06 (no bias — pure variance) | 4, MAE 8.3 |
| 5 | haas 2025 | 48 | +2.67 | 3.63 | 174 | 2.03% | 3.18 | 4, MAE 3.8 |

Together the top 5 lineage-seasons are 935 / 8,572 = **10.9%** of all absolute error; the top 15 are ≈29%.
Two distinct failure modes, both with numbers:

1. **Spread/variance, not bias** — ferrari 2022 and mclaren 2023 have near-zero or moderate bias but the worst
   MAEs (4.57, 4.07); perfect debiasing does not help (ferrari MAE would *rise* to 5.43 because its errors are
   two-sided). Ferrari 2022's Σ=201 is dominated by 9 unclassified rows at MAE 15.2; ignoring DNFs its classified
   MAE is 1.83. McLaren 2023 (bias +0.11, MAE 4.07, exact rate 0.023) is the clearest pure-variance case:
   the mid-season car-swap in competitiveness is being averaged over.
2. **Level bias** — haas 2025 (+2.67, Holm adj p=0.002 within its season set), williams 2025 (+1.81),
   sauber 2025 (+1.83): the model ranks these cars ~2 places worse than they finish, persistently, all season
   (haas first5 bias +4.3 in 2024, +5.0 MAE — see §2). Perfect debiasing would cut haas-2025 MAE 3.63 → 3.18.

Context the lineage view must not hide: 326 unclassified (DNF) rows contribute 25.5% of total Σ|error|
(MAE 6.71, bias −6.34 — the model predictably ranks retirees midfield) vs classified MAE 2.70. At lineage level
this surfaces as ferrari-2022/red_bull-2021 type cells; at row level it is the single largest error mass, larger
than any lineage. That is the driver-level/retirement work package's number, recorded here because it bounds what
any constructor-level fix can achieve: even deleting every lineage bias above recovers at most the debias deltas
in the table (~0.3–0.6 MAE on those cells, ≈1–2% of total Σ|err|).

## What could not be checked

- **2014 and 2017 regulation residuals**: no stored predictions before 2021. Strength snapshots exist (churn in §3)
  but they are in-sample fits, not prediction residuals. → unchecked.
- **Per-update lag** ("after a big upgrade package"): no per-race walk-forward strength series and no update
  timing are stored; only season-end snapshots (`strengths.csv`) and one all-history final fit
  (`cars_final_fit.csv`, through 2026 R20 — using it for 2021–23 would leak). §2 is a season-start proxy only.
- **2026 beyond round 20 and any season beyond the stored blocks**: third look ends at race_id 271 (2026 R20);
  fresh holdout n=0. 2026 early/late cells are 5 vs 15 races — reported with CIs, not claimed.
- **Latent_111 / reverse_only / M17 grid at lineage level**: the brief named the M03 and M17 dev files as sources;
  the champion `final` predictions were used for all lineage numbers (the M17 grid file's score is exactly −grid,
  verified; the stored grid column in `final` was used as the grid reference instead, which also covers the third
  look where M17 has no file). Lineage tables for the other stored models can be produced from the same script
  shape but were not requested as deliverables.
- **Driver-vs-car decomposition within a lineage** (is haas's +bias the car or its drivers?): out of scope for
  D0-team; the teammate table (§4) is the only within-lineage split computed here.
- Circuit-type splits: `circuits.csv` has no circuitId in the stored predictions, so no street/power/downforce
  lineage split is possible from stored files. → unchecked.

## Files

- `results/plan4/error_team.md` (this file)
- `results/plan4/error_team.csv` — 173 rows, section-tagged: `A1_lineage_season` (61), `A1p_lineage_pooled` (11),
  `A2_drift` (61), `A3_regulation_phase` (6), `A3_grid_early_late` (4), `A3_strength_churn` (4),
  `A4_teammate` (11), `A5_top_errors` (15).
