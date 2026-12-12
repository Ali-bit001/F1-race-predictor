# D0-prediction — prediction-level error decomposition (read-only)

_Follows `docs/plans/plan-4.md` and `f1-accuracy-research-plan.md` §2 (D0 gate). Nothing was fitted or
retrained; no file outside `results/plan4/` was written. Machine-readable twin: `error_prediction.csv`
(321 rows, same numbers)._

**Headline.** The retired set is the most expensive error *per entry* (mean |error| 7.27 places on dev,
6.19 on the third look, on ~12% of entries, carrying 27% / 24% of all absolute error), and knowing
retirements exactly would lift `final` from exact 0.151 → **0.311** on dev (0.141 → **0.294** on the
third look) and cut MAE 3.24 → 1.95 (3.13 → 2.02) — see §4 for the construction and its assumption.
But in **aggregate** absolute error the single largest named source is still **back-of-field finishers**
(actual P11+): 36.8% of dev absolute error (38.9% third look), ahead of retirements (26.9% / 24.2%),
mid-field finishers (29.2% / 29.6%) and front-band finishers (7.1% / 7.4%). The error is many small
errors, not a few big ones: a typical race needs ~43 adjacent swaps to repair (22.9% of all pairs
inverted), 85% of entries are displaced, yet errors ≥ 4 places — 32% of entries — carry 70% / 68% of
absolute error (§§2–3, 6).

## Method and reproduction

- Sources (stored `predictions.parquet` only): dev `final`
  `methodologies/P3_final/results/20261118-0705_p3_final_model_dev/` (1,311 entries, 66 races,
  2021–23); dev `latent_111` and M17 `grid_free` for cross-checks; third look
  `methodologies/P3_final/results/20261118-1407_p3_R15_score/` models `final` / `latent_111` / `grid`
  (1,384 entries × each model, 68 races, 2024–26 R20 = `test_stable` 48 + `test_shift` 20); M07 DNF
  hazard from `methodologies/M07_dnf_hazard/results/**`; ceiling context from
  `results/plan2/ceiling.json` (retirement-oracle ρ 0.8427 vs model 0.6460, gain +0.1967 on
  `latent_111`) and `results/plan2/leaderboard_dnf.csv`.
- Ranking is outcome-free: `pitlane.plan3.runutil.outcome_free(preds, "driverId")`, then predicted
  position = rank of `score` descending. Grid order = rank of `grid` ascending with `driverId`
  tie-break (19 dev entries share a `grid` value after penalties — e.g. both cars on grid 20; grid 0
  never occurs in these files). The third-look stored `grid` model's `score` is a monotone transform
  of `grid`, so all three third-look grids coincide.
- Definitions: exact = predicted place == actual `pos`; MAE = mean |predicted − actual|; "per-race
  mean" averages the per-race metric over races (the project's headline convention); pooled/entry
  rates are also given where they differ (they differ by ≤ 0.001 everywhere here). Podium hit = stored
  definition (**set** equality of predicted top-3 vs actual top-3).
- Reproduction checks (all exact): `final` dev exact/race 0.1512, MAE 3.2358, ρ 0.6632 ✓ (stored
  `metrics.json`); `latent_111` dev 0.1397 / 3.3552 / 0.6460 ✓; M17 `grid_free` dev 0.1638 / 3.5951 /
  0.5916 ✓ (identical to my grid order — its score is −grid); third look `final` 0.1414, grid 0.1624 ✓
  (plan-4 §1 table). M07 dev/stable/shift AUC/Brier/log-loss recomputed from stored `p_dnf` match the
  stored per-race-mean metrics to 4 dp (§5).

## 1. Winner and podium hits

| Block | Model | Winner hits | Podium (set) hits |
|---|---|---|---|
| Dev 2021–23 (66 races) | `final` | **42/66 = 0.636** | 13/66 = 0.197 |
| | `latent_111` | 29/66 = 0.439 | 10/66 = 0.152 |
| | grid | 36/66 = 0.545 | 13/66 = 0.197 |
| Third look 2024–26 (68) | `final` | 31/68 = 0.456 | 18/68 = 0.265 |
| | `latent_111` | 36/68 = 0.529 | 14/68 = 0.206 |
| | grid | **41/68 = 0.603** | 17/68 = 0.250 |

Per season (winner / podium, model vs grid): dev 2021 `final` 10/22, 7/22 vs grid 12/22, 7/22;
2022 13/22, 4/22 vs 10/22, 2/22; 2023 19/22, 2/22 vs 14/22, 4/22. Third look 2024 `final` 9/24, 5/24
vs grid 11/24, 5/24; 2025 10/24, 7/24 vs 16/24, 8/24; 2026 12/20, 6/20 vs 14/20, 4/20. `latent_111`
third-look per season: 2024 winner 12/24, 2025 11/24, 2026 13/20 (grid 11/16/14). So `final` beats
grid on winner hits in dev (+6 races) but loses badly on the third look (−10 races); podium sets are
tied on dev and +1 race on the third look.

**Actual winner misses for `final`** (predicted winner's actual position in brackets; full list in
CSV §1_winner_misses). Dev — 24 misses of 66: 2021 R2 Hamilton (P2)→Verstappen; R5 Bottas (P19,
**retired**)→Verstappen; R6 Hamilton (P15)→Pérez; R7, R8, R12, R13, R17, R18 Hamilton (P2)→Verstappen;
R11 Hamilton (P2)→Ocon; R14 Bottas (P17, **retired**)→Ricciardo; R19 Verstappen (P2)→Hamilton;
2022 R1 Verstappen (P19)→Leclerc; R2 Pérez (P4)→Verstappen; R3 Verstappen (P18, **retired**)→Leclerc;
R7 Verstappen (P3)→Pérez; R10 Verstappen (P7)→Sainz; R11 Verstappen (P2)→Leclerc; R13 Russell (P3)→
Verstappen; R14 Pérez (P2)→Verstappen; R21 Verstappen (P6)→Russell; 2023 R4 Verstappen (P2)→Pérez;
R5 Pérez (P2)→Verstappen; R15 Russell (P16)→Sainz. Third look — 37 misses of 68, dominated by
Verstappen predicted but P2/P3 behind Norris/Piastri (15 races) plus **retired predicted winners**:
2024 R3 Verstappen (P19, retired)→Sainz, 2025 R22 Norris (P19, retired)→Verstappen, 2026 R5 Russell
(P19, retired)→Antonelli; the full race-by-race list (race_id, predicted winner, actual winner, both
misplacements) is in `error_prediction.csv`.

Of the 24 dev misses, only 3 are a retired predicted winner; most are the model picking the wrong
member of the leading pair (predicted winner actually P2 in 11 of 24). Winner error is therefore mostly
front-pair ordering, not retirement — but the retirement cases are the extreme ones (P19).

## 2. Distribution of |predicted − actual|

Dev, `final` (1,311 entries; grid in brackets). Share of **entries** by |error|:

| \|err\| | 0 | 1 | 2 | 3 | 4–6 | 7+ |
|---|---|---|---|---|---|---|
| model | 15.1% (198) | 22.5% (295) | 16.9% (221) | 13.1% (172) | 19.1% (250) | 13.3% (175) |
| grid | 16.4% (215) | 19.7% (258) | 15.1% (198) | 11.6% (152) | 19.9% (261) | 17.3% (227) |

Share of **total absolute error** (model): err 1 → 7.0%, 2 → 10.4%, 3 → 12.2%, 4–6 → 28.0%, 7+ → 42.5%.
**Fraction of MAE from errors ≥ 4 places: 70.5% (dev, model; grid 76.5%), 68.3% (third look, model;
grid 71.0%)** — pooled over entries; per-race-mean shares are 66.7% / 63.2% (model). Errors of 0–3
places are 67.7% of entries but only 29.5% of absolute error. Pooled MAE: dev model 3.236 vs grid
3.597; third look 3.129 vs 3.181.

## 3. "Fewest swaps" to reach the truth

Minimum adjacent swaps = inversion count of the true positions read in predicted order.

| Block | Order | Swaps/race (mean, median) | swaps/n | swaps/C(n,2) | Entries displaced |
|---|---|---|---|---|---|
| Dev | model | 42.9 (40.0) | 2.160 | 0.229 | 84.9% |
| Dev | grid | 49.2 (49.5) | 2.473 | 0.262 | 83.6% |
| Third | model | 42.0 (39.0) | 2.067 | 0.214 | 85.9% |
| Third | grid | 44.2 (42.5) | 2.167 | 0.224 | 83.6% |

Verdict: **many small errors, spread over the whole field.** A typical race needs ~43 adjacent swaps
(interquartile range 33–49 on dev; range 18–97), i.e. about 23% of all driver pairs are inverted and
85% of entries sit in the wrong place — yet §2 shows the absolute-error mass sits in the ≥ 4-place
tail. The model repairs ~6 fewer swaps per race than grid on dev (2.2 on the third look), consistent
with its better ρ/MAE but worse exact rate.

## 4. Retirement decomposition (the main item)

Dev (`final`, 1,311 entries: 157 retirements = 12.0%, 1,154 finishers):

| Set | n | Exact: model | Exact: grid | Mean \|err\|: model | Mean \|err\|: grid | Share of total \|err\|: model | Share: grid |
|---|---|---|---|---|---|---|---|
| Retired (`classified == False`) | 157 | 0.076 | 0.051 | **7.27** | 7.58 | **26.9%** | 25.2% |
| Finishers (`classified == True`) | 1,154 | 0.161 | 0.179 | 2.69 | 3.06 | 73.1% | 74.8% |
| All | 1,311 | 0.151 | 0.164 | 3.24 | 3.60 | 100% | 100% |

Third look (`final`, 1,384 entries: 169 retirements = 12.2%, 1,215 finishers): retirees exact 0.071
(model) vs 0.101 (grid), mean |err| **6.19** vs 6.07, share of total |err| 24.2% vs 23.3%; finishers
exact 0.151 vs 0.170, mean |err| 2.70 vs 2.78, share 75.8% vs 76.7%. Within retirements, 93.7% (dev) /
90.2% (third) of their absolute error comes from errors ≥ 4 places; within finishers, 61.9% / 61.4%.

**Oracle upper bound (computed from the stored predictions, no refit).** Construction: take the
model's prediction for this race; keep the **finishers in their model relative order** and assign them
the finishers' actual positions in ascending order (their true slots); place each retirement at its
true position. Equivalently: perfect knowledge of *who* retires and *where*, zero change to the
model's finisher ordering. This is an **upper bound on a perfect DNF channel** — it credits perfect
retirement *position* knowledge, not just classification, and it also removes the knock-on slot
displacement retirements cause among finishers (630 of 1,154 dev finishers change slot under it).

| Block | Model | Exact/race: orig → oracle | Δ exact | MAE/race: orig → oracle | ρ: orig → oracle |
|---|---|---|---|---|---|
| Dev (66) | `final` | 0.1512 → **0.3108** | +15.96 pts | 3.236 → **1.948** | 0.663 → 0.857 |
| Dev (66) | `latent_111` | 0.1397 → 0.2678 | +12.81 pts | 3.355 → 2.096 | 0.646 → 0.842 |
| Dev (66) | grid (ref.) | 0.1638 → 0.3008 | +13.70 pts | 3.595 → 2.321 | 0.592 → 0.802 |
| Third (68) | `final` | 0.1414 → **0.2937** | +15.23 pts | 3.129 → **2.021** | 0.706 → 0.860 |
| Third (68) | grid (ref.) | 0.1624 → 0.3075 | +14.51 pts | 3.176 → 2.121 | 0.683 → 0.837 |

Cross-check: the `latent_111` dev oracle ρ (0.8423 by my construction) reproduces the stored ceiling
0.8427 (`ceiling.json`) to 0.0004, and its exact rate 0.268 matches plan-4's "25% oracle-with-
retirements level (28.0%)" up to tie/slot conventions; finishers' exact rate under the oracle is 21.7%
(dev `final`), 19.6% (third). Note the oracle `final` (0.311) beats oracle grid (0.301) on dev exact —
with retirements known, the model's finisher order is worth more than grid order — but on the third
look oracle grid (0.308) still beats oracle `final` (0.294). Even with perfect retirement knowledge,
~69–71% of exact hits are still missed: the finisher ordering itself is the residual problem.

## 5. DNF hazard quality (stored M07 outputs, no refit)

Per-entry `p_dnf` **is** stored for all three blocks, so this item is computable. Stored metrics are
per-race means (AUC averaged over races with both classes: 59/66 dev, 40/48 stable, 20/20 shift);
pooled-entry recomputations are given alongside.

| Block | n (races) | DNF rate | AUC (stored, per-race) | AUC (pooled) | Brier (stored) | Log-loss (stored) | Brier/log-loss const. ref. |
|---|---|---|---|---|---|---|---|
| Dev 2021–23 | 1,311 (66) | 0.120 | 0.550 | 0.551 | 0.1063 | 0.3698 | 0.1075 / 0.3745 |
| 2024–25 (`test_stable`) | 952 (48) | 0.101 | 0.607 | 0.567 | 0.0907 | 0.3253 | 0.0933 / 0.3380 |
| 2026 R1–20 (`test_shift`) | 432 (20) | 0.169 | 0.726 | 0.696 | 0.1314 | 0.4241 | 0.1410 / 0.4563 |
| 2024–26 pooled (recomputed) | 1,384 (68) | 0.122 | — | 0.629 | 0.1033 (pooled) | 0.3557 (pooled) | — |

Calibration by predicted-probability decile (mean predicted vs observed DNF rate; full table in CSV
§5_dnf_calibration_decile). Dev: observed rates are non-monotone and the top decile over-predicts
(pred 0.212 vs obs 0.145); the bottom decile under-predicts (0.062 vs 0.129) — i.e. on dev the hazard
barely ranks (AUC 0.550) and is miscalibrated at both tails. 2024–25: mostly monotone up to decile 9
(0.138 vs 0.168) but the top decile collapses (pred 0.159 vs obs 0.073). 2026: the top two deciles are
well separated and roughly calibrated (0.206 vs 0.419 — actually *under*-predicting at the top;
0.287 vs 0.432), while decile 5 observes 0.000. Reading: discrimination improves markedly out of dev
(0.550 → 0.607 → 0.726 per-race AUC) but calibration by decile is ragged everywhere — a perfect
classification head (§4's bound) is far from what these probabilities currently support.

## 6. Largest single error source

Shares of total absolute error for `final` (finishers split by actual position; retirements separate):

| Source | Dev share (AE sum) | Third-look share (AE sum) |
|---|---|---|
| Retirements (`classified == False`) | 26.9% (1,141) | 24.2% (1,046) |
| Front band — finishers actual P1–3 | 7.1% (303) | 7.4% (319) |
| Mid-field — finishers actual P4–10 | 29.2% (1,237) | 29.6% (1,280) |
| **Back of field — finishers actual P11+** | **36.8% (1,561)** | **38.9% (1,685)** |

**The largest single source in absolute terms is back-of-field finishers** (36.8% dev / 38.9% third),
not retirements — retirements are second (26.9% / 24.2%) despite being only 12% of entries, because
their per-entry error (7.27 / 6.19 places) is 2.7× / 2.3× the finisher average. Front-band swaps are
the smallest source by mass (7.1% / 7.4%) even though band 1–3 exact-rate differences drove plan-4
E1. For the D0 gate: a retirement channel addresses the largest *per-entry* and most *exactly
quantifiable* source (oracle headroom +16 pts exact / −1.3 MAE, §4), but ~37–39% of absolute error
sits in back-of-field finisher ordering that no retirement knowledge touches — a retirement-only fix
cannot, even perfectly, take exact rate past 0.311 (dev) / 0.294 (third).

## Caveats

- The §4 oracle assumes perfect retirement **positions**, crediting more than perfect classification
  alone would deliver in practice (a classifier knows who retires, not their classified position;
  positions of retirees depend on laps completed). Treat 0.311 / 1.95 as a ceiling, not a forecast.
- Grid order uses a `driverId` tie-break where `grid` duplicates (19 dev entries); stored M00 grid
  metrics (ρ 0.592) agree with this choice to 3 dp.
- Third look is descriptive only (already-scored block); no number here was tuned on it.
- Winner "misses" list §1 is for `final`; `latent_111` and grid miss lists are summarised by counts
  in the CSV (§1_winner_podium rows) — per-race miss rows were written for `final` only.
