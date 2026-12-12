# D0-driver — driver-level error audit (dev 2021–23, read-only)

Stored out-of-sample predictions only; nothing fitted. Rankings outcome-free
(`pitlane.plan3.runutil.outcome_free(preds, "driverId")` + `pred_rank`); signed error = predicted − actual (positive = overpredicted).
Dev = race_id 138–203 (66 races, 1,311 entries, 29 drivers). Primary model `final`; `latent_111`, `reverse_only`, grid alongside.
Machine table: `error_driver.csv` (one row per driver). SEs are entry-level SD/√n unless marked race-clustered.

## Failures / limits first

- **`entries.parquet` is absent in this clone** (`data/processed/` holds only `.gitkeep`; plan-4 §1 notes the same blocker). The rookie flag therefore could **not** be derived from `entries` as tasked. Substitute used: first season in `results/plan3/a3_pace_table_2014_2023.parquet`, cross-checked against the A4 all-2015–2026 stored predictions (identical first seasons for every post-2015 debutant; 2014 debutants are left-censored in both). The derived set (8 dev debutants) matches the repo's own count (“8 debuts in dev”, plan-3 REPORT Q11). Treat §4 as proxy-based.
- No `entries` also means no constructor-change / team-history check beyond the stored `lineage` column, and no career-start-count (`rookie` = first 20 races, `weekend.py:259`) reconstruction — only first-season vs rest.
- Grid duplicates: 9 dev races have two drivers sharing the back grid slot (19/20). `outcome_free` breaks them by driverId; verified that this gives identical per-race MAE/exact means to raw row-order (3.5951 / 0.1638) and **zero** differing predicted ranks, so the choice does not move any number below.
- Third look (2024–26 R20) is descriptive only, per plan. No intervals are used for decisions.

## Reproduction check

`final` per-race MAE/exact/Spearman re-derived from `outcome_free` ranks match stored `per_race_metrics.csv` exactly (max diff 0.0, 66 races). Entry-level dev means — final MAE 3.2357, exact 0.1510 (198/1311); latent_111 MAE 3.3562, exact 0.1396; reverse_only MAE 3.2799, exact 0.1693; grid MAE 3.5973, exact 0.1640. Per-race-mean exact: final 0.1512, latent 0.1397, reverse 0.1697, grid 0.1638.

**5-line summary of the largest driver-level error sources**

1. Concentration is diffuse, not a driver story: the top-10 `final` Σ|err| drivers hold 2272/4242 (53.6%) of total absolute error over 653/1,311 entries, and the top-10 miss drivers hold 574/1113 (51.6%) of misses — close to their entry share, so volume explains most of it.
2. Bottas is the largest single Σ|err| contributor (270, 6.4%, MAE 4.09 over n=66) but his signed bias is not significant overall (-0.91 ± 0.70, t=-1.30) and flips sign by season — a volume + variance case, not a stable trait.
3. The top-15 signed biases with |t|≥2 that also keep their sign in classified rows every season are Hamilton underprediction (-2.23 ± 0.59, classified -1.54 ± 0.47), Perez underprediction (-2.29 ± 0.67, classified -1.05 ± 0.50) and Stroll overprediction (+1.05 ± 0.52, classified +2.14 ± 0.39); Albon overprediction (+2.53 ± 0.59, classified +3.60 ± 0.54, n=43, Σ|err| rank 14) is the same-sign mirror outside the top-10 volume.
4. Retirements, not drivers, carry the signed bias: DNF rows are 157/1,311 entries (12.0%) but 26.9% of Σ|err| (DNF MAE 7.27, signed -6.94 vs classified MAE 2.69, signed +0.94); for Sainz/Leclerc/Perez, 39–47% of their Σ|err| is DNF rows and their classified signed error collapses toward zero (-0.10 / -0.19 / -1.05 vs -1.66 / -1.81 / -2.29 overall).
5. No teammate favouritism survives its SE (largest paired combo |t|=1.57; per-driver teammate-residual |t|≤1.40 among n≥20 pairs), and first-season drivers are *not* worse on MAE (2.99 vs 3.26) — model-vs-grid MAE gain is instead concentrated in veteran rows (−0.39 ± 0.11 race-clustered) vs first-season rows (−0.06 ± 0.19, includes 0).

## 1. Per-driver mean signed / absolute error (`final` primary)

Ranked by contribution to total MAE (Σ|err|). Positive signed = model places driver worse than actual (overpredicted finishing position number).

| # | driver | n | signed ±SE (t) | MAE | Σ\|err\| (share) | exact hits/n | misses (share) |
|---|---|---|---|---|---|---|---|
| 1 | bottas | 66 | -0.91 ± 0.70 (-1.30) | 4.09 | 270 (6.4%) | 7/66 | 59 (5.3%) |
| 2 | alonso | 65 | +0.25 ± 0.60 (+0.41) | 3.82 | 248 (5.8%) | 3/65 | 62 (5.6%) |
| 3 | tsunoda | 64 | -0.06 ± 0.55 (-0.11) | 3.59 | 230 (5.4%) | 3/64 | 61 (5.5%) |
| 3 | sainz | 65 | -1.66 ± 0.66 (-2.52) | 3.54 | 230 (5.4%) | 8/65 | 57 (5.1%) |
| 5 | perez | 66 | -2.29 ± 0.67 (-3.44) | 3.41 | 225 (5.3%) | 17/66 | 49 (4.4%) |
| 6 | gasly | 66 | -0.32 ± 0.56 (-0.57) | 3.38 | 223 (5.3%) | 8/66 | 58 (5.2%) |
| 7 | leclerc | 64 | -1.81 ± 0.72 (-2.52) | 3.47 | 222 (5.2%) | 14/64 | 50 (4.5%) |
| 8 | stroll | 65 | +1.05 ± 0.52 (+2.02) | 3.26 | 212 (5.0%) | 10/65 | 55 (4.9%) |
| 8 | russell | 66 | -0.64 ± 0.63 (-1.01) | 3.21 | 212 (5.0%) | 12/66 | 54 (4.9%) |
| 10 | ocon | 66 | +0.30 ± 0.50 (+0.61) | 3.03 | 200 (4.7%) | 7/66 | 59 (5.3%) |
| 11 | norris | 66 | -0.03 ± 0.51 (-0.06) | 3.00 | 198 (4.7%) | 8/66 | 58 (5.2%) |
| 12 | hamilton | 66 | -2.23 ± 0.59 (-3.76) | 2.83 | 187 (4.4%) | 15/66 | 51 (4.6%) |
| 13 | ricciardo | 51 | -0.61 ± 0.58 (-1.06) | 3.16 | 161 (3.8%) | 5/51 | 46 (4.1%) |
| 14 | albon | 43 | +2.53 ± 0.59 (+4.27) | 3.70 | 159 (3.7%) | 3/43 | 40 (3.6%) |
| 15 | zhou | 44 | +1.18 ± 0.60 (+1.96) | 3.45 | 152 (3.6%) | 1/44 | 43 (3.9%) |

Whole-field Σ|err| = 4242; misses = 1113. Top-10 by Σ|err|: 2272 (53.6%) over 653 entries (49.8% of entries). Top-10 by misses: 574 (51.6%) over 655 entries; overlap with the Σ|err| top-10 is 8 drivers (differ: Norris, Hamilton in by misses; Leclerc, Perez in by Σ|err|). Full 29-driver ranking in `error_driver.csv`.

Drivers with |t|≥2 on signed error (final, entry SE):
- latifi: +2.50 ± 0.42 (t=+6.01, n=44, MAE 2.77); classified-only +2.92 ± 0.45 (n=37), DNF +0.29 (n=7).
- mazepin: +1.95 ± 0.38 (t=+5.12, n=21, MAE 1.95); classified-only +1.94 ± 0.39 (n=16), DNF +2.00 (n=5).
- kubica: +2.50 ± 0.50 (t=+5.00, n=2, MAE 2.50); classified-only +2.50 ± 0.50 (n=2), DNF +nan (n=0).
- mick_schumacher: +2.35 ± 0.53 (t=+4.41, n=43, MAE 3.09); classified-only +2.92 ± 0.49 (n=38), DNF -2.00 (n=5).
- albon: +2.53 ± 0.59 (t=+4.27, n=43, MAE 3.70); classified-only +3.60 ± 0.54 (n=35), DNF -2.12 (n=8).
- hamilton: -2.23 ± 0.59 (t=-3.76, n=66, MAE 2.83); classified-only -1.54 ± 0.47 (n=63), DNF -16.67 (n=3).
- perez: -2.29 ± 0.67 (t=-3.44, n=66, MAE 3.41); classified-only -1.05 ± 0.50 (n=60), DNF -14.67 (n=6).
- raikkonen: +2.25 ± 0.66 (t=+3.39, n=20, MAE 3.15); classified-only +2.89 ± 0.55 (n=18), DNF -3.50 (n=2).
- giovinazzi: +1.68 ± 0.51 (t=+3.32, n=22, MAE 2.41); classified-only +1.86 ± 0.50 (n=21), DNF -2.00 (n=1).
- kevin_magnussen: +1.57 ± 0.59 (t=+2.65, n=44, MAE 3.11); classified-only +2.24 ± 0.58 (n=37), DNF -2.00 (n=7).
- leclerc: -1.81 ± 0.72 (t=-2.52, n=64, MAE 3.47); classified-only -0.19 ± 0.47 (n=57), DNF -15.00 (n=7).
- sainz: -1.66 ± 0.66 (t=-2.52, n=65, MAE 3.54); classified-only -0.10 ± 0.38 (n=58), DNF -14.57 (n=7).
- sargeant: +1.95 ± 0.88 (t=+2.23, n=22, MAE 3.41); classified-only +2.94 ± 0.86 (n=18), DNF -2.50 (n=4).
- stroll: +1.05 ± 0.52 (t=+2.02, n=65, MAE 3.26); classified-only +2.14 ± 0.39 (n=57), DNF -6.75 (n=8).

Same numbers under latent_111 / reverse_only / grid are in the CSV (`mae_*`, `ms_*`, `exact_*`). Cross-model note (numbers, not narrative): the Σ|err| top-10 is near-identical across all four (top-10 share 53.6% final, 54.4% latent, 54.7% reverse, 55.6% grid) and Bottas leads or co-leads under every model, so the concentration is a property of the races/drivers, not of `final` specifically.

## 2. Teammate-relative residual

Within each race×`lineage` with exactly 2 cars (651 pairs; 9 singleton race-lineages excluded: race 142 ferrari, 151 rb, 159/161 haas, 195 rb, 196/200 aston, 198/201 ferrari). Residual = driver signed error − teammate signed error, averaged over paired races. Positive = model penalises this driver relative to teammate.

| driver | paired n | teammate-residual ±SE (t) | overall signed `final` |
|---|---|---|---|
| piastri | 22 | -1.32 ± 1.46 (-0.91) | -0.55 |
| perez | 66 | -1.17 ± 0.83 (-1.40) | -2.29 |
| bottas | 66 | -1.03 ± 0.78 (-1.31) | -0.91 |
| hulkenberg | 24 | -1.00 ± 0.92 (-1.08) | +0.79 |
| vettel | 42 | -0.83 ± 0.83 (-1.01) | +0.36 |
| ricciardo | 51 | -0.67 ± 0.64 (-1.05) | -0.61 |
| giovinazzi | 22 | -0.59 ± 0.73 (-0.80) | +1.68 |
| alonso | 64 | -0.55 ± 0.75 (-0.73) | +0.25 |
| kevin_magnussen | 43 | -0.35 ± 0.73 (-0.48) | +1.57 |
| tsunoda | 64 | -0.28 ± 0.79 (-0.36) | -0.06 |
| leclerc | 63 | -0.06 ± 1.01 (-0.06) | -1.81 |
| latifi | 44 | -0.05 ± 0.57 (-0.08) | +2.50 |
| sargeant | 22 | +0.05 ± 1.10 (+0.04) | +1.95 |
| sainz | 63 | +0.06 ± 1.01 (+0.06) | -1.66 |
| raikkonen | 20 | +0.10 ± 0.72 (+0.14) | +2.25 |
| albon | 43 | +0.12 ± 0.73 (+0.16) | +2.53 |
| russell | 66 | +0.21 ± 0.80 (+0.26) | -0.64 |
| mazepin | 21 | +0.29 ± 0.39 (+0.74) | +1.95 |
| stroll | 64 | +0.30 ± 0.71 (+0.42) | +1.05 |
| hamilton | 66 | +0.39 ± 0.98 (+0.40) | -2.23 |
| zhou | 44 | +0.48 ± 0.78 (+0.62) | +1.18 |
| ocon | 66 | +0.50 ± 0.78 (+0.64) | +0.30 |
| gasly | 65 | +0.71 ± 0.87 (+0.81) | -0.32 |
| mick_schumacher | 42 | +0.71 ± 0.59 (+1.20) | +2.35 |
| norris | 66 | +0.83 ± 0.68 (+1.23) | -0.03 |
| max_verstappen | 66 | +1.17 ± 0.83 (+1.40) | -1.12 |

Largest paired combos (n≥20): (max_verstappen,perez) diff +1.17 ± 0.83 (t=+1.40, n=66 pairs: Verstappen's error averages 1.17 places worse-number than Perez's); (alonso,ocon) −1.23 ± 0.89 (t=−1.38, n=44, Alonso-favouring in the aligned minus sense = Alonso better-number than Ocon by 1.23); (kevin_magnussen,mick_schumacher) −1.71 ± 1.09 (t=−1.57, n=21). **No combo with n≥20 reaches |t|≥2, and no per-driver residual with n≥20 reaches |t|≥1.5.** Teammate-error correlation is +0.35 overall (+0.41 when both classified, 511/651 pairs), mean |e₁−e₂| 4.22 (3.02 both-classified), predicted-vs-actual teammate order agrees in 69.7% of pairs — consistent with a shared car/race component, not systematic within-car favouritism. Small-n exceptions (Lawson +3.75 ± 1.03 t=+3.64 on 4 pairs; Kubica +5.50 on 2 pairs) are single-substitute artefacts and are not interpreted.

## 3. Sign consistency across seasons (top-15 Σ|err| contributors)

Season signed errors (`final`). A trait claim requires the same sign in 2021, 2022 **and** 2023. Classified-only season signs shown because DNF composition flips several overall signs.

| driver | 2021 (n) | 2022 (n) | 2023 (n) | classified-only 21/22/23 | verdict |
|---|---|---|---|---|---|
| bottas | -4.14 (22) | +0.95 (22) | +0.45 (22) | -1.56 / +2.47 / +0.68 | sign flips — season artifact |
| alonso | +1.14 (22) | -1.64 (22) | +1.29 (21) | +1.85 / +0.82 / +1.45 | sign flips — season artifact |
| tsunoda | -0.57 (21) | -1.18 (22) | +1.62 (21) | +0.33 / +0.62 / +1.85 | sign flips — season artifact |
| sainz | +0.14 (22) | -3.27 (22) | -1.86 (21) | +0.14 / +1.00 / -1.25 | sign flips — season artifact |
| perez | -2.68 (22) | -2.36 (22) | -1.82 (22) | -1.65 / -1.20 / -0.30 | same sign all 3 |
| gasly | -0.77 (22) | -0.09 (22) | -0.09 (22) | +0.68 / +1.26 / +0.14 | same sign all 3 |
| leclerc | -0.90 (21) | -1.32 (22) | -3.24 (21) | -0.30 / +1.05 / -1.39 | same sign all 3 |
| stroll | +0.55 (22) | +2.00 (22) | +0.57 (21) | +1.58 / +2.85 / +1.94 | same sign all 3 |
| russell | +1.82 (22) | -0.32 (22) | -3.41 (22) | +3.00 / +0.24 / -1.74 | sign flips — season artifact |
| ocon | +0.45 (22) | +1.50 (22) | -1.05 (22) | +1.63 / +1.70 / +1.44 | sign flips — season artifact |
| norris | -0.14 (22) | -0.73 (22) | +0.77 (22) | +0.29 / +0.35 / +1.19 | sign flips — season artifact |
| hamilton | -2.00 (22) | -2.27 (22) | -2.41 (22) | -1.33 / -1.57 / -1.71 | same sign all 3 |
| ricciardo | -0.23 (22) | -1.82 (22) | +2.00 (7) | +0.24 / -0.89 / +2.00 | sign flips — season artifact |
| albon | — (0) | +3.19 (21) | +1.91 (22) | — / +4.12 / +3.11 | 2 seasons only; same sign both |
| zhou | — (0) | +0.45 (22) | +1.91 (22) | — / +2.06 / +2.37 | 2 seasons only; same sign both |

Reading (numbers only): same-sign-all-3 overall — Perez (−), Hamilton (−), Leclerc (−, but classified +1.05 in 2022), Stroll (+), Gasly (− overall yet **+** in all classified seasons: +0.68/+1.26/+0.14, so his overall sign is DNF-driven). Albon (+) and Zhou (+) are same-sign in their only 2 seasons, with classified means +3.60 and +2.22. Flips: Bottas (−4.14/+0.95/+0.45), Alonso, Tsunoda, Sainz, Russell, Ocon, Norris, Ricciardo. Bottas's 2021 −4.14 (incl. 4 DNFs at −15.75) vs +0.95/+0.45 thereafter is the clearest single-season artifact in the top-15.

## 4. Experience split (first-season drivers vs rest) — proxy flag, see Failures

Derived debutants (first pace season ≥2021): de_vries, lawson, mazepin, mick_schumacher, piastri, sargeant, tsunoda, zhou (8 drivers). First-season rows = their rows in that season (136 entries).

| group (`final`) | entries | drivers | signed | MAE | exact |
|---|---|---|---|---|---|
| first-season rows | 136 | 8 | +0.90 | 2.99 | 0.118 |
| all other rows | 1175 | 25 | -0.10 | 3.26 | 0.155 |

| group (grid) | entries | signed | MAE | exact |
|---|---|---|---|---|
| first-season rows | 136 | +0.04 | 3.07 | 0.118 |
| all other rows | 1175 | -0.00 | 3.66 | 0.169 |

Per-debutant first season (`final`, n / signed / MAE / exact):

| driver | n | signed ±SE | MAE | exact |
|---|---|---|---|---|
| de_vries | 1 | +5.00 ± — | 5.00 | 0.000 |
| lawson | 5 | +1.60 ± 1.08 | 2.00 | 0.200 |
| mazepin | 21 | +1.95 ± 0.38 | 1.95 | 0.238 |
| mick_schumacher | 22 | +1.82 ± 0.47 | 2.18 | 0.182 |
| piastri | 22 | -0.55 ± 1.09 | 3.91 | 0.045 |
| sargeant | 22 | +1.95 ± 0.88 | 3.41 | 0.182 |
| tsunoda | 21 | -0.57 ± 0.91 | 3.43 | 0.048 |
| zhou | 22 | +0.45 ± 0.81 | 3.18 | 0.000 |

Paired `final`−grid MAE by group (race-clustered SE over 66 races): first-season -0.074 entry / race-mean −0.058 ± 0.194 (includes 0); other rows −0.389 ± 0.108. So the model's MAE edge over grid is **not** present in first-season rows at this resolution, while first-season MAE itself (2.99) is *lower* than veterans' (3.26) — driven by field position (back-of-field debutants have smaller attainable |err|), not by better ranking. Classified-only first-season signed is +1.70 (n=113) vs +0.86 others (n=1,041): mild overprediction number, no MAE penalty. Caveat: de_vries contributes only 1 first-season row (his 11 dev rows split 1 in 2022, 10 in 2023) and Lawson 5 rows — the debutant set is dominated by Tsunoda/Mazepin/Mick (2021), Zhou (2022), Piastri/Sargeant (2023).

## 5. Top-10 contributors to MAE and exact misses

| rank | driver (by Σ\|err\|) | races | Σ\|err\| | share of total | misses | share of misses | MAE |
|---|---|---|---|---|---|---|---|
| 1 | bottas | 66 | 270 | 6.4% | 59 | 5.3% | 4.09 |
| 2 | alonso | 65 | 248 | 5.8% | 62 | 5.6% | 3.82 |
| 3 | tsunoda | 64 | 230 | 5.4% | 61 | 5.5% | 3.59 |
| 3 | sainz | 65 | 230 | 5.4% | 57 | 5.1% | 3.54 |
| 5 | perez | 66 | 225 | 5.3% | 49 | 4.4% | 3.41 |
| 6 | gasly | 66 | 223 | 5.3% | 58 | 5.2% | 3.38 |
| 7 | leclerc | 64 | 222 | 5.2% | 50 | 4.5% | 3.47 |
| 8 | stroll | 65 | 212 | 5.0% | 55 | 4.9% | 3.26 |
| 8 | russell | 66 | 212 | 5.0% | 54 | 4.9% | 3.21 |
| 10 | ocon | 66 | 200 | 4.7% | 59 | 5.3% | 3.03 |

By misses (top-10): alonso 62 (5.6%, 65 races), tsunoda 61 (5.5%, 64 races), bottas 59 (5.3%, 66 races), ocon 59 (5.3%, 66 races), gasly 58 (5.2%, 66 races), norris 58 (5.2%, 66 races), sainz 57 (5.1%, 65 races), stroll 55 (4.9%, 65 races), russell 54 (4.9%, 66 races), hamilton 51 (4.6%, 66 races) - total 574/1113 (51.6%).

DNF share of each top-10 Σ|err|: bottas 33% (DNF n=12, DNF MAE 7.4 vs classified 3.35); alonso 26% (DNF n=8, DNF MAE 8.0 vs classified 3.23); tsunoda 26% (DNF n=10, DNF MAE 5.9 vs classified 3.17); sainz 44% (DNF n=7, DNF MAE 14.6 vs classified 2.21); perez 39% (DNF n=6, DNF MAE 14.7 vs classified 2.28); gasly 27% (DNF n=7, DNF MAE 8.7 vs classified 2.75); leclerc 47% (DNF n=7, DNF MAE 15.0 vs classified 2.05); stroll 25% (DNF n=8, DNF MAE 6.8 vs classified 2.77); russell 31% (DNF n=9, DNF MAE 7.2 vs classified 2.58); ocon 34% (DNF n=11, DNF MAE 6.2 vs classified 2.40). Large-error tail (|err|≥10, 79 entries = 24.7% of Σ|err|): Perez 10 rows/137, Leclerc 9/132, Sainz 7/102, Hamilton 6/96, Russell 7/93, Verstappen 5/85 — front-runner DNFs dominate the tail; backmarkers (Mazepin, Latifi, Mick) contribute almost no ≥10 errors because their predicted ranks are already at the back.

## 6. vs grid order on the same races

Overall paired (race = unit): `final`−grid MAE -0.359 ± 0.106 (66 races; entry-level −0.362). Exact: model fixes 135 grid misses and breaks 152 grid hits (both-hit 63, neither 961); net exact −17 entries. So `final` improves average rank distance while slightly *reducing* exact hits — same pattern as plan-4 E0/E2 (reverse_only is the exact-hit model, not `final`).

Per-driver ΔMAE (`final`−grid, entry SE; negative = model better) and exact hits model vs grid:

| driver | n | MAE final | MAE grid | ΔMAE ±SE_entry | exact final vs grid | fix / break (net) |
|---|---|---|---|---|---|---|
| perez | 66 | 3.41 | 4.74 | -1.33 ± 0.48 | 17 vs 12 | 10 / 5 (+5) |
| hulkenberg | 24 | 3.04 | 4.21 | -1.17 ± 0.56 | 2 vs 1 | 2 / 1 (+1) |
| max_verstappen | 66 | 2.18 | 3.18 | -1.00 ± 0.32 | 36 vs 30 | 15 / 9 (+6) |
| stroll | 65 | 3.26 | 4.26 | -1.00 ± 0.27 | 10 vs 8 | 6 / 4 (+2) |
| sainz | 65 | 3.54 | 4.34 | -0.80 ± 0.33 | 8 vs 13 | 5 / 10 (-5) |
| russell | 66 | 3.21 | 3.83 | -0.62 ± 0.31 | 12 vs 9 | 11 / 8 (+3) |
| ocon | 66 | 3.03 | 3.56 | -0.53 ± 0.26 | 7 vs 8 | 5 / 6 (-1) |
| leclerc | 64 | 3.47 | 3.94 | -0.47 ± 0.27 | 14 vs 15 | 11 / 12 (-1) |
| hamilton | 66 | 2.83 | 3.26 | -0.42 ± 0.33 | 15 vs 16 | 11 / 12 (-1) |
| vettel | 42 | 3.36 | 3.76 | -0.40 ± 0.24 | 3 vs 3 | 2 / 2 (+0) |
| bottas | 66 | 4.09 | 4.42 | -0.33 ± 0.33 | 7 vs 8 | 4 / 5 (-1) |
| tsunoda | 64 | 3.59 | 3.83 | -0.23 ± 0.22 | 3 vs 8 | 1 / 6 (-5) |
| zhou | 44 | 3.45 | 3.68 | -0.23 ± 0.22 | 1 vs 1 | 1 / 1 (+0) |
| piastri | 22 | 3.91 | 4.14 | -0.23 ± 0.32 | 1 vs 1 | 1 / 1 (+0) |
| kevin_magnussen | 44 | 3.11 | 3.30 | -0.18 ± 0.42 | 9 vs 4 | 9 / 4 (+5) |
| gasly | 66 | 3.38 | 3.55 | -0.17 ± 0.24 | 8 vs 12 | 7 / 11 (-4) |
| sargeant | 22 | 3.41 | 3.55 | -0.14 ± 0.51 | 4 vs 2 | 2 / 0 (+2) |
| norris | 66 | 3.00 | 3.05 | -0.05 ± 0.27 | 8 vs 11 | 6 / 9 (-3) |
| ricciardo | 51 | 3.16 | 3.20 | -0.04 ± 0.25 | 5 vs 9 | 2 / 6 (-4) |
| raikkonen | 20 | 3.15 | 3.15 | +0.00 ± 0.38 | 1 vs 1 | 1 / 1 (+0) |
| giovinazzi | 22 | 2.41 | 2.41 | +0.00 ± 0.47 | 2 vs 4 | 2 / 4 (-2) |
| mick_schumacher | 43 | 3.09 | 3.02 | +0.07 ± 0.47 | 8 vs 5 | 7 / 4 (+3) |
| alonso | 65 | 3.82 | 3.71 | +0.11 ± 0.25 | 3 vs 12 | 2 / 11 (-9) |
| mazepin | 21 | 1.95 | 1.81 | +0.14 ± 0.37 | 5 vs 2 | 5 / 2 (+3) |
| latifi | 44 | 2.77 | 2.50 | +0.27 ± 0.31 | 3 vs 9 | 3 / 9 (-6) |
| albon | 43 | 3.70 | 3.33 | +0.37 ± 0.36 | 3 vs 6 | 3 / 6 (-3) |
| lawson | 5 | 2.00 | 1.60 | +0.40 ± 0.51 | 1 vs 2 | 0 / 1 (-1) |
| de_vries | 11 | 2.73 | 1.82 | +0.91 ± 0.64 | 2 vs 3 | 1 / 2 (-1) |
| kubica | 2 | 2.50 | 1.50 | +1.00 ± 0.00 | 0 vs 0 | 0 / 0 (+0) |

Who the model fixes (ΔMAE ≤ −0.6 with entry-SE excluding 0): Perez −1.33 ± 0.48 (exact 17 vs 12), Stroll −1.00 ± 0.27, Verstappen −1.00 ± 0.32, Sainz −0.80 ± 0.33 (but exact 8 vs 13 — fixes distance, breaks hits), Russell −0.62 ± 0.31. Who it breaks (ΔMAE > 0): de_vries +0.91 ± 0.64 (n=11, includes 0), Kubica +1.00 (n=2, no SE — ignore), Alonso +0.11 ± 0.25 on MAE but exact 3 vs 12 (net −9, the largest exact breakage), Latifi +0.27 ± 0.31 (exact 3 vs 9), Albon +0.37 ± 0.36. Hulkenberg −1.17 ± 0.56 (n=24) is the largest small-n improvement. Entry-level SEs understate uncertainty vs race-clustering; only the race-clustered overall (−0.359 ± 0.106) is used for the headline claim.

## Third look 2024–26 R20 (descriptive only)

Entry MAE — final 3.129, grid 3.181; exact(entry) final 0.1409 vs grid 0.1618 (per-race-mean: 0.1414 vs 0.1624, plan-4 §1). Top Σ|err| (`final`): hulkenberg 277, albon 224, gasly 222, max_verstappen 217, leclerc 206, norris 198, stroll 198, hamilton 197, ocon 192, sainz 188 (top-10 share 48.9%). DNF split mirrors dev: DNF MAE 6.19 signed -5.79 (n=169) vs classified 2.70 / +0.80. Dev-vs-third signed correlation across 21 shared drivers r=0.61, sign agrees 17/21 (exceptions: Alonso, Bottas, Ricciardo, Sainz — all |dev signed| ≤0.91). Perez flips from dev's clearest fix (−1.33 ΔMAE) to third-look's worst break (+1.14 ΔMAE, MAE 4.16 vs grid 3.02, n=44) — do not carry the dev Perez number forward as a trait.

## What I could NOT check

- Rookie flag from `entries` (file absent; proxy used, §4) and any career-start-based experience split.
- Whether signed biases are *driver* traits vs *car-in-that-season* effects: `lineage` changes (e.g. Bottas Mercedes→Sauber, Alonso Alpine→Aston) are confounded with season in §3; with 22 races/season/driver and DNF variance dominating, driver-vs-car attribution needs the constructor-level D0, not this file.
- Per-driver significance after race-clustering / multiple-comparison control: entry SEs are reported for screening; only race-clustered paired diffs (§4, §6 headline) use race as unit. 29 drivers × several models guarantees some |t|≥2 by chance.
- Exact-hit *causes* (which swaps): fix/break counts are entry-level; a single swap creates one fix + one break, so net-exact per driver partly mirrors teammates. No swap-level decomposition attempted (that is D0-prediction-level).
- Third-look driver traits: descriptive only; new drivers (Antonelli, Hadjar, Bortoleto…) have no dev baseline.

Sources: DEV parquet files listed in task + `per_race_metrics.csv` (reproduction); third look `20261118-1407_p3_R15_score/predictions.parquet` (models final/latent_111/reverse_only/grid); debut map from `results/plan3/a3_pace_table_2014_2023.parquet` cross-checked to A4 all-2015–2026 predictions. No files under `src/`, leaderboards, `attribution.csv`, `experiments/LOG.md` touched; no fitting.
