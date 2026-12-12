# D0-circuit — where does `final` lose to grid order, by circuit?

Plan 4 work package D0 (`docs/plans/plan-4.md`, research plan §2, circuit row), PitLane.
Read-only: nothing was fitted or retrained; `src/`, leaderboards, `attribution.csv` and
`experiments/LOG.md` were not touched. Sibling files in `results/plan4/` (`error_team.csv`,
`_summary.json`) belong to a parallel package and were left alone.

**Companion file:** `error_circuit.csv` (330 rows, sections `Q1_circuit`, `Q2_type`,
`Q3_per_race_final`, `Q4_worst5_per_race`, `Q5_type_era`). Every number in this report is in that
file or derived below from the per-race rows it contains.

## Verdict in one paragraph

On dev (66 races) the model beats grid order on Spearman ρ (+0.0716 [+0.0421, +0.1029]) and MAE
(−0.359 [−0.568, −0.153], negative = model better) but loses on exact-position rate
(−1.27 pts [−5.05, +2.08], interval includes 0). That exact loss is not a circuit-type effect and
not a repeated circuit effect: it is concentrated in a handful of races. A single race — Spa 2021
(race 149, 1 lap run behind the safety car) — contributes −0.75 of the −0.837 race-mean sum behind
the dev exact deficit; removing it, the dev exact difference is −0.13 pts (n = 65). The only
circuit that loses to grid on all three metrics in both blocks is Monaco. No circuit-type group
difference (street / power / downforce) exceeds its own interval in either block (18 pairwise
contrasts, none excludes 0). Circuit-level dev scores do not predict third-look scores
(Spearman −0.17, p = 0.44, n = 23 circuits): at n = 1–3 races per circuit, the per-circuit ranking
is mostly noise. **The largest single error source for the exact metric is one degenerate race,
not a circuit class; the largest repeated circuit-level source is Monaco.**

## Method and provenance

| Choice | What was done |
|---|---|
| Models | `final` (dev: `methodologies/P3_final/results/20261118-0705_p3_final_model_dev/predictions.parquet`, 1,311 rows, 66 races 2021–23; third look: model=`final` rows of `20261118-1407_p3_R15_score`, 1,384 rows, 68 races 2024–26). `latent_111` shown for reference (dev: `M03_latent_strength/.../20261115-1847_latent_111_dev/`; third look rows likewise). |
| Grid order | Dev: `M17_decoding/.../20261116-2028_m17_grid_free_dev/predictions.parquet` (config `decoder: grid_free`; score = −grid with tie-break epsilon). Verified row-for-row: ranks identical (0 mismatches / 1,311) to scoring `−grid` through the same path. Third look: stored model=`grid` rows (score = −grid; verified identical to raw `−grid` scoring, max diff 0.0). |
| Ranking | `pitlane.plan3.runutil.outcome_free(preds, "driverId")` applied per race, then `pred_rank` (1 = best) — same path as `race_metrics`. There are **0 exact score ties** in any of the four prediction files, so `outcome_free` changes 0 ranks; it is applied anyway, as instructed. |
| Reproduction | Recomputed per-race ρ / MAE / exact match the stored `per_race_metrics.csv` exactly (max abs diff 0.0) for `final` dev, `latent_111` dev, M17 grid dev, and the third-look stored means (e.g. third `final` ρ 0.7058, exact 0.1414, MAE 3.1292). |
| Race → circuit | Dev (2021–23): `data/external/scheduled_laps.csv` (season+round → circuitId; 66/66 races mapped; the file's raceName agrees with its circuitId on all 66 rows). Third look (2024–26): that file stops at 2023, so the mapping comes from `methodologies/M10_upgrades/documents.csv` (FIA event order per season, page_order −1 = round after dropping the pre-season-tests row; event name → circuitId by street-name rules validated against all 66 dev raceNames with **0 mismatches** after adding the six dev-only names). This is the one mapping not from a stated source; it assumes the M10 event order is the championship round order (24 races 2024, 24 in 2025, 20 in 2026 R1–20 — matching the 68 stored races, 48 stable + 20 shift). Sensitivity: collapsing the duplicated 2026 `catalunya` (Barcelona-Catalunya R7 + Spanish R14, both `circuit_type=downforce`) changes no type-level number. |
| Circuit type | `data/external/circuits.csv`: street / power / downforce. **Analyst judgement, not measured** (the file says so itself: "analyst judgement (not measured); replace via extension X4"). Two entries are semi-street (`albert_park`, `villeneuve`) but still labelled street; results by type must be read with that in mind. 4 listed circuits never occur (hockenheimring, madring, mugello, nurburgring). |
| Metrics | Per race: Spearman ρ of predicted rank vs `pos`; MAE of |predicted rank − pos|; exact rate (predicted rank = pos). Circuit/type cells are means over races (the plan's primary unit); intervals are paired per-race bootstrap, 10,000 resamples, seed 0 (95% percentile). Entry-weighted (pooled) exact is given for the worst circuits in §1 — it agrees with the race-mean ordering there. |
| Proxies (§3) | Overtaking proxy: mean |pos − grid| per race, computed only from `pos`/`grid`. It is **not** identical to grid-order MAE: where grid values are duplicated at the back (dev: 9 races, 19 rows, all at grid = n — pit-lane/back-of-grid compression; third look: 0 duplicated grid values but missing numbers, e.g. grid 19 absent when n = 19), grid-order ranks renumber, so |pos − grid| and grid MAE differ by up to 0.55 (dev) / 0.85 (third). DNF rate: share of `classified == False` rows per race. |
| Eras (§5) | Dev: 2021 vs 2022–23 (the 2022 regulation change falls between them). Third look: `test_stable` (2024–25) vs `test_shift` (2026 R1–20, the 2026 regulation change). No other era split is supported by the stored files. |

Overall anchors (mean over races; paired bootstrap CI on the difference):

| Block | Model | ρ model / grid, diff [95%] | Exact model / grid, diff [95%] | MAE model / grid, diff [95%] |
|---|---|---|---|---|
| dev (n = 66) | `final` | 0.6632 / 0.5916, **+0.0716 [+0.0421, +0.1029]** | 0.1512 / 0.1638, −0.0127 [−0.0505, +0.0208] | 3.236 / 3.595, **−0.359 [−0.568, −0.153]** |
| dev (n = 66) | `latent_111` | 0.6460 / 0.5916, +0.0544 [+0.0318, +0.0784] | 0.1397 / 0.1638, −0.0242 [−0.0594, +0.0075] | 3.355 / 3.595, −0.240 [−0.389, −0.091] |
| third (n = 68) | `final` | 0.7058 / 0.6832, +0.0226 [+0.0023, +0.0445] | 0.1414 / 0.1624, −0.0210 [−0.0484, +0.0061] | 3.129 / 3.176, −0.047 [−0.179, +0.081] |
| third (n = 68) | `latent_111` | 0.7052 / 0.6832, +0.0220 [+0.0069, +0.0380] | 0.1458 / 0.1624, −0.0166 [−0.0421, +0.0079] | 3.120 / 3.176, −0.057 [−0.157, +0.049] |

Per race on dev, `final` exact beats grid in 28 races, loses in 29, ties in 9 (n = 66): the deficit
is a few large losses, not a consistent small one. By circuit (mean diff > 0 = model better), dev
`final` beats grid on ρ at 24 of 27 circuits, on MAE at 20, on exact at only 13 (worse at 12, tied
at 2).

## 1. Per circuit: where the model loses to grid, where it wins

Dev, `final` vs grid (race-mean; full table with CIs in `error_circuit.csv` §Q1_circuit). n is
races in dev; third-look n/rates in the same section.

| Circuit | Type | n dev | ρ model | ρ grid | ρ diff | Exact model | Exact grid | Exact diff | MAE model | MAE grid |
|---|---|---|---|---|---|---|---|---|---|---|
| spa | power | 3 | 0.675 | 0.619 | +0.056 | 0.183 | 0.350 | **−0.167** | 3.00 | 3.00 |
| monaco | street | 3 | 0.777 | 0.797 | −0.020 | 0.033 | 0.185 | **−0.152** | 2.68 | 2.34 |
| silverstone | power | 3 | 0.593 | 0.597 | −0.004 | 0.117 | 0.233 | **−0.117** | 3.73 | 3.50 |
| yas_marina | power | 3 | 0.777 | 0.776 | +0.002 | 0.154 | 0.255 | **−0.101** | 2.45 | 2.58 |
| zandvoort | downforce | 3 | 0.748 | 0.672 | +0.076 | 0.167 | 0.250 | −0.083 | 2.87 | 3.27 |
| interlagos | downforce | 3 | 0.688 | 0.631 | +0.057 | 0.120 | 0.203 | −0.083 | 3.29 | 3.66 |
| jeddah | street | 3 | 0.762 | 0.683 | +0.080 | 0.118 | 0.171 | −0.053 | 2.92 | 3.21 |
| losail | downforce | 2 | 0.575 | 0.548 | +0.028 | 0.076 | 0.128 | −0.051 | 3.54 | 3.95 |
| bahrain | power | 3 | 0.513 | 0.506 | +0.008 | 0.117 | 0.167 | −0.050 | 4.13 | 3.90 |
| red_bull_ring | power | 4 | 0.757 | 0.676 | +0.081 | 0.113 | 0.163 | −0.050 | 2.83 | 3.10 |
| ricard | downforce | 2 | 0.764 | 0.601 | +0.163 | 0.125 | 0.150 | −0.025 | 2.55 | 3.30 |
| imola | downforce | 2 | 0.581 | 0.528 | +0.053 | 0.075 | 0.100 | −0.025 | 4.00 | 4.30 |
| baku | street | 3 | 0.586 | 0.583 | +0.003 | 0.100 | 0.100 | 0.000 | 3.80 | 3.73 |
| suzuka | downforce | 2 | 0.668 | 0.690 | −0.023 | 0.275 | 0.275 | 0.000 | 2.90 | 2.75 |
| hungaroring | downforce | 3 | 0.517 | 0.415 | +0.103 | 0.083 | 0.067 | +0.017 | 4.37 | 5.00 |
| americas | power | 3 | 0.467 | 0.359 | +0.107 | 0.183 | 0.167 | +0.017 | 4.07 | 4.40 |
| albert_park | street | 2 | 0.358 | 0.340 | +0.018 | 0.100 | 0.075 | +0.025 | 4.95 | 4.80 |
| vegas | street | 1 | 0.648 | 0.299 | +0.349 | 0.150 | 0.100 | +0.050 | 3.60 | 5.60 |
| villeneuve | street | 2 | 0.611 | 0.493 | +0.117 | 0.150 | 0.100 | +0.050 | 3.55 | 4.30 |
| portimao | downforce | 1 | 0.911 | 0.850 | +0.062 | 0.200 | 0.150 | +0.050 | 1.80 | 2.40 |
| rodriguez | downforce | 3 | 0.709 | 0.680 | +0.029 | 0.187 | 0.134 | +0.053 | 2.79 | 3.26 |
| miami | street | 2 | 0.782 | 0.676 | +0.106 | 0.200 | 0.125 | +0.075 | 2.50 | 3.45 |
| catalunya | downforce | 3 | 0.762 | 0.659 | +0.103 | 0.283 | 0.200 | +0.083 | 2.47 | 3.10 |
| marina_bay | street | 2 | 0.573 | 0.503 | +0.070 | 0.183 | 0.051 | +0.132 | 3.79 | 4.32 |
| monza | power | 3 | 0.655 | 0.477 | +0.178 | 0.223 | 0.087 | +0.136 | 3.10 | 3.83 |
| istanbul | downforce | 1 | 0.814 | 0.608 | +0.206 | 0.300 | 0.150 | +0.150 | 2.30 | 3.90 |
| sochi | power | 1 | 0.856 | 0.471 | +0.385 | 0.300 | 0.050 | +0.250 | 2.00 | 4.30 |

Reading (dev, `final`):

- **Worst on exact:** spa (−16.7 pts), monaco (−15.2), silverstone (−11.7), yas_marina (−10.1),
  zandvoort (−8.3), interlagos (−8.3). Pooled (entry-weighted) exact tells the same story:
  monaco 0.034 vs grid 0.186 (n = 59 entries); spa 0.183 vs 0.350 (60); silverstone 0.117 vs 0.233
  (60); yas_marina 0.153 vs 0.254 (59); zandvoort 0.167 vs 0.250 (60).
- **Worst on ρ:** only three circuits have ρ diff < 0 — suzuka (−0.023, n = 2), monaco (−0.020,
  n = 3), silverstone (−0.004, n = 3). Everywhere else the model ρ beats grid.
- **Worst on MAE** (model − grid > 0): monaco (+0.35), silverstone (+0.23), bahrain (+0.23),
  albert_park (+0.15), suzuka (+0.15). Spa is exactly tied on MAE (3.00 vs 3.00) despite the
  worst exact diff — see §4: that is the 2021 one-lap race.
- **Best:** sochi (+25.0 pts exact, +0.385 ρ, n = 1 — one race, treat as anecdote), istanbul
  (+15.0, n = 1), monza (+13.6 pts, +0.178 ρ, n = 3), marina_bay (+13.2, n = 2), catalunya
  (+8.3, n = 3). The n = 1 circuits (sochi, istanbul, portimao, vegas) have no interval (NaN in
  the CSV); the n = 3 "best" circuits monza/catalunya are the only multi-race wins of that size.
- `latent_111` tells the same circuit story on exact (Spearman between the two models' per-circuit
  exact diffs = 0.88, p < 0.001, n = 27 circuits): its own worst five are spa (−25.0 pts, n = 3),
  zandvoort (−13.3), silverstone (−11.7), jeddah (−10.4), yas_marina (−8.6). Monaco is latent's
  worst on ρ (−0.035) and MAE (+0.38) as well.

Third look, `final` (n = 2–4 per circuit; full table in CSV). Worst on exact: monaco −18.3 pts
(model 0.162 vs grid 0.346, n = 3: 2 stable + 1 shift; ρ diff −0.082, MAE diff +0.80), albert_park
−11.7 (n = 3), monza −10.2 (n = 3), vegas −10.0 (n = 2), baku −8.2 (n = 3). Best: yas_marina
+10.0 (n = 2), suzuka +8.3 (n = 3), bahrain +6.7 (n = 3), jeddah +5.0 (n = 2). Two circuits flip
sign between blocks at these magnitudes: monza (+13.6 dev → −10.2 third) and yas_marina (−10.1 →
+10.0). Formally, dev and third circuit means are uncorrelated on all three metrics (n = 23
circuits present in both): exact Spearman −0.17 (p = 0.44), ρ +0.14 (p = 0.52), MAE +0.24
(p = 0.27); sign agreement on exact diff is 8/20 non-tied circuits. **At n = 2–3 races per circuit
per block, a per-circuit win/loss label is not a stable property of the circuit** — with the single
exception of Monaco (§4).

Per-circuit bootstrap intervals (n = 3) are wide by construction: e.g. dev spa exact diff
−16.7 pts [−75.0, +15.0], monaco −15.2 [−25.0, −10.0] (excludes 0 — all three races negative,
§4), silverstone −11.7 [−20.0, 0.0], yas_marina −10.1 [−15.0, −5.3] (excludes 0), zandvoort −8.3
[−20.0, +10.0]. Treat every n ≤ 3 interval as descriptive.

## 2. By circuit type (street / power / downforce)

Race-mean vs grid, `final` (latent in CSV; same pattern). Types are analyst judgement (§Method).

| Block | Type | n races (entries) | ρ model / grid, diff [95%] | Exact model / grid, diff [95%] | MAE model / grid, diff [95%] | Mean \|pos−grid\| | DNF rate |
|---|---|---|---|---|---|---|---|
| dev | downforce | 25 (497) | 0.687 / 0.614, +0.073 [+0.039, +0.106] | 0.165 / 0.167, −0.002 [−0.046, +0.040] | 3.10 / 3.59, −0.49 [−0.68, −0.31] | 3.63 | 0.111 |
| dev | power | 23 (457) | 0.649 / 0.573, +0.076 [+0.011, +0.147] | 0.160 / 0.195, −0.035 [−0.120, +0.038] | 3.25 / 3.49, −0.24 [−0.71, +0.23] | 3.55 | 0.112 |
| dev | street | 18 (357) | 0.648 / 0.584, +0.065 [+0.016, +0.115] | 0.121 / 0.121, 0.000 [−0.053, +0.052] | 3.41 / 3.73, −0.32 [−0.69, +0.04] | 3.76 | 0.143 |
| third | downforce | 23 (470) | 0.755 / 0.719, +0.035 [+0.004, +0.079] | 0.151 / 0.152, −0.001 [−0.040, +0.040] | 2.85 / 3.01, −0.15 [−0.42, +0.05] | 3.03 | 0.118 |
| third | power | 23 (466) | 0.710 / 0.684, +0.026 [−0.007, +0.060] | 0.148 / 0.153, −0.005 [−0.043, +0.037] | 3.05 / 3.14, −0.09 [−0.28, +0.12] | 3.17 | 0.096 |
| third | street | 22 (448) | 0.651 / 0.645, +0.006 [−0.031, +0.044] | 0.125 / 0.184, −0.059 [−0.119, −0.007] | 3.50 / 3.39, +0.11 [−0.11, +0.33] | 3.44 | 0.150 |

Answers to the two questions posed:

- **Does any group differ from the others beyond its own interval? No.** All 18 pairwise
  group-vs-group contrasts (3 pairs × 3 metrics × 2 blocks, `final`) include 0. The largest are
  dev power-vs-downforce exact (−0.033 [−0.128, +0.051]) and third street-vs-downforce exact
  (−0.058 [−0.130, +0.007]) — both include 0, and with 18 contrasts one near-miss is expected.
  (One cell interval does exclude 0 without any group contrast doing so: third-look street exact
  diff −5.9 pts [−11.9, −0.7], n = 22. That is a statement about street races vs grid, not about
  street vs the other types; descriptively it is driven by monaco/albert_park/baku, §1/§4.)
- **Does the model win/lose differently by type?** On dev, no: ρ diff +0.065 to +0.076 and MAE
  diff −0.24 to −0.49 in all three types; exact diff −3.5 pts (power) to 0.0 (downforce/street),
  all intervals covering 0. On the third look the street cell is the weakest (ρ diff +0.006,
  exact −5.9 pts, MAE +0.11) while downforce/power keep small positive ρ diffs (+0.035/+0.026) —
  but again no pairwise contrast excludes 0, and the street cell mixes the two semi-street
  judgement calls (albert_park, villeneuve) with true street circuits. Scheduled laps do not
  separate the types either (dev means: downforce 65.0, street 59.9, power 56.3 laps; per-race
  correlation of laps with model MAE is −0.13, p = 0.31, n = 66, and with the model's MAE edge
  over grid −0.01, p = 0.95 — §3).

## 3. Is model error larger where overtaking / DNFs are high? (proxies from `pos`/`grid` only)

Per-race proxies: `pos_change` = mean |pos − grid|; `dnf_rate` = share `classified == False`.
Primary model `final`; `latent_111` in the CSV digest behaves identically (numbers below).

**Absolute error — yes, strongly, but mechanically.** Model MAE tracks both proxies:

| Block | Corr(model MAE, pos_change), n = 66/68 | Corr(model MAE, DNF rate) | Tertile contrast (high − low proxy): model MAE |
|---|---|---|---|
| dev | **+0.72 (p < 0.001)** | **+0.58 (p < 0.001)** | pos_change: +1.69 [+1.18, +2.23] (2.46 → 4.14; proxy means 2.47 vs 4.86, n = 24 vs 22); DNF: +1.13 [+0.50, +1.87] (2.74 → 3.87; rates 0.065 vs 0.240, n = 37 vs 14) |
| third | **+0.85 (p < 0.001)** | **+0.43 (p < 0.001)** | pos_change: +1.88 [+1.45, +2.32] (2.25 → 4.13; 2.20 vs 4.40, n = 23 vs 23); DNF: +0.99 [+0.42, +1.57] (2.65 → 3.64; 0.039 vs 0.217, n = 25 vs 21) |

This is largely arithmetic, not a circuit finding: a race in which cars move a lot from the grid
is hard for *every* pre-race ordering, grid included (grid MAE is itself mean |pos − grid| up to
the renumbering in §Method).

**Relative error vs grid — no (dev) / no sign of it (third).** This is the decision-relevant
version: does the model's edge over grid shrink where the proxies are high?

| Block | Corr(MAE diff, pos_change) | Corr(MAE diff, DNF rate) | Corr(exact diff, pos_change) | Corr(exact diff, DNF rate) | Tertile: MAE diff, high − low pos_change | Tertile: MAE diff, high − low DNF |
|---|---|---|---|---|---|---|
| dev (n = 66) | **−0.35 (p = 0.005)** — edge *grows* | +0.22 (p = 0.07) | **+0.49 (p < 0.001)** — deficit *shrinks* | +0.05 (p = 0.67) | **−0.72 [−1.25, −0.23]** (diff +0.03 → −0.69) | +0.23 [−0.34, +0.73] (includes 0) |
| third (n = 68) | −0.13 (p = 0.30) | +0.13 (p = 0.28) | +0.07 (p = 0.59) | +0.04 (p = 0.72) | −0.26 [−0.61, +0.05] (includes 0) | +0.26 [−0.03, +0.58] (includes 0) |

`latent_111` agrees (dev: MAE-diff vs DNF +0.26, p = 0.04, the only nominally significant relative
correlation besides pos_change; third: +0.31, p = 0.009 — positive means the model's MAE edge
shrinks slightly in high-DNF races, but the `final` tertile contrasts above include 0 and the
effect is ≤ 0.26 places).

At circuit level (dev `final`, circuit means, n = 27 circuits; n = 23 with ≥ 2 races): model MAE
vs mean pos_change +0.69 (p < 0.001; +0.85 restricted), vs mean DNF +0.62 (p < 0.001; +0.55
restricted). Relative: MAE diff vs pos_change −0.31 (p = 0.11; −0.25 restricted), vs DNF +0.41
(p = 0.03; +0.11, p = 0.61 restricted — not robust), exact diff vs pos_change +0.38 (p = 0.05; +0.46,
p = 0.03 restricted). **Conclusion: absolute model error is larger in high-movement, high-DNF
races/circuits because those races are harder for grid order too; the model's *relative* loss to
grid is not larger there — on dev it is smaller (exact diff correlates +0.49 with pos_change).**
Scheduled race distance shows no association (dev: MAE vs laps −0.13, p = 0.31; MAE diff vs laps
−0.01, p = 0.95, n = 66).

## 4. Consistency: the five worst dev circuits, race by race

Worst five by dev `final` exact diff. Per-race rows (`Q4_worst5_per_race` in the CSV, both models,
both blocks) — key rows here; exact diff = model − grid, in points (×100).

**spa (power, n = 3 dev) — one race, and it is degenerate.** 2021 R12 (race 149): 1 lap run behind
the safety car, 44 scheduled (`scheduled_laps.csv` flags it explicitly); grid exact 0.90 vs model
0.15 → **−75.0 pts**, ρ diff −0.284, MAE diff +3.00. 2022: +15.0 pts (ρ diff +0.355); 2023: +10.0
(ρ +0.098). The −75 race is 150% of spa's −50.0 three-race sum (the other two races are positive);
excluding race 149, spa's dev exact diff is **+12.5 pts (n = 2)** and the overall dev exact diff
becomes −0.13 pts (n = 65) instead of −1.27 (n = 66). Third look spa: +10.0, −5.0, −9.1 pts
(mean −1.4, n = 3). Verdict: **single-race artefact, not a spa effect.** Mechanism, for the
record: with effectively no racing, finishing order ≈ grid order by construction, so any model
that reorders at all pays ~9 exact hits (model ρ 0.710 vs grid 0.994 in that race).

**monaco (street, n = 3 dev) — repeated, every race, both blocks.** Dev exact diffs: 2021 −10.5
(0.000 vs 0.105, n = 19 entries), 2022 −10.0 (0.050 vs 0.150), 2023 −25.0 (0.050 vs 0.300) —
3/3 negative, worst race 55% of the sum; ρ diffs −0.068, +0.063, −0.056 (mean −0.020, the only
multi-race circuit negative on ρ in both models); MAE diffs +0.74, −0.50, +0.80. Third look:
2024 −50.0 (0.200 vs 0.700), 2025 −5.0, 2026 0.0 → mean −18.3 pts (n = 3), ρ diff mean −0.082,
MAE diff +0.80. Monaco is the **only circuit that loses to grid on exact, ρ and MAE in both
blocks for `final`** (and on ρ/MAE for `latent_111` dev). Verdict: **repeated circuit-level loss,
the largest genuine one.** Note the third-look mean is itself inflated by one race (2024: −50 of
−55 summed points); even without it monaco stays negative in 4 of 5 stable-era races.

**silverstone (power, n = 3 dev) — repeated small losses.** Exact diffs −20.0, 0.0, −15.0 pts
(2021–23; 2 negative, 1 tied); ρ diffs −0.026, −0.014, +0.026 (mean −0.004); MAE diffs +0.60,
−0.10, +0.20. Third look: −10.5, +10.5, −4.5 (mean −1.5 pts, n = 3). Verdict: **mildly repeated in
dev, absent on the third look.**

**yas_marina (power, n = 3 dev) — repeated in dev, reversed after.** Exact diffs −5.3, −10.0,
−15.0 pts (3/3 negative; ρ diffs −0.042, −0.012, +0.059; MAE diffs +0.32, −0.10, −0.60). Third
look: +25.0, −5.0 → mean **+10.0 pts (n = 2)**. Verdict: **repeated within dev but does not
persist** — sign flips across blocks, consistent with the §1 cross-block test (ρ = −0.17).

**zandvoort (downforce, n = 3 dev) — two losses, one win; exact-only.** Exact diffs −20.0, −15.0,
+10.0 pts; but ρ diffs +0.138, +0.020, +0.069 (always positive) and MAE diffs −0.50, 0.00, −0.70
(never worse). Third look: −15.0, +5.0, +4.5 (mean −1.8, n = 3). Verdict: **not a general loss —
the model ranks zandvoort races better than grid while hitting fewer exact slots.**

Summary: of the five, only monaco is a repeated all-metric loss; spa is one degenerate race;
silverstone/yas_marina are dev-only; zandvoort loses only on exact. Contribution check: the five
circuits' dev exact-diff sums are spa −0.50, monaco −0.46, silverstone −0.35, yas_marina −0.30,
zandvoort −0.25 (race-mean units), against a six-circuit negative total of −2.11 (the five plus
interlagos −0.25) and a net −0.84 after the positive circuits — i.e. the headline −1.27-pt dev
exact deficit is the small residue of large cancelling circuit swings at n = 3, dominated by
race 149 (−0.75 alone, 19.6% of the −3.82 summed negative diffs).

## 5. Interaction: circuit type × regulation era

Dev eras: 2021 (pre-2022 regulations) vs 2022–23. `final` exact diff by type × era (full table
with ρ/MAE in CSV §Q5_type_era):

| Type | 2021 (n) | Exact diff | ρ diff | MAE diff | 2022–23 (n) | Exact diff | ρ diff | MAE diff |
|---|---|---|---|---|---|---|---|---|
| street | 3 | −5.2 pts | −0.022 | +0.25 | 15 | +1.0 pts | +0.082 | −0.44 |
| power | 9 | −12.3 pts | +0.044 | +0.14 | 14 | +2.2 pts | +0.097 | −0.49 |
| downforce | 10 | −6.0 pts | +0.059 | −0.45 | 15 | +3.7 pts | +0.082 | −0.52 |

Diff-in-differences (2022–23 minus 2021, within type; 27 contrasts total across metrics):

- Exact: street +6.2 pts [−4.4, +15.5] (n = 15 vs 3), power +14.5 pts [−1.7, +34.0] (14 vs 9)
  includes 0 **only because race 149 sits in the 2021-power cell**: power-2021 exact diff is
  −12.3 pts with race 149 and −4.4 pts without it (n = 8).
  Downforce +9.7 pts [+1.3, +18.1] (15 vs 10) is the one exact contrast whose interval excludes 0.
- ρ: street +0.104 [+0.011, +0.186] (15 vs **3**) excludes 0; power +0.053 [−0.083, +0.193]; downforce
  +0.023 [−0.045, +0.088] include 0.
- MAE: all three include 0 (street −0.68 [−1.38, +0.15], power −0.62 [−1.66, +0.35], downforce
  −0.07 [−0.44, +0.33]).
- Type-within-era contrasts (6 per metric): **none** excludes 0 on any metric. In 2022–23 the
  three types' exact diffs are +1.0 / +2.2 / +3.7 pts — indistinguishable.

Third look (stable 2024–25 vs shift 2026; cells n = 16/16/16 stable, 7/7/6 shift): exact diffs
street −5.9 pts stable / −5.8 shift, power −0.0 / −1.4, downforce +0.7 / −2.0 — no cell interval
excludes 0 except street-stable exact (−5.9 [−11.9, +0.3]… CSV §Q5: [−0.134, +0.003] as a *diff*
interval for the cell — includes 0; the excluding interval in §2 is the street third-look cell
pooled over eras). No type × era contrast on the third look was pursued beyond the cell table
because every cell is n ≤ 16 with intervals spanning ±5 pts or more.

**Statement required by the task: n is too small to establish a type × era interaction.**
Two of the three dev "signals" rest on cells of n = 3 (street-2021: monaco/baku/jeddah only —
2021 simply had one street race before jeddah) and n = 9 with one degenerate race (power-2021);
the third (downforce exact +9.7 pts) is one nominal exclusion among 27 contrasts with no
multiplicity control and no third-look counterpart. What the data do support descriptively: in
2021 the model was exact-worse than grid in every type (−5 to −12 pts) and better-or-equal in
2022–23 (+1 to +4 pts) — an era main effect, not a type-specific one, and itself confounded by
race 149 and by the different circuit mix (street-2021 n = 3 vs street-2022–23 n = 15).

## What could not be checked

1. **Third-look scheduled laps do not exist** in the stated sources (`scheduled_laps.csv` covers
   2021–23 only, 66 rows). Laps-based analyses (§3) are therefore dev-only (n = 66). The
   third-look circuit labels come from the M10 documents mapping described in §Method — validated
   on dev names (0/66 mismatches) but not from a stated source; if that order were wrong, §1/§2/§4
   third-look circuit rows (not type rows, except via the catalunya collapse) would be wrong.
2. **No per-circuit interval can exclude 0 at n = 1** (sochi, istanbul, portimao, vegas dev;
   CIs are NaN in the CSV) and at n = 2–3 intervals span tens of points (§1). Circuit rankings
   beyond monaco/spa should not be quoted as findings.
3. **Classification of the 2026 double-header at catalunya** (Barcelona-Catalunya R7 and Spanish
   R14 both → `catalunya`): type totals are unaffected (both downforce); the catalunya third-look
   cell (n = 4) pools two distinct layouts/events. No stored field distinguishes them.
4. **Semi-street judgement calls** (`albert_park`, `villeneuve` labelled street; `madring` unused):
   moving them out of street would change §2 street cells (dev street n = 18 → 14; third n = 22 →
   16). Not tested — the task fixes the type file as given; flagged because third-look street is
   the weakest cell and albert_park is its second-worst circuit (−11.7 pts, §1).
5. **DNF proxy is classification, not retirement timing**: `classified == False` pools mechanical
   retirements, crash damage and disqualifications; stored predictions carry no lap-of-retirement.
   A retirement-vs-pace decomposition (§2 of the research plan) needs the ingested laps/pits,
   which are out of scope here.
6. **2026 regulation era is only R1–20 (n = 20 races, ≤ 7 per type cell)** — §5 third-look cells
   cannot support an interaction claim either.

## Files and reproduction

- `results/plan4/error_circuit.csv` — 330 rows: `Q1_circuit` (102: 27 dev + 24 third circuits ×
  `final`/`latent_111`, with n, ρ/exact/MAE model, grid, diff and bootstrap CI, mean |pos−grid|,
  DNF rate, scheduled laps (dev)); `Q2_type` (12); `Q5_type_era` (24); `Q4_worst5_per_race` (58:
  worst-5 dev circuits × both models × both blocks, per race); `Q3_per_race_final` (134: every
  race for `final` with proxies, for independent re-derivation).
- Sources read (nothing else written): `methodologies/P3_final/results/20261118-0705_p3_final_model_dev/predictions.parquet`,
  `methodologies/M03_latent_strength/results/20261115-1847_latent_111_dev/predictions.parquet`,
  `methodologies/M17_decoding/results/20261116-2028_m17_grid_free_dev/predictions.parquet` (grid order),
  `methodologies/P3_final/results/20261118-1407_p3_R15_score/predictions.parquet` (third look),
  `data/external/circuits.csv`, `data/external/scheduled_laps.csv`,
  `methodologies/M10_upgrades/documents.csv` (third-look event order only; see caveat 1).
- Ranking via `pitlane.plan3.runutil.outcome_free(..., "driverId")`; metrics via
  `pitlane.evaluation.metrics.race_metrics`; bootstrap 10,000 resamples, seed 0. Reproduction
  check: recomputed per-race metrics equal stored `per_race_metrics.csv` (max diff 0.0) on all
  four prediction files.
