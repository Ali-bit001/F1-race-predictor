# Back-field prediction error — decomposition report

Diagnostic only. No model, feature, decoder or calibration was changed. Champion `final`, dev block
2021–23 (66 races, 1,311 entries), `race_id ≤ 203` asserted. Tables:
`methodologies/A7_backfield_audit/results/20261212-0554_a7_backfield_dev/`.

Classification tags used throughout: **[C] confirmed descriptive pattern**, **[S] statistically
supported association**, **[I] inconclusive**, **[R] refuted**.

---

## 1. Executive findings

| # | Finding | Tag |
|---|---|---|
| 1 | The model systematically underrates the front and overrates the back: by **actual finishing band**, top-3 finishers are placed **+1.24 places too low** and 16+ finishers **−1.24 places too high** | **[C]** |
| 2 | Constructor bias is large, persistent and Holm-significant for 7 of 10 lineages, after excluding retirements: mercedes **−1.26 [−1.96, −0.64]**, williams **+3.18 [+2.49, +3.91]**, haas **+2.22**, sauber **+2.04**, aston **+1.73**, alpine **+1.26**, rb_lineage **+1.10**; red_bull **−0.57 [−1.33, +0.03]** and ferrari **−0.15** do **not** survive Holm | **[S]** |
| 3 | **D0's front-team bias was substantially a retirement artifact.** Red Bull's bias is −1.71 on all rows but **−0.57 on finishers**; mercedes −2.42 → −1.26 | **[S]** |
| 4 | Constructor bias persists across seasons (Spearman 0.89 for 2021→22, 0.68 for 22→23, 0.75 for 21→23) | **[S]** |
| 5 | Most driver-level bias **is the car**: driver bias correlates with their car's bias at ρ = 0.83 | **[S]** |
| 6 | The model does **not** compress less than it should relative to grid: slope of actual-on-predicted is **0.710 [0.670, 0.746]** for the model against **0.636 [0.592, 0.677]** for grid — the model is *less* compressed than the baseline it beats | **[R]** for "the model compresses more than grid" |
| 7 | Qualifying does **not** explain the residual error: keeping the model's band and re-ordering *within* bands by qualifying gives MAE **3.399**, by grid **3.425**, against the model's **3.236** | **[R]** for "qualifying already explains it" |
| 8 | Error is **not** concentrated at band boundaries (MAE 2.72 at places 3/4/10/11/15/16 vs 2.67 elsewhere, n=381/773) | **[R]** |
| 9 | **96.3% of the squared error is not attributable to persistent car or driver means** — and that is a *minimum*, since the means are estimated in-sample | **[C]**, descriptive accounting only |
| 10 | No single race drives the aggregate: leave-one-race-out shifts MAE by at most **0.066** and exact rate by **0.003** | **[C]** |

## 2. Dataset and coverage audit

| Item | Value |
|---|---|
| Entries / races | 1,311 / 66 (dev 2021–23) |
| Finishers (`classified`) | 1,154 |
| Retirements | 157 (12.0%) |
| MAE, all entries | 3.2357 |
| MAE, finishers | 2.6872 |
| MAE, retirements | 7.2675 |
| Stored exact rate | 0.151156 (mean of **per-race** rates) |

Two accounting notes. The stored exact rate is a **macro** mean (per-race then averaged); the pooled
rate is 0.15103 — a 0.0002 difference that is a definition, not an error. And "share of error" depends on
the summary used: D0's 36.8% is a share of **absolute** error for back-field finishers; the share of
**squared** error is 75.4% (front 4.2%, mid 20.4%). Squared error weights large misses, which are exactly
the back-field cases. Both statements are true; they are different summaries of the same table.

Label caveat carried from E4: 2.52% of dev entries are classified but officially retired. They are
counted as finishers here (champion convention) and flagged.

## 3. Constructor-level decomposition (finishers only)

| Lineage | n | Bias [95% CI] | Holm p | MAE | Exact | Bias all rows | Retired n |
|---|---|---|---|---|---|---|---|
| mercedes | 121 | **−1.26 [−1.96, −0.64]** | 0.000 | 2.22 | 0.240 | −2.42 | 11 |
| red_bull | 122 | −0.57 [−1.33, +0.03] | 0.231 | 1.75 | 0.434 | −1.71 | 10 |
| ferrari | 115 | −0.15 [−0.78, +0.45] | 0.740 | 2.13 | 0.191 | −1.74 | 14 |
| mclaren | 121 | +0.32 [−0.34, +1.02] | 0.740 | 2.75 | 0.107 | −0.45 | 11 |
| rb_lineage | 113 | **+1.10 [+0.49, +1.73]** | 0.000 | 2.74 | 0.106 | +0.03 | 17 |
| alpine_lineage | 113 | **+1.26 [+0.57, +1.91]** | 0.004 | 2.90 | 0.106 | +0.05 | 19 |
| aston_lineage | 116 | **+1.73 [+1.14, +2.32]** | 0.000 | 2.82 | 0.112 | +0.87 | 14 |
| sauber_lineage | 113 | **+2.04 [+1.38, +2.75]** | 0.000 | 3.28 | 0.044 | +1.29 | 19 |
| haas | 112 | **+2.22 [+1.57, +2.90]** | 0.000 | 2.92 | 0.161 | +1.75 | 18 |
| williams | 108 | **+3.18 [+2.49, +3.91]** | 0.000 | 3.49 | 0.083 | +2.33 | 24 |

Positive = the model places the car **further back** than it finishes (underrates it). The ordering is
exactly the D0 pattern, now after removing retirements and with Holm correction. Two front teams lose
their significance once retirements are excluded, which is the single most important correction in this
report: **the front-team part of D0's bias was mostly DNFs**, consistent with E4b's finisher-only finding.

Season biases are in `constructor.csv`. Every back-team bias keeps its sign in all three seasons; the
front teams move around (ferrari +1.03 in 2022, −1.32 in 2023).

## 4. Driver-level decomposition

- **Teammate-relative bias** (the only comparison that holds the car constant, n ≥ 20 races): extremes are
  latifi −1.07, perez −1.02, giovinazzi −1.00, vettel −1.00, hulkenberg −0.95 at one end, and
  max_verstappen +1.02, ocon +0.94, albon +0.93, russell +0.85 at the other. Negative = the model places
  the driver *better* than their teammate's result implies.
- **Driver bias is largely the car's**: correlation between a driver's mean signed error and their
  constructor's is **ρ = 0.83** (29 drivers). Reading a "driver effect" from signed error without this
  control would be wrong.
- The spread of teammate-relative bias (~2 places) is at the edge of what 44–56 races per driver can
  resolve; individual driver claims are **[I]** unless they repeat across seasons, which was not tested
  per driver here (n per season ≈ 20).

## 5. Position-band analysis (finishers)

| Actual band | n | MAE | Bias [95% CI] | Exact |
|---|---|---|---|---|
| 1–3 | 198 | 1.53 | **+1.24 [+0.93, +1.55]** | 0.364 |
| 4–6 | 198 | 2.05 | +1.13 [+0.74, +1.55] | 0.187 |
| 7–10 | 264 | 3.15 | **+1.81 [+1.33, +2.29]** | 0.083 |
| 11–15 | 324 | 3.12 | +1.08 [+0.73, +1.43] | 0.114 |
| 16+ | 170 | 3.24 | **−1.24 [−1.98, −0.57]** | 0.106 |

The pattern is compression toward the middle measured against **actual** bands: front-runners are placed
too far back, backmarkers too far forward, and the worst absolute error sits in 7–10 and 16+.

But the compression is **not** worse than the baseline: the within-race slope of actual on predicted is
0.710 for the model versus 0.636 for grid (higher is better here). **[R]** for "the model compresses more
than grid". The model is compressed in absolute terms and less so than its baseline.

Boundary concentration: MAE 2.72 at places 3/4/10/11/15/16 versus 2.67 elsewhere — a 0.06 difference,
inside noise. **[R]**.

## 6. Retirement-separated analysis

Retirements carry MAE **7.27** against 2.69 for finishers, and 26.9% of absolute error (D0). They are
excluded from every number in §3–§5.

The key separation result is §3's "bias all rows" column: including retirements inflates the front-team
bias by roughly a full place (mercedes −2.42 vs −1.26; red_bull −1.71 vs −0.57; ferrari −1.74 vs −0.15).
Any correction fitted on all rows would therefore learn a retirement effect and apply it to finishing
order — precisely the E4b contamination, now visible at constructor level.

## 7. Race-level sensitivity

Worst back-field MAE races: 148 (2021, 8.2), 160 (2022, 7.3), 143 (2021, 6.7), 184 (2023, 6.6),
199 (2023, 6.6). In four of those five the grid baseline is also poor, so they are hard races rather than
model-specific failures.

Leave-one-race-out on the headline numbers — maximum shift across all 66 drops:

| Metric | Max shift |
|---|---|
| exact rate | 0.0031 |
| MAE (all) | 0.066 |
| MAE (finishers) | 0.040 |
| MAE (back-field) | 0.063 |

**[C]** No single race drives the aggregate. (This is the aggregate error, not the model-vs-grid *exact*
contrast, where D0 found one one-lap race to be large.)

## 8. Statistical confidence and limitations

- Group CIs are **cluster bootstrap over races** (2,000 resamples, seed 0); driver/constructor estimates
  are not independent within a race, which is why the cluster is the race and not the entry.
- Holm correction applied across the 10 lineages. Seven survive; three do not.
- Everything is **descriptive**. The variance accounting (car 13.3%, driver 12.5%, residual 96.3% — shares
  overlap because the means are correlated) is an accounting device, not a causal decomposition; the
  residual share is a **lower bound** on noise because the group means were estimated on the same data.
- Season-level constructor estimates rest on 17–24 races each; the season columns are reported but not
  individually tested.
- Circuit-level analysis was not run: predictions carry no circuit label in the stored dev artifacts
  beyond what `entries` provides, and per-circuit n (2–3 races) cannot support a claim.
- Pyramiding: 10 lineage tests + 29 driver descriptions + 5 bands + boundary and compression tests. Only
  the lineage family is multiplicity-corrected; the rest are descriptive.

## 9. Largest identifiable sources of error

Ordered by recoverable, persistent structure rather than by raw share:

1. **Constructor level, persistent (~1–3 places).** Holm-significant, same sign in all three seasons, and
   concentrated in the back half. This is the only source with both size and persistence. **[S]**
2. **Retirement timing.** 7.27 places of error per retired entry, but E4 showed the pre-race signal is too
   weak to reorder. **[C]** for the size, null for the fix.
3. **Driver-within-car.** Real but small once the car is controlled (teammate-relative spread ~2 places,
   n too small per driver-season). **[I]**
4. **Race-specific variation.** At least 96% of squared error. **[C]**, and the limit on everything else.

## 10. Recommended next research hypothesis

The evidence supports exactly one new hypothesis, and it is deliberately narrower than anything already
tried:

> **Hypothesis H1.** The persistent constructor bias is a *level* error in the car-strength term, not a
> residual-offset error. Correcting the car-strength mean inside the likelihood — fitted walk-forward on
> **finishers only** — should reduce back-field MAE without the post-hoc contamination that made E4b fail.

Why this and not another decoder: E4b applied offsets in rank space after the fact and fitted them on
all rows; the bias it fitted was largely retirements (§3, §6 here). A level shift inside the likelihood,
estimated only from classified finishing data, is a different mechanism. Why it may still fail: the car
term is already fitted walk-forward on results, so the bias may be irreducible race noise rather than a
level error, and 96% residual share says most error is not structural. Failure criterion: no exact/MAE
gain with a paired interval excluding 0, or a finisher-side regression — in which case the honest
conclusion is that constructor bias is persistent but not correctable, and the champion stands.

Do not start this until the current plan-4 queue is closed; it is a modelling change, not a diagnostic.
