# E4 — retirement-aware prediction: experiment report

**Verdict: FAIL.** The champion (`final`) is retained. Neither half of the hypothesis held: the
refitted hazard is *worse* than the existing one, and every retirement-aware decoder is neutral to worse
on finishing-order metrics.

Branch `plan4/e4e5` · run `methodologies/E4_retirement/results/20261212-0510_e4_retirement_dev` ·
dev 2021–23, 66 races, 1,311 entries · holdout and 2024–26 untouched (`race_id ≤ 203`, asserted).

## 1. Data audit (Phase A)

| Label | Definition | Entries | Share |
|---|---|---|---|
| L1 | `dnf = ~classified` (champion convention) | 157 | 11.98% |
| L2 | official retirement: not classified, **or** classified with a non-finish status | 190 | 14.49% |
| — | classified but retired | **33** | **2.52%** |

The 33 are statuses such as `Retired` (16), `Gearbox`, `Collision`, `Engine`, `Fuel pressure`,
`Disqualified`. The 90%-distance rule means the current target undercounts retirements by about
2.5 points of share. The protocol's gate was 2%, so both labels were run side by side; they changed
nothing material (§3), and L1 is kept as the champion convention rather than silently relabelled.

Coverage notes: pits complete 2014–2026; race laps present for 2023–2026 only at the time of the run
(historical laps still downloading); stints 2023+. `entries` carries no `laps` column, so a
laps-completed reliability feature could not be built — recorded as a limitation, not imputed.

## 2. Hazard (Phase B)

Walk-forward logistic, refit before each dev race, C tuned on dev by log-loss (C = 0.02 selected).

| Model | AUC (L1) | AUC (L2) |
|---|---|---|
| Stored M07 (existing) | 0.551 | 0.558 |
| Refit with pre-race features | **0.517** | **0.522** |

The refit is **worse** than the existing model. It deliberately omits the weekend/practice columns M07
uses (`wet_q`, `rain_fc`, `newregs`, `rookie`, `new_team`, `fp_*`) because those were not the new
information being tested; the honest reading is that this feature set adds nothing to the existing
hazard, not that no feature set could. Either way, the classification half did not improve, so the
ordering half had no better signal to work with.

Calibration remains ragged (stored model: top decile predicts 0.212 against 0.145 observed).

## 3. Decoders (Phase C)

Paired per-race gains vs the champion, 10,000 resamples, seed 0 (positive = better):

| Variant | exact | MAE | ρ | winner | retired-entry MAE |
|---|---|---|---|---|---|
| C0, λ ∈ {0.5, 1, 2, 4} | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C1 (expected place, stored p) | −0.53 pts [−1.52, +0.52] | −0.017 | −0.0024 | 0.00 | −0.039 |
| C2 L1 (expected place, refit, L1) | **−0.53 pts [−1.08, −0.00]** | −0.005 | +0.0002 | 0.00 | +0.023 |
| C2 L2 (expected place, refit, L2) | −0.16 pts [−0.92, +0.61] | +0.009 | +0.0015 | +0.015 | +0.014 |

**C0 tested nothing.** All four λ produced identical metrics because the within-race spread of the
retirement probability averages 0.106 and λ ≤ 4, so the adjustment is under half a rank place and can
never cross a boundary. Reordering would begin around λ ≈ 10–20. That is a grid-design failure in the
pre-registered protocol, and it is reported as "untested", not as a null.

The deterministic decoders (C1/C2) do reorder, and every one is neutral to worse. C2 L1 is a small but
statistically negative result (interval excludes 0 on the loss side). C2 L2 is the least bad — MAE
+0.009, winner +0.015, exact −0.16 — but every interval includes 0, and it is the label definition that
the champion does not use.

## 4. Ablations

| Rung | Classification | Ordering |
|---|---|---|
| hazard features, no decoder | worse than stored (AUC 0.517 vs 0.551) | unchanged by construction |
| decoder with stored p, no refit | unchanged | C1 negative |
| decoder with refit hazard | worse | C2 negative |
| finisher-only safeguard | no performance correction was fitted on residuals anywhere, so there was nothing to contaminate; the separation is structural, not tuned | — |

## 5. Leakage and reproducibility

- Dev filter applied before any computation; the rebuilt feature table's 2026 rows are dropped first.
- Hazard for race *r* uses races < *r* only; first race falls back to an expanding prior.
- All rankings are `driverId`-tied; no metric reads score magnitude.
- One command reproduces the run; artifacts stored under the run folder.
- `entries` has 1,312 dev rows against the champion's 1,311 (one entry with no derived finishing
  order); the join is on `(race_id, driverId)` and asserts equality, so nothing is silently dropped.

## 6. Statistical uncertainty and multiplicity

Seven configurations (4 C0 + 3 C1/C2). One interval excludes 0 — C2 L1 exact, unfavourably. No
correction is needed for that conclusion: Holm can only widen intervals. The best point estimate among
the decoders (C2 L2 MAE +0.009) has an interval [−0.010, +0.029] that includes 0 and is below any
plausible effect size.

## 7. Limitations

- The refit hazard is under-specified relative to M07 (no weekend/practice features) and has no
  laps-completed reliability term; the AUC comparison is therefore not "all possible hazards".
- L2's definition treats `Disqualified` as a retirement; reasonable, but a choice.
- Laps are only available 2023+ in this clone, so no in-race or historical-lap rung was run.
- Post-hoc and exploratory: the hypothesis was chosen after D0, and even a pass would not have been
  confirmatory.

## 8. Recommendation

Retain `final`. Do not ship a retirement-aware decoder for the finishing order. The retirement channel
is closed for **order** accuracy: the pre-race signal is too weak, and using it costs finisher accuracy.
It remains justified for **probabilities** (RPS), where the simulator already uses it and improved
scores — a different objective, already delivered in plan 2.

## 9. Review record

_Pending: independent tester and skeptic passes are running against this run folder; findings will be
appended before the commit that closes E4._
