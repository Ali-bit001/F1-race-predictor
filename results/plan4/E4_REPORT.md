# E4 — retirement-aware prediction: experiment report

**Verdict: FAIL.** The champion (`final`) is retained. No retirement-aware decoder improves the
finishing order, and the hazard refit — deliberately restricted — adds nothing.

Branch `plan4/e4e5` · run `methodologies/E4_retirement/results/20261212-0518_e4_retirement_dev` ·
dev 2021–23, 66 races, 1,311 entries · holdout and 2024–26 untouched (`race_id ≤ 203`, asserted).

> **Supersedes** the first E4 run `20261212-0510_e4_retirement_dev`, which is kept in the tree. The
> decoder in that run double-counted finisher slots, so its larger movements (−0.53 pts) were partly an
> artifact of incoherent slot arithmetic. The corrected decoder is below; the sign is unchanged.

## 1. Data audit (Phase A)

| Label | Definition | Entries | Share |
|---|---|---|---|
| L1 | `dnf = ~classified` (champion convention) | 157 | 11.98% |
| L2 | official retirement: not classified, **or** classified with a non-finish status | 190 | 14.49% |
| — | classified but retired | **33** | **2.52%** |

The 33: `Retired` 16, `Collision` 2, `Collision damage` 2, `Engine` 2, `Fuel pressure` 2, `Gearbox` 2,
`Disqualified` 2, `Accident`, `Front wing`, `Hydraulics`, `Power Unit`, `Vibrations` 1 each. Finish
statuses are exactly `Finished`, `Lapped`, `+1/+2/+3/+6 Laps`; none is unclassified and no unclassified
entry carries a finish status. `Disqualified` counted as retirement in L2 is a judgement call affecting
2 rows. Above the protocol's 2% gate, so both labels ran side by side; nothing material changed (§3).

Coverage: pits complete 2014–2026; race laps 2023–2026 only at run time (historical laps still
downloading); stints 2023+. `entries` has no `laps` column, so a laps-completed reliability feature could
not be built — recorded, not imputed.

## 2. Hazard (Phase B) — restricted on purpose, and it shows

Walk-forward logistic, refit before each dev race, C ∈ {0.02, 0.1, 0.5, 2.0} selected by dev log-loss
(C = 0.02, the grid edge).

| Model | AUC (L1) | AUC (L2) |
|---|---|---|
| Stored M07 (existing) | 0.551 | 0.558 |
| Refit, restricted feature set | **0.517** | **0.522** |

This is **not** a test of the best available hazard. The refit has 4 of M07's 14 features — `wet_q`,
`rain_fc`, `newregs`, `rookie`, `new_team`, `fp_laps`, `fp_missing`, `drv_inc_ew16`, `con_mech_ew16`,
`circ_dnf` are absent from the rebuilt feature table — and it cold-starts on the 66 dev races while M07
walked forward with pre-2021 history. The correct reading: *this restricted hazard adds nothing*, and the
ordering rungs therefore had no better signal to use. Saying "the classification half failed" would
overstate what was tested.

Calibration remains ragged (stored model: top decile predicts 0.212 against 0.145 observed).

## 3. Decoders (Phase C)

Decoder: `E[place] = (1−p)·rank(u)·(n_fin/n) + p·(n_fin + rank_by_p·(n−n_fin)/n)`, ordered ascending,
`driverId` ties. It now bounds every expectation to `[1, n]`, compresses finishers into the slots the
race is expected to fill, and is exactly order-preserving when `p ≡ 0`.

Paired per-race gains vs champion, 10,000 resamples, seed 0 (positive = better):

| Variant | exact | MAE | ρ | winner | finisher MAE | retiree MAE | entries reordered |
|---|---|---|---|---|---|---|---|
| C0, λ ∈ {0.5,1,2,4} | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.0%** |
| C1 (stored p) | −0.08 pts [−0.53, +0.38] | −0.003 | −0.0005 | 0.00 | −0.006 | **−0.034 [−0.071, −0.006]** | 3.3% |
| C2 L1 (refit) | 0.00 pts | −0.0015 [−0.0045, 0.0000] | 0.00 | 0.00 | +0.0001 | +0.009 [0.000, +0.025] | 0.5% |
| C2 L2 (refit) | −0.30 pts [−0.68, 0.00] | −0.005 | +0.0003 | 0.00 | +0.002 | +0.003 | 2.8% |

**C0 tested nothing.** All four λ reproduce the champion exactly: the within-race spread of p averages
0.106, the largest adjacent-rank Δp is 0.149, so the first reorder in any race needs λ > 6.7 (median race
≈ 27). The pre-registered grid sat entirely below that threshold. Reported as untested, not as a null.

**The coherent decoder barely acts, and where it acts it is neutral to worse.** At most 3.3% of entries
move. The one interval excluding 0 is adverse: C1 makes *retirement* error worse by 0.034 places
[−0.071, −0.006], i.e. the decoder degrades precisely the entries it was built for. C2 L2's exact loss
(−0.30 pts [−0.68, 0.00]) sits on the boundary.

## 4. Ablations

| Rung | Classification | Ordering |
|---|---|---|
| hazard features, no decoder | restricted set worse than M07 | unchanged by construction |
| decoder with stored p | unchanged | C1: neutral on order, adverse on retiree error |
| decoder with refit hazard | worse | C2: reorders 0.5–2.8% of entries, no gain |
| finisher-only safeguard | no performance correction was fitted on residuals anywhere; the hazard is fitted on all entries because retirement is its target | separation structural, and finisher MAE is reported above rather than dropped |

## 5. Leakage, artifacts, reproducibility

- Dev filter applied before computation, including against the 2026 rows now present in `entries_feat`.
- Hazard for race *r* uses races < *r*; the first race falls back to an expanding prior.
- `entries` has 1,312 dev rows vs the champion's 1,311 (one entry with no derived finishing order); the
  join is on `(race_id, driverId)` and asserts equality, so nothing is silently dropped.
- **Fixed after review:** `predictions.parquet` now stores per-entry decoded predictions (6,555 rows,
  5 variants) instead of per-race metric tables; the finisher metrics that a column-name collision had
  silently dropped (`mae_fin`) are restored to `paired_gains.csv`.

## 6. Statistical uncertainty and multiplicity

Seven configurations (4 C0 + 3 C1/C2). On the primary exact/MAE family there are **no favourable
intervals**; two adverse ones exist (C1 retiree MAE; C2 L1 retiree MAE touching 0). Holm has nothing to
correct because no claim survives uncorrected. The earlier run's "C2 L1 exact excludes 0" is withdrawn:
it rested on a bootstrap percentile of −8.4e−19.

## 7. Limitations

- The refit hazard is under-specified by construction (above) and has no laps-based reliability term.
- L2 treats `Disqualified` as a retirement; 2 rows.
- Laps exist only for 2023+ here, so no in-race or historical-lap rung was run.
- Post-hoc and exploratory: the hypothesis was chosen after D0, and even a pass would not be
  confirmatory.

## 8. Recommendation

Retain `final`. Do not ship a retirement-aware decoder for the finishing order: the pre-race signal is
weak, and the coherent decoder either does nothing or costs retiree accuracy. The channel remains
justified for **probabilities** (RPS), where the simulator already uses it and improved scores in
plan 2 — a different objective, already delivered.

## 9. Review record

**Skeptic** (independent, read-only) confirmed every stored number and the FAIL verdict, and found:
- the hazard comparison is unfair to the refit (restricted feature set, cold start, C at grid edge) —
  the framing is corrected in §2;
- the original decoder double-counted finisher slots and produced expectations above `n` — **fixed**,
  and the corrected run is this report's run;
- `predictions.parquet` stored metric tables, not predictions — **fixed**;
- finisher metrics were silently dropped by a column collision — **fixed**;
- C2 L1's "interval excludes 0" was a floating-point artifact — **withdrawn**.
The skeptic also reported the method card missing; `methodologies/E4_retirement/README.md` exists and was
committed with the first run, before the review finished.

**Tester:** independent tests and full-suite results are appended when the pass completes.
