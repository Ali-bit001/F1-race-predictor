# E4 — retirement-aware prediction: experiment report

**Verdict: FAIL.** The champion (`final`) is retained. No retirement-aware decoder improves the
finishing order, and the hazard refit adds nothing.

Branch `plan4/e4e5` · run `methodologies/E4_retirement/results/20261212-0524_e4_retirement_dev` ·
dev 2021–23, 66 races, 1,311 entries · holdout and 2024–26 untouched (`race_id ≤ 203`).

> Two earlier runs are kept in the tree and are superseded. `0510` had an incoherent decoder
> (double-counted finisher slots, expectations above `n`). `0518` had a decoder whose rank scaling fell
> below place 1 and whose hazard tuned C over the whole dev block — leakage the tester's causality test
> caught. Both are fixed here; the sign never changed.

## 1. Data audit (Phase A)

| Label | Definition | Entries | Share |
|---|---|---|---|
| L1 | `dnf = ~classified` (champion convention) | 157 | 11.98% |
| L2 | official retirement: not classified, **or** classified with a non-finish status | 190 | 14.49% |
| — | classified but retired | **33** | **2.52%** |

Finish statuses are exactly `Finished`, `Lapped`, `+1/+2/+3/+6 Laps`; no unclassified entry carries a
finish status. The 33 are `Retired` 16, `Collision`/`Collision damage`/`Engine`/`Fuel pressure`/`Gearbox`/
`Disqualified` 2 each, and four singletons. Above the protocol's 2% gate, so both labels ran; nothing
material changed (§3). Coverage: pits 2014–2026 complete, race laps 2023–2026 only at run time,
`entries` has no `laps` column so no laps-based reliability term.

## 2. Hazard (Phase B) — restricted on purpose, and it shows

Walk-forward logistic; C tuned **inside** each race's history window (inner 70/30 chronological split),
so the penalty for race *r* never sees race *r* or later.

| Model | AUC (L1) | AUC (L2) |
|---|---|---|
| Stored M07 | 0.551 | 0.558 |
| Refit, restricted features | **0.506** | **0.519** |

The refit has 4 of M07's 14 features — `wet_q`, `rain_fc`, `newregs`, `rookie`, `new_team`, `fp_*`,
`drv_inc_ew16`, `con_mech_ew16`, `circ_dnf` are absent from the rebuilt feature table — and cold-starts on
dev. Reading: *this restricted hazard adds nothing*. It is not a test of the best available hazard, and
the report does not claim otherwise.

## 3. Decoders (Phase C)

`E[place] = (1−p)·rank_fin + p·(n_fin + (n−n_fin)·rank_ret/n)`, both components in `[1, n]`, `driverId`
ties in `p` so a constant hazard cannot fall back on row order.

Paired per-race gains vs champion, 10,000 resamples, seed 0 (positive = better):

| Variant | exact | MAE | ρ | finisher MAE | retiree MAE | entries reordered |
|---|---|---|---|---|---|---|
| C0, λ ∈ {0.5,1,2,4} | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.0%** |
| C1 (stored p) | −0.08 pts | −0.003 | −0.0005 | −0.006 | **−0.034** | 3.3% |
| C2 L1 (refit) | −0.08 pts | −0.006 | −0.0005 | −0.003 | 0.000 | 0.9% |
| C2 L2 (refit) | −0.46 pts | −0.006 | +0.0006 | −0.001 | −0.006 | 3.4% |

Every interval includes 0 except C1's retiree MAE. **C0 tested nothing**: the within-race spread of p
averages 0.106 and the largest adjacent-rank Δp is 0.149, so the first reorder needs λ > 6.7 (median race
≈ 27); the pre-registered grid sat below that threshold. Reported as untested, not as a null.

The coherent decoder moves at most 3.4% of entries and is neutral-to-worse everywhere. Retirement-aware
reordering does not help the order; C1 even degrades the retiree entries it was built for.

## 4. Ablations

| Rung | Classification | Ordering |
|---|---|---|
| hazard only | restricted set worse than M07 | unchanged by construction |
| decoder only (stored p) | unchanged | neutral on order, adverse on retiree error |
| both | worse | reorders <3.5% of entries, no gain |
| finisher-only safeguard | no residual-fitting correction exists in E4; hazard is fitted on all entries because retirement is its target | finisher MAE reported, not dropped |

## 5. Leakage, artifacts, reproducibility

- Dev filter before computation, including against the 2026 rows now in `entries_feat`.
- Hazard for race *r* uses races < *r*; **C is tuned inside that window** (fixed after the tester's
  causality test failed against the first version).
- `driverId` tie-break in both the hazard ranking of `p` and the decoder; no metric reads score
  magnitude.
- `entries` has 1,312 dev rows against the champion's 1,311 (one entry without a derived finishing
  order); the join asserts equality on `(race_id, driverId)`.
- `predictions.parquet` stores per-entry decoded predictions; `mae_fin` restored after a column
  collision had silently dropped it in the first version.

## 6. Statistical uncertainty and multiplicity

Seven configurations. No favourable interval on any metric. Two adverse: C1 retiree MAE
(−0.034, interval excluding 0) and C1 finisher MAE on the earlier run. Holm has nothing to correct.

## 7. Limitations

- Restricted hazard; no laps-based reliability term; laps only 2023+ in this clone.
- L2 treats `Disqualified` as retirement (2 rows).
- Post-hoc: the hypothesis was chosen after D0, so a pass would not have been confirmatory.

## 8. Recommendation

Retain `final`. Close the retirement channel for **order** accuracy. It remains justified for
**probabilities** (RPS), where the simulator already uses it and improved scores in plan 2.

## 9. Review record

**Tester** — added `tests/test_e4_decoder.py` and `tests/test_e4_hazard_causality.py` (4 tests, passing at
HEAD) and re-derived every E4 number independently: champion 0.151156 / 3.2358 / 0.6632, and both the
`0524` candidates and the superseded `0510` reproduce bit-exactly under their respective code generations.

Three findings, adjudicated here:

1. **The protocol's "p = 0 keeps its champion place" bullet is retracted.** It is incompatible with any
   retirement reordering: with `p = [0.9, 0.1, 0, 0, 0]` a zero-risk car behind a likely retiree moves up a
   place by construction. The **formula governs**; the test asserts the coherent properties (permutation,
   bounds, `p ≡ 0` identity, relative order among `p = 0` cars, outcome-free ties). No shipped number is
   affected — no stored probability is 0 (minima 0.018–0.031).
2. **The hazard tuning leak was real in the superseded code and is fixed.** On the stored dev panel it did
   not bite (r = 170: best C unchanged under truncation and scrambling), but the synthetic probe moved
   `p` by up to 0.124, which is why the causal fix was required rather than excused.
3. **`0510`'s `predictions.parquet` held metric tables, not predictions.** Fixed in `0518`/`0524`; `0509`
   is an empty folder from a crashed attempt. Both are recorded, not hidden.

**Skeptic** — confirmed every stored number and the FAIL verdict; found the decoder defect, the dropped
finisher metrics, the `predictions.parquet` contract breach, and the floating-point "exclusion" now
withdrawn. The hazard framing was corrected per its main objection (restricted feature set, cold start).
