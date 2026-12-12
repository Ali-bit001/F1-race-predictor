# E4 — retirement-aware prediction (post-hoc, exploratory)

**Status:** in progress
**Plan reference:** `docs/plans/plan-4.md` §7 and the E4 protocol
**Factors:** none changed. The champion's order model is untouched; only the decoder and the hazard are.

## Hypothesis

Retirements are 12.0% of entries and 26.9% of absolute error (D0). If the order model knew which cars
were likely not to finish, it could place them behind the finishers and improve exact rate and MAE.

**Not** the same question as "can we predict DNFs better". A better hazard with no order change is a
null for this work package.

## Method

1. **Label audit.** `L1 = ~classified` (the champion's convention) vs `L2` = official retirement
   (not classified, or classified with a status that is not a finish/`Lapped`/`+N Laps`).
2. **Hazard.** Walk-forward logistic, refit before each dev race on strictly earlier races, C tuned on
   dev by log-loss. Features: decayed driver and constructor DNF rates (8 and 16), circuit rates,
   experience, season count, grid, Q1 missing, pit-lane start.
3. **Decoders**, all deterministic given `(u, p)`:
   - **C0** `rank(u) + λ·p`, λ ∈ {0.5, 1, 2, 4} (pre-registered grid).
   - **C1 / C2** expected-place decoder:
     `E[place] = (1−p)·rank(u) + p·(n_fin + (rank_by_p + 1)/2)`, ordered ascending, `driverId` ties.
     C1 uses the stored M07 probabilities, C2 the refitted hazard.
4. **Finisher-only safeguard.** No performance correction is fitted on residuals anywhere, so the
   E4b contamination cannot occur here. The hazard is fitted on all entries because retirement is its
   target; that is the correct separation.

## Leakage notes

Dev only (`race_id ≤ 203`, asserted before use); the rebuilt `entries_feat.parquet` now also contains
2026 races, so it is filtered to dev first. Offsets/probabilities for race *r* come from races < *r*.
Ties are `driverId`-based, never row order.

## Results

Run `results/20261212-0518_e4_retirement_dev`. Report: `results/plan4/E4_REPORT.md`.
**Verdict: FAIL — champion retained.** (The earlier `20261212-0510` run is kept but superseded: its
decoder double-counted finisher slots.)

| Variant | exact vs champion | MAE | ρ | finisher MAE | retiree MAE | entries reordered |
|---|---|---|---|---|---|---|
| C0 (λ 0.5–4) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0% |
| C1 (stored p) | −0.08 pts [−0.53, +0.38] | −0.003 | −0.0005 | −0.006 | **−0.034 [−0.071, −0.006]** | 3.3% |
| C2 L1 | 0.00 pts | −0.002 | 0.00 | +0.0001 | +0.009 [0.000, +0.025] | 0.5% |
| C2 L2 | −0.30 pts [−0.68, 0.00] | −0.005 | +0.0003 | +0.002 | +0.003 | 2.8% |

Hazard: refit AUC 0.517 (L1) / 0.522 (L2) against the stored M07 0.551 / 0.558 — but the refit has only
4 of M07's 14 features and cold-starts on dev, so this shows the restricted set adds nothing, not that
the best hazard fails.

## What we learned

- The retirement target was under-counted: 33 dev entries (2.52%) are classified but officially retired.
  Running both labels changed nothing material.
- A better hazard was not achieved with pre-race features only; the refit is worse than the existing
  model, so the "classification" half failed independently of the ordering half.
- The expected-place decoder reorders, and every version is neutral-to-worse. C0's fixed λ grid could
  not reorder at all (within-race probability spread ≈ 0.106, so λ ≤ 4 shifts by < half a place) — that
  rung tested nothing, which is reported as such rather than as a null result.
- Retirements are mostly luck at the pre-race horizon: the DNF signal that exists is small, and using it
  to reorder costs finisher accuracy.

## Open questions

A retirement channel may still be worth its keep for *probabilities* (RPS), where the simulator already
uses it and showed benefit, rather than for the finishing order. That is out of scope here.
