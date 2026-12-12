# Plan 4 — final audit and closure

Audit only. No model, feature, decoder or experiment was changed; no fitting; holdout untouched.
Branch `plan4/e4e5`, HEAD `31e52d2`, working tree clean at audit time.

**Closure recommendation: CLOSE WITH CONDITIONS** (§8). Four conditions, none of which invalidate the
findings, one of which (T4) must be met before the next fresh race.

---

## 1. Complete experiment ledger

Every row re-checked against its stored run folder, not against the plan text. "Post-hoc" means the
analysis consumes already-scored predictions; such results carry no decision weight under plan-3 §5.

| ID | Hypothesis | Implemented | Evaluated | Result | Defects found → corrections | Decision |
|---|---|---|---|---|---|---|
| **D0** | Where does error live? (diagnosis, not a model) | yes | yes, dev + descriptive third look | Retirements 26.9% of absolute error; ≥4-place errors 70.5% of MAE; winner hit flips (63.6% dev vs 45.6% third look); front over-rated / back under-rated | Gate criterion for E4 failed as written (back field 36.8% > retirements 26.9%); criterion restated explicitly after seeing D0 | Accepted as description |
| **E0** | Five-band exact table that did not exist | yes | yes, dev + third look | Reproduces every stored overall exact rate at 0.0; dev 1–3: grid 0.3586, latent 0.2576, reverse 0.4394, final 0.3636; third look flips | Dev `latent_111` has no stored `exact` column → reference recomputed (disclosed); no explicit max-race guard (sources are dev/third-look by construction) | Accepted (measurement) |
| **E1** | Band-specialised selection beats both parents | yes | yes, dev | 0.1673 exact: +0.34 pts [−3.07, +3.26] vs grid; −0.24 [−1.90, +1.38] vs `reverse_only` | Rule motivated by diagnostics on the same races; post-hoc; parents near-collinear (ρ 0.979) | **FAIL** — null |
| **E2** | Role split: `final` for ρ, `reverse_only` for exact | n/a (decision) | n/a | Pace column costs −1.85 pts exact, CI excluding 0 | none | Recorded decision; T3 on holdout decides |
| **E3** | Recalibrate the simulator matrix to realised grid-slot mass | yes | yes, dev (fit 2021, eval 2022–23 + optimistic all-dev) | 2022–23 D0 0.1318 → 0.1421 vs grid 0.1315: +1.06 [−1.79, +3.83]; RPS **worse** −0.0028 [−0.0042, −0.0014] | Mass-matching target infeasible (ceiling 0.2174 vs realised 0.2288) → grid-slot likelihood used instead, disclosed | **FAIL** — parity at best |
| **E4b** | Dispersion / band / lineage calibration corrects the compression | yes | yes, dev (post-hoc) | Rung A exactly 0.0 by proof (9 transforms); B negative everywhere; C λ=5 +0.60 pts exact [−1.50, +2.81] but MAE −0.104 [−0.160, −0.047], ρ −0.0136; finishers-only refit 0.1435 < 0.1512 | `top3_exact` computed as set-of-values (always 1.0) → fixed; `predictions.parquet` held metric tables → fixed (13,110 rows); `mae_fin` dropped by column collision → restored | **FAIL** — champion retained |
| **E4** | Retirement risk improves finishing order | yes | yes, dev; 2 superseded runs | Hazard refit AUC 0.506/0.519 vs stored 0.551/0.558 (restricted 4-of-14 features, cold start). C1 exact −0.08 pts, retiree MAE −0.034; C2 L2 exact −0.46; C0 grid never reordered (needs λ > 6.7) | C tuned over whole dev block (leakage) → tuned inside each history window; decoder double-counted slots / fell below place 1 / tie-broke on row order → all three fixed; float-zero "exclusion" withdrawn | **FAIL** — champion retained |
| **E6** | 2027 prerequisites | verified | n/a | Jolpica 2027 endpoints exist but empty; OpenF1 2027 sessions exist; 2027 missing from `ingest3.yaml:18` and the loader range; speed/sector fields fetched for Race sessions only; `fia_docs.py:539-546` raises without `expected_teams[2027]` | report's "unused speed fields" half-contradicted: already ingested for races | Prerequisites **partially** met |
| **A7** | Where in the field does error sit, and is it recoverable? | yes | yes, dev, diagnostic | 7/10 lineages Holm-significant on finishers (mercedes −1.26, williams +3.18); front bias mostly retirements (red_bull −1.71 all rows → −0.57); persistence ρ 0.69–0.89; driver≈car ρ 0.83; compression slope 0.710 vs grid 0.636; ≥96.3% of squared error unexplained | variance accounting is in-sample → declared lower bound; stores `decomposition.json` instead of `metrics.json` (convention deviation, benign) | Accepted as description |
| **E5** | In-race descriptive read at H5 | **no** | **no** | — | **Specification is a single plan row** (§3 below) | **NOT RUN — under-specified** |

**Not implemented and not claimed:** the deferred finisher-only constructor-strength correction (§7).

## 2. Ingestion status and data-quality findings

The chain (`entries → OpenF1+pits → historical laps → tables`) is **still running** at audit time. State is
assessed from the files, not the process.

| Dataset | Rows | Coverage | Findings |
|---|---|---|---|
| `entries.parquet` | 5,569 | 2014–2026, 275 races | **Complete.** 0 duplicate `(race_id, driverId)`; 0 missing `pos`, `grid`, `quali_pos`, `lineage`; `race_id` contiguous 1..275 |
| `laps.parquet` | 104,280 | **2023–2026 only** | 0 duplicates on `(season, round, driverId, lap)`; source 100% OpenF1; **historical 2014–2022 missing** |
| `pits.parquet` | 13,397 | 2014–2026 | 3,261 duplicate pairs on `(season, round, driverId, lap)`, **all cross-source** (Jolpica + OpenF1 for 2023+). Not corruption, but a dedupe policy is required before use |
| `stints.parquet` | 5,422 | 2023–2026 | 0 duplicates on the correct key `(season, round, driverId, stint_number)` |

Alignment: laps/pits/stints are keyed by `(season, round)`, not `race_id`; they join to `entries` on that
key and the per-season race counts match `entries` exactly (2023: 22, 2024: 24, 2025: 24, 2026: 23).
Driver IDs resolve — 0 unmatched.

**Remaining ingestion work:** historical Jolpica race laps for 2014–2022 (paced at 7.5 s/request under the
480/h guard; the current run has completed 0 of 9 seasons), then `scripts/ingest_plan3.py --tables` to
rebuild. Until then, any in-race analysis for dev 2021–22 is impossible from Jolpica laps; 2023 is
available from OpenF1.

## 3. Original E5 specification and readiness

The repository contains **one** E5 statement, in `docs/plans/plan-4.md` §3:

> **E5** | In-race descriptive read at H5 with `lam_x` fixed in advance | reported separately | 25% target

No E5 method card, no `E5` reference in `docs/plans/plan-3.md` (or `PLAN3.md` before the docs reorg),
no runner, no config, no dataset list, no acceptance criterion beyond the 25% figure. The nearest written
protocol is plan-3's **M19** in-race forecast (H4/H5/H6, `methodologies/M19_inrace`), which is a different
experiment and already completed.

Per the mission's own rule ("if the original E5 specification is unavailable or ambiguous, stop and
report the issue rather than improvising"), **E5 was not executed.**

| Requirement | Status |
|---|---|
| Hypothesis in falsifiable form | **missing** — "25% target" has no comparator, block or interval |
| Required datasets | inferable (race laps at 25% distance) but **not written**; historical laps also not ingested |
| Intended implementation | **missing** — M19 already does this with `lam_x` tuned; what "fixed in advance" fixes it *to* is unspecified |
| Evaluation methodology | **missing** |
| Acceptance criteria | partial (25%); no failure criterion, no CI rule, no block |
| Dependencies | race laps 2021–22 (**not ingested**), frozen champion scores (available) |

**Verdict: NOT READY.** Blocking gaps: the specification, and the historical laps. Writing E5 now would
be inventing it, which the mission forbids.

## 4. Research integrity audit

**Holdout.** `results/plan3/holdout_status.json` still reports `n = 0`, `verdict_state = "no verdict
(n < 20)"`, `fresh_race_ids = []`. `entries` now contains races 272–274 (65 rows, 2026 R21–23) but they
have **never been scored** — no Plan-4 runner reads them: E4b asserts `race_id ≤ 203`, E4 and A7 filter to
≤ 203, E1 asserts `split == dev`, E3 uses stored dev matrices. **`T4` is not in
`HOLDOUT_PREREG.md`** (grep returns nothing) — an outstanding condition, not a leak.

**Temporal leakage — found, fixed, verified in code.**
- E4 hazard C tuning used the whole dev block → now tuned on an inner chronological split of each race's
  history (`hazard_scores`, verified by `tests/test_e4_hazard_causality.py`).
- E4b/E4 ranking tie-breaks relied on row order (which is finishing order) → `driverId` keys, verified by
  `tests/test_e4_decoder.py` and the E4b invariance test.
- A7's variance accounting uses in-sample group means → declared as a lower bound on noise, not a causal
  decomposition.

**Metric definitions — one real ambiguity, now documented.** The stored exact rate 0.151156 is a **macro**
mean (per-race then averaged); the pooled rate is 0.15103. Both appear in reports; they differ by 0.0002
and the distinction is stated in `A7/README.md` and the back-field report. Similarly "share of error" is
36.8% of **absolute** error for back-field finishers (D0) but 75.4% of **squared** error (A7) — different
summaries of the same table, both now labelled. `podium` (top-3 overlap, 0.646) and `top3_exact` (set
equality, 0.197) are distinct and labelled in E4b.

**Statistical claims.** Holm applied where claimed (E4 decoder family, A7 lineages). One claim was
withdrawn: E4 C2 L1 exact "excluded 0" on a bootstrap percentile of −8.4e−19. E4's "C0 is a no-op"
is reported as *untested*, not as a null, because the pre-registered λ grid could not reorder.

**Artifacts.** All run folders carry `config.yaml`, `metrics.json`, `per_race_metrics.csv`,
`predictions.parquet` except: `A7` stores `decomposition.json` (no `metrics.json`) — convention deviation;
`E4_retirement/results/20261212-0509_…` is an empty directory left by a crashed attempt. Neither affects a
number. No leaderboard rows were added for the post-hoc diagnostics (E0/E1/E3/E4b/E4/A7); that is a
deliberate deviation from `CLAUDE.md` and is stated here rather than backfilled.

**Suite state — material, found late.** The tester's post-closure run at HEAD, **with `data/` populated**,
reports **161 failed / 1,166 passed / 224 skipped / 66 errors** (24 min, contended with the ingestion
chain). Its item-level diff against a baseline taken before the E4 tests existed is **0 new failures and
0 new errors** — the delta is exactly the 4 E4 tests passing — so nothing here is attributable to Plan 4
work. But the absolute figure is far worse than the 21 failures / 25 errors recorded earlier, when `data/`
was empty: most of the red is data-dependent (M19 65 failures, `score_rev1` 17F+6E, M14 14F, `final_rev1`
11F, m09 10F, m16 8F), and the earlier "25 M19 empty-data *errors*" now appears as 65 M19 *failures*.
Whether some of those are transient because ingestion was rewriting `data/` during the run is
**unverified** (not re-run with the chain quiet). This audit does not re-run the suite and does not fix
it; it records that the suite is not green and that a triage is owed before the next phase.

**Reports vs outputs.** Spot-checked and consistent: E4 (`champion` 0.1512 / 3.2358 / 0.6632; hazard AUC
0.506 / 0.519); E4b (`rung_a` all 0.0; C λ=5 exact 0.1572, MAE 3.3395, drop-one +0.006); A7
(`sse_share_back` 0.754, persistence 0.89 / 0.68 / 0.75). No contradiction found.

## 5. Holdout protection status

Intact. `n = 0` recorded; three fresh races now exist in `entries` but have not been scored; no runner can
reach them; the frozen config and row hashes still verify. **Unprotected gap:** `T4` (exact rate vs grid,
read at n ≥ 40) is not yet pre-registered. It must be written and hashed **before** the first fresh race is
scored, or the plan-3/4 exact-rate question loses its confirmatory test.

## 6. Outstanding issues

1. **T4 not pre-registered** — blocking for the next fresh race. Owner: main session, before 2026 R21+.
2. **Historical laps 2014–2022 not ingested** — blocks any in-race analysis of dev 2021–22 and therefore E5.
   Owner: ingestion chain (running), then `--tables`.
3. **Pits cross-source duplicates** — 3,261 pairs; a documented dedupe rule (prefer OpenF1 for 2023+,
   Jolpica before) is needed before pits feed any model. No current model reads them.
4. **E5 under-specified** — needs a written protocol (hypothesis, block, comparator, CI rule) or an explicit
   decision to drop it.
5. **2027 prerequisites** — `expected_teams[2027]`, 2027 seasons in `ingest3.yaml` and the loader, entry
   list (Jolpica empty as of 2026-12-12).
6. **Artifact conventions** — A7 `metrics.json`; empty `0509` run directory; leaderboard rows for post-hoc
   diagnostics deliberately omitted (recorded here).
7. **Suite is not green and the size is newly known** — 161 failed / 66 errors at HEAD with `data/`
   populated, none attributable to Plan 4 (item-level delta 0), but most are data-dependent and untriaged.
   Not verified whether ingestion concurrency contributes. Owed before the next phase (§4).

## 7. Deferred research (do not implement in Plan 4)

**H1 — finisher-only constructor-strength correction inside the likelihood.**

- *Motivation:* A7 — 7/10 lineages Holm-significant on classified finishers, persistent across seasons
  (ρ 0.69–0.89), concentrated at the back (36.8% of absolute error).
- *Mechanism:* a regularised **level** shift on the car-strength term inside `LatentModel`'s likelihood,
  fitted walk-forward on **classified finishers only**. Not a post-hoc rank offset (that is E4b, and it
  failed because it learned retirements).
- *Constraints:* chronological fitting; ridge/penalty on the shift; same dev-only tuning budget; no holdout
  access; paired per-race evaluation; ablations by lineage group and by season.
- *Pre-stated expectation and failure:* exact or MAE gain with a paired interval excluding 0 and no
  finisher-side regression; otherwise report that the bias is persistent but not correctable and retain
  `final`.
- *Reason for deferral:* A7 §10 recommendation; Plan 4 is closing and this is a modelling change.

## 8. Closure recommendation

**CLOSE PLAN 4, WITH CONDITIONS.** The research question of plan 4 was answered negatively and that answer
is well supported: five mechanisms (band selection, matrix recalibration, dispersion calibration,
retirement-aware ordering, and the earlier decoding family) were tested and none beats the champion or
grid order; two diagnostics (D0, A7) now explain where the error actually sits. Nothing in the audit
contradicts a stored result, and every defect found by the tester or skeptic is reflected in the committed
code and reports.

Conditions for closure:

1. **Pre-register `T4`** before the first fresh race (§5).
2. **Finish the 2014–2022 lap ingest** and rebuild tables (§2).
3. **Write the pits dedupe rule** before any model consumes pits (§6.3).
4. **Write or formally drop E5's protocol** — do not run it on the current one-liner (§3).
5. **Triage the red suite** — 161 failures / 66 errors at HEAD with data present (§4). None is a Plan-4
   regression, but the next phase cannot claim reproducibility until the data-dependent families are
   triaged and the transient-vs-permanent question is settled with ingestion quiet.

With those met, the next research phase starts from verified evidence: a documented null on five
mechanisms, a measured map of the error, one deferred hypothesis with a written protocol, and a holdout
that is still clean.
