# Plan 4 — final audit and closure (updated for the five closure conditions)

Audit and reproducibility task. No prediction feature, champion or model change. Branch `plan4/e4e5`,
HEAD at audit start `a56c808`, working tree carried only the new closure files. Holdout still untouched.

**Status: NOT reproducibility-ready.** Three of five conditions are complete (T4, pits dedupe, and the
ingestion audit itself); two are **BLOCKED** by the still-running ingestion; one (E5) awaits an owner
decision that this task is not authorised to make unilaterally.

---

## 1. Final closure-condition status

| # | Condition | Status | Evidence |
|---|---|---|---|
| 1 | T4 preregistration | **DONE — with a wiring gap** | `methodologies/P3_final/T4_PREREG.md`, sha256 `1883dab914b6460b3084e304bfb447474f351c2ef163680c0ee8b7362686ad8d`; `score.py` still computes T1–T3 only |
| 2 | Historical laps 2014–2022 | **BLOCKED** | 63 raw lap files present of ~180 races; `laps.parquet` still covers 2023–2026 only |
| 3 | Pit-stop deduplication | **DONE** | `src/pitlane/data/pits.py`, 11 tests passing, applied: 13,397 → 10,136 rows, 0 duplicate keys |
| 4 | E5 adjudication | **PENDING OWNER** | recommendation: **DROP**; rationale in §5, alternative preserved |
| 5 | Test-suite triage | **BLOCKED** | ingestion still writing; dataset manifest + procedure recorded (§6) |

## 2. T4 preregistration record

**Original specification recovered, with a recorded conflict.** The repo had only plan-4 §2 ("T4 (exact
rate vs grid) … read at n ≥ 40") and three method cards citing it. The frozen
`HOLDOUT_PREREG.md` §5 says something different: exact-vs-grid is **secondary**, "counts as met only if
the interval excludes 0 at n ≥ 20".

Resolution, filed as a **new pre-registration** (which the frozen file's preamble explicitly allows:
"a later change is a new pre-registration, and races run before that change cannot count for it"; n = 0
races have been scored, so it covers all of them):

- **Hypothesis:** on fresh-holdout races the frozen champion `final` has a higher mean per-race
  exact-position rate than starting-grid order.
- **Population:** every race with `race_id > 271` with a classified result, in date order; every scored
  entry. **Timestamp:** pre-race, post-qualifying (H2). **Prediction source:** the walk-forward score
  order from `plan3/final.py` via `score.py`; grid order with outcome-free `driverId` ties.
- **Test:** per-race `exact(final) − exact(grid)`; paired bootstrap 10,000 resamples, seed 0, 95%.
- **Read:** once, at the first point where **n ≥ 40**; no read at n = 20; no stopping.
- **Multiplicity:** Holm across **T1–T4** (family grows from three to four — stated as the cost of
  promoting the test).
- **Accept:** interval strictly above 0 after Holm. **Reject:** includes 0 or below → "grid order remains
  the best pre-race exact-hit predictor". Nothing "promising".
- **Leakage:** nothing tuned on `race_id > 271`; frozen config and row hashes verified by `score.py`
  before any scoring; this file's hash is reported with any reading.

**Gap, stated rather than hidden:** `score.py` lists three tests in `TESTS` and `holdout.py` writes the
T1–T3 payload. T4 is pre-registered but **not executable** until that code changes. That change is
outside this task's authorisation, so it is owed before the first fresh race.

## 3. Historical ingestion audit

Machine-readable: `results/plan4/ingestion_audit.json`; checksums §7.

| Dataset | Rows | Seasons | Key duplicates | Findings |
|---|---|---|---|---|
| `entries` | 5,569 | 2014–2026, 275 races | 0 `(race_id, driverId)` | **complete**; 0 missing `pos`/`grid`/`quali`/`lineage`; `race_id` contiguous |
| `laps` | 104,280 | **2023–2026 only** | 0 | 100% OpenF1; 358 null `lap_time_s`; **2014–2022 entirely missing** (all 9 seasons, 180 races) |
| `pits` | 13,397 → **10,136** after dedupe | 2014–2026 | 0 after dedupe | 3,261 cross-source pairs collapsed; 3,270 `duration_s` recovered from `lane_duration_s`; 16 nulls remain; one 2021 race absent |
| `stints` | 5,422 | 2023–2026 | 0 | OpenF1 only; expected by source |

Raw layer: `data/raw/plan3/jolpica_laps` holds **63 race files** (~3 seasons of ~180), downloaded newest
first, consistent with the chain being about a third through the 2014–2022 pass. `jolpica_pits` 275 files
and `openf1` 376 files complete. No partial record was deleted or "repaired"; the audit is descriptive.

**Remaining work:** finish `scripts/ingest_plan3.py --laps` (resumable; ≈120 races left at 7.5 s/request
under the 480/h guard), then `scripts/ingest_plan3.py --tables` to rebuild. Exact command in §9.

## 4. Pit-stop deduplication (specification)

Module `src/pitlane/data/pits.py`, tests `tests/test_pits_dedupe.py` (**11 passing**).

- **Key:** `(season, round, driverId, lap)`. `stop` is excluded **because OpenF1 leaves it null** — the
  first version of this module keyed on `stop`, and applying it to the real table collapsed **nothing**
  and flagged 3,279 rows as unkeyable. The real data found that defect; it is recorded here rather than
  quietly patched.
- **Precedence:** OpenF1 from 2023 (it has `lane_duration_s`, `time_of_day`), Jolpica before 2023;
  fallback to the other source when the preferred one has no row.
- **Exact duplicates** collapse. **Cross-source conflicts** keep the preferred row and log both durations.
  **Same-source duplicates on one lap** collapse to the first and are logged — a car cannot pit twice on a
  lap.
- **`duration_s` is filled from `lane_duration_s` only when null**, recorded per row in `duration_source`.
  That is a rename of the same measurement (Jolpica total pit-lane time vs OpenF1 lane time), not an
  estimate; nothing else is imputed.
- **Unkeyable rows** (missing `lap`) are kept and flagged. **Idempotent**; output order is stable.

**Result on the real table:** 13,397 → 10,136 rows; 3,261 conflicts collapsed; 0 duplicate keys remain;
`duration_s` nulls 3,286 → 16. Limitations: the two sources measure pit-lane time differently (Jolpica
`duration_s` is documented as total pit-lane time, not stationary time), OpenF1 rows carry no `stop`
number, and 16 stops still have no duration at all.

## 5. E5 — adjudication required

**Original specification:** one row, `docs/plans/plan-4.md` §3 — "In-race descriptive read at H5 with
`lam_x` fixed in advance | reported separately | 25% target". No hypothesis statement, no comparator, no
interval rule, no dataset list, no runner. The nearest written protocol is plan-3's **M19** in-race
forecast (H4/H5/H6), which is a different, completed experiment.

**Recommendation: DROP (option B).** Reasons, all traceable to stored results:

1. It duplicates M19, which already reported exact rates at H5: running order 0.2442 vs `latent_s2`
   0.2134 vs `gbm_s2` 0.2204 on dev — the model loses to running order at every horizon pair, and two
   intervals exclude 0 in the wrong direction.
2. The "25% target" was measured on **running order**, not on a model; it is a description of the
   information available in the race, not a hypothesis the champion could pass.
3. The only thing E5 would add — fixing `lam_x` instead of tuning it — changes an evaluation detail of a
   completed experiment, not the question. Re-running it cannot produce a new finding under plan-3 §5.
4. Its data prerequisite (race laps for dev 2021–22) is not ingested, so it cannot run now in any case.

**Alternative preserved (option A):** if the owner wants it, the recoverable protocol is "M19 stage-1
scores with `lam_x` frozen at the plan-2 value, H5 only, paired vs running order, dev + third look
descriptive" — but that is a re-analysis of stored M19 runs, not a new experiment, and should be labelled
as such.

**This task does not decide it.** Sign-off requested; until then E5 stays "not run / not dropped".

## 6. Test-suite triage — BLOCKED

The acceptance procedure requires a quiescent dataset. The ingestion chain **has not stopped** (task
`s1uyc8i0`, PID 7020, running since 11:50Z; `data/raw/plan3/jolpica_laps` still growing). Therefore the
suite was **not** run for acceptance, and the 161F/66E figure remains unclassified.

What is recorded so the run can be made reproducible the moment ingestion ends:

- **Dataset manifest:** `results/plan4/dataset_manifest.json` — HEAD `a56c808` (branch `plan4/e4e5`),
  `git status --porcelain`, Python/Pandas/NumPy versions, and sha256 per data file (§7).
- **Procedure:** confirm `shell_tasks` empty → re-run `scripts/plan4_closure_audit.py` to re-hash →
  `python -m pytest -q` once, log to `results/plan4/` → classify each failure as pre-existing defect /
  data-dependent / ingestion-transient / environment / regression / unknown → group by module (M19,
  score_rev1, M14, final_rev1, M09, M16 first) → state blocking status per group.
- **Evidence, not acceptance:** the tester's earlier run under contention reported 161 failed / 1,166
  passed / 224 skipped / 66 errors, with an item-level delta of **0 new failures and 0 new errors**
  against a pre-E4 baseline. That establishes no Plan-4 regression; it does **not** establish that the
  failures are permanent, because ingestion was active.

**Trade-off, for the owner:** stopping the chain now would unblock the suite triage immediately but forfeit
the remaining ~120 race downloads (resumable); letting it finish leaves condition 5 blocked for roughly
three more hours. The audit does not stop a running data job on its own authority.

## 7. Dataset checksums (at manifest time)

| File | sha256 (first 12) |
|---|---|
| `data/processed/entries.parquet` | `7cc1828f2939` |
| `data/processed/entries_feat.parquet` | `e4b708075b92` |
| `data/processed/entries2.parquet` | `e14515e87bc5` |
| `data/interim/plan3/laps.parquet` | `22b71f457313` |
| `data/interim/plan3/pits.parquet` | `994a6938b203` |
| `data/interim/plan3/stints.parquet` | `e94ca8ae1bf6` |

Full hashes, git state and environment: `results/plan4/dataset_manifest.json`. These hashes describe the
data **as audited**, not as it will be after the lap ingest finishes; re-run the script to refresh.

## 8. Git and artifact integrity

- Branch `plan4/e4e5`; no commits by any sub-agent; no historical artifact deleted.
- New in this task: `T4_PREREG.md` + `.sha256`, `src/pitlane/data/pits.py`, `tests/test_pits_dedupe.py`,
  `scripts/plan4_closure_audit.py`, `results/plan4/{dataset_manifest.json, ingestion_audit.json,
  pits_dedupe_audit.csv}`, and this update.
- Champion, frozen config, `HOLDOUT_PREREG.md` and `FREEZE.md` are **unmodified** — deliberately, because
  editing either would break `score.py`'s freeze verification. T4 is an amendment file for that reason.
- Holdout: `results/plan3/holdout_status.json` still `n = 0`; races 272–274 remain unscored and unread.

## 9. Remaining blockers

1. **Suite triage** — needs the ingestion chain to exit, then the §6 procedure. Highest priority for
   reproducibility.
2. **Historical laps 2014–2022** — `python scripts/ingest_plan3.py --laps` (resumable) then `--tables`.
3. **T4 wiring** — add T4 to `score.py`/`holdout.py` test list before the first fresh race.
4. **E5 decision** — owner sign-off on DROP (recommended) or the re-analysis path.
5. **2027 prerequisites** — `expected_teams[2027]`, 2027 seasons in `ingest3.yaml` and the loader, entry
   list.

## 10. Final closure recommendation

**Cannot certify reproducibility-ready.** Of the eight acceptance conditions: T4 preregistered ✅ (execution
wiring outstanding), pit dedupe documented and tested ✅, E5 decision ✖ (owner), historical ingestion ✖
(blocked), complete suite against a stable dataset ✖ (blocked), all failures classified ✖ (consequence),
no unexplained regression ✅ (item-level delta 0, but on a contended run), holdout untouched ✅.

Plan 4's **findings** are unaffected by any of this and stand as recorded: six mechanisms tested, all null
against the champion or grid; D0 and A7 describe where the error sits; one deferred hypothesis
(finisher-only constructor level correction) with a written protocol. What is missing is not evidence —
it is reproducibility plumbing: a quiet dataset, a triaged suite, and two owner decisions.
