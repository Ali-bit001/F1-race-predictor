# Plan 4 — final audit and closure (post-triage)

Audit and reproducibility task. No prediction feature, champion or model change. Branch `plan4/e4e5`.

**Status: NOT reproducible-ready — and the reason is now specific rather than generic.** Three of five
conditions closed; E5 decided (DROP); historical ingest stopped at owner request; the acceptance suite was
run on a quiet dataset and **classified**, and it exposed a freeze-integrity blocker that outranks
everything else in this report.

---

## 1. Closure-condition status

| # | Condition | Status | Evidence |
|---|---|---|---|
| 1 | T4 preregistration | **DONE — wiring outstanding** | `methodologies/P3_final/T4_PREREG.md`, sha256 `1883dab9…86ad8d`; `score.py` still computes T1–T3 |
| 2 | Historical laps 2014–2022 | **BLOCKED — partial, stopped by owner** | 63 raw race files of ~180; `laps.parquet` still 2023–2026 only; resumable |
| 3 | Pit-stop deduplication | **DONE** | `src/pitlane/data/pits.py`, 11 tests; 13,397 → 10,136 rows, 0 duplicate keys |
| 4 | E5 adjudication | **DONE — DROP** | owner decision; recorded in `plan-4.md` §3/§8 and §5 below |
| 5 | Test-suite triage | **DONE — reveals a blocker** | quiet-dataset run: 161 failed / 1,177 passed / 224 skipped / 66 errors in 35:41; causes §6 |

## 2. T4 preregistration record

**Conflict found and resolved.** The frozen `HOLDOUT_PREREG.md` §5 treats exact-vs-grid as **secondary at
n ≥ 20**; plan-4 §2 makes **T4 primary at n ≥ 40**. Filed as a **new pre-registration** — which the frozen
file explicitly permits ("a later change is a new pre-registration, and races run before that change cannot
count for it") and which is legal because n = 0 races have been scored.

Fixed in `T4_PREREG.md` (sha256 `1883dab914b6460b3084e304bfb447474f351c2ef163680c0ee8b7362686ad8d`):
hypothesis (`final` beats grid on per-race exact rate), population (`race_id > 271`, classified, date
order), timestamp (pre-race, post-qualifying), prediction source (walk-forward `plan3/final.py` path; grid
with outcome-free ties), paired bootstrap 10,000/seed 0, **single read at n ≥ 40**, **Holm across T1–T4**
(family widened from three, cost stated), accept/reject, and leakage rules.

**Outstanding:** `score.py`/`holdout.py` list three tests; T4 is registered but not executable until that
code changes. This task was not authorised to modify scoring code.

## 3. Historical ingestion audit

`results/plan4/ingestion_audit.json` · `results/plan4/dataset_manifest.json`.

| Dataset | Rows | Seasons | Dups on key | Findings |
|---|---|---|---|---|
| `entries` | 5,565 (5,504 ≤ race 271 + fresh) | 2014–2026, 275 races | 0 | complete; 0 missing `pos`/`grid`/`quali`/`lineage` |
| `laps` | 104,280 | **2023–2026 only** | 0 | 100% OpenF1; 358 null lap times; **`position` column absent** (see §6) |
| `pits` | 13,397 → **10,136** | 2014–2026 | 0 after dedupe | 3,261 cross-source pairs collapsed |
| `stints` | 5,422 | 2023–2026 | 0 | OpenF1 only |

Raw layer: 63/≈180 historical lap race files (newest-first), `jolpica_pits` 275 and `openf1` 376 complete.
Ingestion was **stopped on owner instruction** to enable a quiet suite; the remaining ~120 races are
resumable with `python scripts/ingest_plan3.py --laps` then `--tables`. Nothing partial was deleted.

## 4. Pit-stop deduplication

`src/pitlane/data/pits.py` + `tests/test_pits_dedupe.py` (11 passing). Key `(season, round, driverId, lap)`
— **`stop` is excluded because OpenF1 leaves it null**; the first version keyed on it and collapsed
nothing on the real table (3,279 rows flagged unkeyable). Precedence OpenF1 ≥ 2023 / Jolpica before;
cross-source conflicts keep the preferred row and log both durations; same-source duplicates on a lap
collapse (a car cannot pit twice on a lap); `duration_s` filled from `lane_duration_s` **only when null**,
recorded in `duration_source` — a rename of the same measurement, not an imputation; unkeyable rows kept.
Idempotent, stable order. Result: 13,397 → 10,136 rows, 3,261 conflicts collapsed, 0 duplicate keys,
durations null 3,286 → 16.

## 5. E5 — decision: **DROP** (owner, 2026-12-12)

Original spec was one line in plan-4 §3. Dropped for four traceable reasons: (1) it duplicates plan-3's
M19, which lost to running order at every horizon pair (H5 exact: running order 0.2442 vs `latent_s2`
0.2134 vs `gbm_s2` 0.2204); (2) the 25% figure describes **running order**, not a model, so it is not a
hypothesis the champion could pass; (3) fixing `lam_x` changes an evaluation detail of a finished
experiment, not the question, so it cannot yield a new finding under plan-3 §5; (4) its lap prerequisite
was never ingested. The alternative (re-analysis of stored M19 runs with `lam_x` frozen) is preserved in
the record but not scheduled. Recorded in `docs/plans/plan-4.md` §3 and §8.

## 6. Test-suite triage (quiet dataset)

**Environment:** ingestion stopped, PID 7020 gone, no writer on `data/`; dataset re-hashed immediately
before the run (HEAD `4e6a154`, manifest §7).

**Result, verbatim:** `161 failed, 1177 passed, 224 skipped, 5 xfailed, 153 warnings, 66 errors in
2141.40s (0:35:41)`. The failed and error counts are **identical** to the earlier contended run, so none
of them is an ingestion-transient artefact.

| Group | F | E | Root cause | Pre-Plan-4? | Blocks? |
|---|---|---|---|---|---|
| M19 | 65 | 0 | `laps.parquet` lacks `position`; dev 2021–22 laps also absent | yes (data build) | in-race work only |
| `m20` / `m20_phase2` / `a3` | 5 | 60 | fixture errors on the same lap-table schema + missing seasons | yes | M20/A3 re-runs only |
| `score_rev1` | 17 | 6 | **freeze row-hash mismatch** (`DataIntegrityError`) | yes (data rebuild) | **yes — holdout** |
| M14 | 14 | 0 | freeze hash + bitwise reproduction against rebuilt data; 4 are CRLF byte-prefix | mixed | M14 re-runs only |
| `final_rev1` | 11 | 0 | frozen-constant and reproduction statements vs rebuilt data | yes | plan-3 reproduction |
| M09 | 10 | 0 | recomputed feature table no longer reproduces stored runs | yes | M09 re-runs only |
| M16 | 8 | 0 | frozen hash + S3 reference numbers | yes | M16 re-runs only |
| `final` | 6 | 0 | reproduction against rebuilt data | yes | plan-3 reproduction |
| `leakage_plan2` | 3 | 0 | truncation test on rebuilt features — **not yet explained** | yes | needs investigation |
| `ingest3` / `score` / `r10` / `m10_rev3` / `rolling` | 3 each | — | schema and hash drift; `rolling` includes the old `PLAN3.md` path | yes | module-specific |
| `m11` / `audit` | 2 each | — | pinned card values (1312 vs 1311 rows) | yes | card accuracy |
| `m10_model` / `m18` / `a3` | 1 each | — | hash/value pins | yes | module-specific |

**The dominant root cause is one thing, and it is serious.** `holdout.assert_unchanged` refuses to score:

```
data/interim/plan3/laps.parquet: columns missing ['position']
data/processed/entries.parquet:     rows changed or missing in groups [...] (272 of 272 groups; rows now 5504, at freeze 5503)
data/processed/entries2.parquet:    rows changed or missing in groups [...] (272 of 272 groups; rows now 5504, at freeze 5503)
```

Two distinct problems:
1. **Schema drift in `laps.parquet`** — the rebuilt table dropped a `position` column the freeze expects.
2. **Row-hash drift in `entries`/`entries2`** — *every* one of the 272 frozen race groups now differs, not
   merely the appended 2026 races. The freeze pre-registration states "Rows for race_id ≤ 271 must not
   change". They did.

What this does **not** mean: it is not evidence that the champion's dev numbers changed (E4/A7 re-derived
them from stored predictions at 0.0), and it is not a Plan-4 regression (item-level delta vs the pre-E4
baseline is 0). What it does mean: **the frozen holdout can no longer be scored against a fresh data build
until the divergence is explained or a new freeze records it.** That is the single largest blocker, ahead
of T4 wiring.

`leakage_plan2` failing on rebuilt features is the one group that could indicate a real defect rather than
drift. It is flagged **unknown / requires investigation** and is not dismissed.

## 7. Dataset checksums (quiet-state manifest)

HEAD `4e6a154`, branch `plan4/e4e5`; full hashes and environment in `dataset_manifest.json`.

| File | sha256 (12) |
|---|---|
| `entries.parquet` | `7cc1828f2939` |
| `entries_feat.parquet` | `e4b708075b92` |
| `entries2.parquet` | `e14515e87bc5` |
| `laps.parquet` | `22b71f457313` |
| `pits.parquet` | `994a6938b203` |
| `stints.parquet` | `e94ca8ae1bf6` |

## 8. Git and artifact integrity

Branch `plan4/e4e5`; no sub-agent commits; no historical artifact deleted; `PLAN3.md` path issue fixed
earlier remains fixed. New in this task: T4 prereg + hash, `pitlane/data/pits.py`, pit tests, the closure
audit script, manifest/ingestion/pits audits, `pytest_triage.log`, and the doc updates. Champion, frozen
config, `HOLDOUT_PREREG.md` and `FREEZE.md` unmodified — intentionally, since editing them would break
`score.py`'s verification. Holdout: `n = 0`, races 272–274 unscored and unread.

## 9. Remaining blockers, ordered

1. **Freeze/data divergence — now audited, still blocking.** See
   `results/plan4/FREEZE_RECONCILIATION_REPORT.md` (decision **C**): pits and all four external tables
   reproduce exactly; `entries` differs only by the `date` dtype resolution (`us` vs `ns`) plus **one added
   row** in race 200; `entries2` differs in all 272 groups with no reconciling column (value change in
   derived weekend features, raw inputs overwritten); `laps` is not reproducible (322,579 → 100,999 rows,
   2014–2022 never re-downloaded, `position` absent). The holdout stays blocked; old and new results are not
   comparable; no freeze amendment is possible yet.
2. **Suite triage follow-ups** — `leakage_plan2` (3) needs root-cause work; the hash-drift families will
   pass once (1) is resolved.
3. **Historical laps 2014–2022** — resumable ingest (~120 races), then `--tables`; also restores
   `position` so M19/M20/A3 fixtures run.
4. **T4 wiring** — add T4 to `score.py`/`holdout.py`.
5. **2027 prerequisites** — `expected_teams[2027]`, 2027 in `ingest3.yaml` + loader, entry list.

## 10. Final recommendation

**Do not open the next research phase yet.** Plan 4's *findings* are intact and unchanged — six mechanisms
tested and all null against the champion or grid, D0/A7 describing where the error lives, one deferred
hypothesis with a written protocol. But the acceptance gate is not met: two conditions were blocked by the
data state (one now resolved only by stopping the ingest), and the triage that was meant to certify
reproducibility instead found that **the frozen dataset no longer rebuilds to itself**.

That is the honest headline of this task: the test suite's redness is not noise and not a Plan-4
regression — it is the freeze check doing its job. Resolve the freeze/data divergence first; everything
else (T4 execution, holdout scoring, the deferred likelihood correction) is downstream of it.
