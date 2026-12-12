# Freeze reconciliation report

Forensic audit of the plan-3 freeze against the rebuilt dataset. No modelling, no holdout scoring, no
freeze amendment, no data modified.

**Decision: C — differences remain unexplained.** Part of the divergence is fully explained and
verifiable (entries, pits, external tables); `entries2` is not, and `laps.parquet` cannot be reproduced at
all. The holdout stays blocked.

---

## 1. Evidence preserved

| Item | State |
|---|---|
| `methodologies/P3_final/FREEZE.md`, `freeze_rowhash.json`, `HOLDOUT_PREREG.md` | untouched; hashes recorded in `dataset_manifest.json` |
| `results/plan3/holdout_status.json` | untouched, `n = 0` |
| Rebuilt dataset | left in place, hashed (`results/plan4/dataset_manifest.json`) |
| Raw downloads | `data/raw` **all written 2026-12-12 03:59–06:36** — originals overwritten by this session's ingestion |
| Git | branch `plan4/constructor-strength`, work committed before this audit |

## 2. What the freeze actually preserved

`freeze_rowhash.json` stores, per file: sorted `columns`, `group_cols`, **a hash per group** (group =
`race_id`, or `season-round` for laps), total `n_rows`, and a file digest. For the four external CSVs it
stores **a hash per row**.

It does **not** store the rows themselves. So a cell-level diff against the original is impossible for
parquet; group-level attribution is the finest resolution available. The CSV files are the exception —
and they match exactly, which is what proves the comparison machinery is sound.

## 3. Findings

### 3.1 `pits.parquet` and the external tables — reproduce exactly

- pits: 13,197 rows, **271/271 groups match, file digest equal**.
- `lineage.csv`, `circuits.csv`, `power_units.csv`, `scheduled_laps.csv`: **all row hashes equal**.

This rules out an environment or tooling artefact: the digest function is stable across pandas 2.3.3
(the freeze) and 3.1.2 (this environment).

### 3.2 `entries.parquet` — explained: a dtype change plus one added row

- Raw comparison: **272/272 groups differ**, rows 5,504 vs 5,503.
- The rebuilt file stores `date` as `datetime64[us]`; the freeze build wrote `datetime64[ns]`.
  `hash_pandas_object` includes the datetime resolution, so every row's hash changed.
- **After casting `date` to ns: 271 of 272 groups match exactly.** One group remains: `race 200`.
- Race 200 now has **20 rows**; the freeze had 19. The extra row is `(race_id 200, alonso, 2023 R19,
  grid 13, pos 18, status Retired, classified False)` — the one entry the champion never scored.
- Independent cross-check against stored predictions (134 races where predictions exist): **2 position
  mismatches, 1 grid mismatch, 0 classification mismatches** across 13,767 matched rows. Outcomes are
  materially intact.

### 3.3 `entries2.parquet` — **unexplained**

- 5,504 vs 5,503 rows; after the same `date` cast, **still 272/272 groups differ**.
- A single-column probe over all 91 columns (casts to `float32/int32/int64/float64/str/object`, plus
  datetime normalisation) found **no** column that reconciles a group. So this is a **value** change in
  one or more derived columns, not an encoding change.
- `entries2` is built from the weekend sources (OpenF1 practice, Open-Meteo weather, sprint), all
  re-downloaded today. Two candidate mechanisms, neither verifiable now: upstream revision of those
  sources, or a change in recomputation. The original raw files were overwritten, so this cannot be
  settled from the repository.

### 3.4 `laps.parquet` — not reproducible

| | freeze | now (≤ 2026 R20) |
|---|---|---|
| rows | **322,579** | **100,999** |
| seasons | 2014–2026 | 2023–2026 only |
| `position` | present | **absent** |

- The frozen table included **Jolpica race laps for 2014–2022**; the rebuild contains only OpenF1 laps.
  That is where `position` lived — OpenF1 does not carry it. So `position` was **never re-ingested**, not
  dropped by a transform.
- For 2023–2026 the rebuilt values also do not match: with `position` added as null and datetimes
  normalised, **0 of 90 common groups** match. The OpenF1 re-download changed values or dedupe selection.
- Cause of the row gap is the **incomplete ingest** stopped on instruction at 63 of ~180 historical race
  files (see `PLAN4_FINAL_AUDIT.md` §3).

### 3.5 Environment is not the explanation

Tested with a purpose-built pandas **2.3.3 / numpy 2.2.6** environment (the freeze's versions): pits still
matched exactly, entries still differed in all 272 groups before the `date` cast and in 1 after it, and
`entries2` still differed in all 272. Version drift explains nothing here.

## 4. Reproduction attempt

Attempting to rebuild the frozen dataset from preserved artefacts **fails**, and for a stated reason: the
raw downloads that produced the freeze no longer exist. `data/raw` is git-ignored, every file carries a
2026-12-12 timestamp, and re-downloading is not reproduction — it is a new sampling of a moving source.

What *is* reproducible from the repository: the pits table, the four external tables, and `entries` up to a
single row. What is not: `entries2`, and `laps` in any form.

## 5. Decision

**C — differences remain unexplained**, with a B-shaped component:

- **Explained and verifiable:** pits (exact), external CSVs (exact), `entries` (dtype resolution plus one
  added entry row).
- **Unexplained:** `entries2` derived values (272/272 groups).
- **Unreproducible:** `laps` — wrong source mix, missing 2014–2022, `position` absent, values changed.

Consequences, stated plainly:

1. **The holdout remains blocked.** `holdout.assert_unchanged` will refuse to score, and it is right to.
2. **Old and new results are not comparable.** The re-ingestion changed the dataset; any dev number
   produced today is on a different dataset from the frozen dev numbers. E7's failed reproduction of
   `latent_111` (0.1379 vs 0.1397) is one instance, and the one-row explanation does **not** fully account
   for the size of that shift — recorded as an open question, not smoothed over.
3. **No freeze amendment.** Amending would need every discrepancy explained, which §3.3 and §3.4 do not
   allow.

## 6. What is needed to unblock

1. **Recover or re-establish the original raw artefacts** for `entries2`'s inputs (OpenF1 2023–26 practice,
   Open-Meteo archive) — without them §3.3 cannot be closed.
2. **Finish the 2014–2022 lap ingest** and decide the `position` question explicitly (keep the column, null
   for OpenF1, or document its removal).
3. Then, and only then, **a formally versioned freeze v2**: new tag, new row-hash spec generated from a
   settled dataset, and a written statement that freeze v1 and v2 results are not comparable.

## 7. Artefacts

- `results/plan4/freeze_discrepancy.csv` — raw comparison, 1,091 rows.
- `results/plan4/freeze_discrepancy_normalised.csv` — after the `date` dtype normalisation.
- `results/plan4/freeze_reconciliation.json`, `freeze_reconciliation_normalised.json` — file-level summaries.
- `scripts/freeze_reconcile.py` — regenerates both (`--normalise-dates`).
- `tests/test_freeze_invariants.py` — 9 tests pinning spec coverage, the 271/272 entries result, the
  272→1 dtype effect, pits exactness, external-table exactness, and the laps schema gap.
