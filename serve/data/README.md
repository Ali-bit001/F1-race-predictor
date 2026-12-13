# serve/data — the snapshot the prediction service runs on

These files are **not research inputs**. The research pipeline keeps reading `data/`, which is git-ignored and
regenerable. This directory exists for one reason:

> A cloud builder (Render, or any Docker host) only sees the git repository, and the frozen model cannot run without
> `entries2.parquet`, `latent_strengths.parquet`, `laps.parquet` and `pits.parquet`. `results/plan4/FREEZE_RECONCILIATION_REPORT.md`
> records that `laps.parquet` is **not reproducible** from a fresh ingest (322,579 → 100,999 rows, 2014–2022 never
> re-downloaded), so the bytes have to travel with the code that serves them.

They are byte-identical copies of the working tree at snapshot time. `MANIFEST.sha256` holds the raw SHA-256 of every
file and verifies with `sha256sum -c MANIFEST.sha256`; `tests/test_serve_contract.py` also checks that the copies still
equal `data/` when that directory is present.

| File | Size | Read by |
|---|---|---|
| `processed/entries2.parquet` | 1.2 MB | plan-2 entries, one row per driver × race, through 2026 R23 |
| `processed/latent_strengths.parquet` | 212 KB | `pitlane.pipeline.add_latent_strengths` (row-aligned cache; concatenated positionally, so the row count must match `entries2`) |
| `interim/plan3/laps.parquet` | 2.7 MB | the M09 car race-pace history (`pace_hist_x`) |
| `interim/plan3/pits.parquet` | 194 KB | the same pace table (pit stops exclude laps) |
| `external/*.csv` | 44 KB | hand-made tables; not read on the H2 path, included so a rebuild cannot miss them |

## Relation to `methodologies/P3_final/FREEZE.md`

`FREEZE.md` records hashes **as the files stood with data through 2026 R20**. This snapshot is the data through
**2026 R23**, so a mismatch is expected and is not an integrity failure:

| File | Freeze record | This snapshot | Why |
|---|---|---|---|
| `entries2.parquet` | `310293a7…` | `e14515e8…` | rows for 2026 R21–R23 appended after the freeze |
| `laps.parquet` | `7b61cc4f…` | `22b71f45…` | laps of the post-freeze races appended; the file is not reproducible by a fresh ingest |
| `pits.parquet` | `e8792396…` | `994a6938…` | same |
| `external/circuits.csv`, `lineage.csv`, `power_units.csv` | `7ea7e667…`, `857f2282…`, `fd3701b9…` | match after the freeze's CRLF→LF normalisation | content unchanged |
| `external/scheduled_laps.csv` | `1b0e3b72…` | `1b0e3b72…` raw | the freeze's recorded value reproduces against the raw bytes, not the normalised ones — an observation, recorded rather than explained; the file is not read at prediction time |

The frozen **config** hash is the one that must hold, and the service refuses to start if it does not:
`24ef86b6271b9df4d12a4d08e5fff587d2f2d5bb877e79213c82dad1e19abe00`.

## Refreshing the snapshot

`/health` reports the data cutoff, so a stale deployment is visible without reading logs.

```
# from the repo root, after an ingest has added new races to data/
python scripts/ingest_plan3.py
cp data/processed/entries2.parquet data/processed/latent_strengths.parquet serve/data/processed/
cp data/interim/plan3/laps.parquet data/interim/plan3/pits.parquet serve/data/interim/plan3/
cp data/external/*.csv serve/data/external/
python serve/rehash_data.py          # rewrites MANIFEST.sha256 from the copied bytes
```

Then commit, and rebuild/redeploy the image. Predictions are deterministic given a snapshot, so the service memoises
per round for the process lifetime and `/health` tells the UI which cutoff answered.

## What this directory is not

- Not a substitute for the research data: `predict.py`, the tests and every run script still read `data/`.
- Not a place to "fix" numbers. If a served prediction looks wrong, the fix belongs in the model or the ingest, not in
  a parquet file copied here.
