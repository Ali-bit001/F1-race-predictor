# Architecture overview

PitLane predicts the finishing order of a Formula 1 race before it starts, and asks one research
question at a time whether a modelling idea beats the obvious baseline (qualifying order, or
starting-grid order on exact-position rate). CPU only, no neural networks, everything reproducible
from config plus a git commit. See [`../plans/README.md`](../plans/README.md) for what each plan asked.

## Directory map

| Path | Purpose | Written by code? |
|---|---|---|
| `src/pitlane/` | The reusable library. Plan-1 stack at the top level, plan 2 under `plan2/`, plan 3 under `plan3/`. | no (source) |
| `methodologies/<ID>_<name>/` | One folder per approach: method card, `config.yaml`, `run.py`, and its own `results/<run_id>/`. | partly (results only) |
| `configs/` | Frozen hyper-parameters with content hashes: `frozen.yaml` (plan 1), `frozen_plan2.yaml`, `ingest3.yaml` (ingestion pacing). | yes |
| `data/raw/` | Downloaded JSON/PDF cache, resumable. **git-ignored.** | yes |
| `data/interim/` | Derived parquet: laps, pits, stints, parsed FIA tables. **git-ignored.** | yes |
| `data/processed/` | The main tables, one row per driver × race. **git-ignored, regenerable.** | yes |
| `data/external/` | Small hand-made committed tables: `circuits.csv`, `lineage.csv`, `power_units.csv`, `scheduled_laps.csv`. | no (hand) |
| `results/` | Cross-method outputs only: leaderboards, reports, figures. | yes |
| `results/plan2/`, `results/plan3/` | Per-plan cross-method outputs and reports. | yes |
| `experiments/LOG.md` | Append-only chronological journal; failures and dead ends stay. | yes (appends) |
| `best_models/` | Byte-identical copies of the three chosen configs, for reference. Not read by code. | no |
| `scripts/` | Whole-plan entry points: `run_all.py`, `run_plan2.py`, `ingest_plan3.py`, `finalize*.py`. | no |
| `serve/` | The frozen model behind the F1 FanRouter's prediction contract (`GET /health`, `POST /predict`), plus `serve/data/` — a committed 4.4 MB serving snapshot (the one place data is committed, because a cloud builder cannot see git-ignored files and `laps.parquet` is not reproducible). Changes no number; read by nothing in the pipeline. | no |
| `tests/` | `pytest`, including the mandatory temporal-leakage tests. | no |
| `notebooks/` | Exploration only. Nothing in the pipeline may depend on it. Currently empty. | no |
| `docs/` | Plans, architecture, proposal deck. Nothing here affects a number. | no |

## Data flow

```
Jolpica / OpenF1 / Open-Meteo / FIA PDFs
        │  src/pitlane/data/{ingest,ingest2,ingest3,fia_crawl,fia_docs}.py
        ▼
data/raw/  →  data/interim/  →  data/processed/{entries,entries2,entries_feat}.parquet
        │                          (one row per driver × race, sorted by race_id, pos)
        │  src/pitlane/features/{build,weekend,pace,inrace,racecraft}.py, plan3/m10_feature.py
        ▼
features  →  src/pitlane/models/registry.build_model(cfg, entries)
        │        latent.py · latent_supplier.py · gbm.py · baselines.py · ensemble.py
        │        stage2.py · two_stage.py · plan2/dnf.py · plan2/simulate.py · plan3/ar_latent.py
        ▼
src/pitlane/evaluation/harness.walk_forward  ──►  save_run
        │                                          methodologies/<ID>/results/<run_id>/
        │                                          results/*/leaderboard.csv
        ▼
report.py · plan2/report2.py · results/plan3/make_report.py
        ▼
results/REPORT.md · results/plan2/REPORT.md · results/plan3/REPORT.md
```

The harness is the only place that decides what a model may see: to predict race *r* it fits on
`entries.iloc[:first_row]`, i.e. strictly earlier rows, refitting before every race in final runs
(`refit_every=1`). Splits, warm-up races and the fresh-holdout boundary are constants in the next
section, not per-run settings.

## Source of truth for paths

`src/pitlane/config.py` defines `ROOT`, `DATA`, `RAW`, `PROCESSED`, `EXTERNAL`, `RESULTS`, `METHODS`,
`CONFIGS`, `PLAN2`, plus `SPLITS`, `FRESH_AFTER` and `WARMUP_RACES`. Everything else derives from it.
If a directory is going to move, it moves here first.

## Which plan owns which code

| Plan | Code | Results |
|---|---|---|
| 1 | `src/pitlane/{data,features,models,evaluation,pipeline,report}.py` | `results/REPORT.md`, `results/leaderboard.csv` |
| 2 | `src/pitlane/plan2/` (`pipeline2`, `dnf`, `simulate`, `ceiling`, `report2`) | `results/plan2/` |
| 3 | `src/pitlane/plan3/` (`final`, `rolling`, `holdout`, `attribution`, `audit`, `decode`, `simext`, `ar_latent`, `m10_feature`, `pace_gate`, `overtake`, `calibration`, `runutil`) | `results/plan3/` |

Plan 1's three factors are still the base of every later model: cell `111` (dynamic, decomposition,
ranking all on) is the reference the plan-2 and plan-3 variants are measured against.

## Paths that look misplaced but are pinned

Renaming any of these is a code change, not a tidy-up. Counted in the working tree: **109 path
literals across 26 files**, 73 of them in `tests/`.

| Path | Pinned by |
|---|---|
| `results/plan2/` | `config.py` (`PLAN2`), `plan2/pipeline2.py`, `plan2/report2.py`, tests |
| `results/plan3/` | `plan3/attribution.py`, `plan3/final.py`, `methodologies/P3_final/score.py`, 17 test files |
| `experiments/LOG.md` | `scripts/finalize.py`, `scripts/finalize2.py` (append) |
| `results/REPORT.md`, `results/plan2/REPORT.md`, `results/plan3/REPORT.md` | the three report generators |
| `methodologies/`, `configs/`, `best_models/` | `config.py` (`METHODS`, `CONFIGS`), every runner and test |

Two genuine oddities, left alone deliberately:

- `results/plan3/make_report.py` — a generator living inside an output directory. It regenerates
  `results/plan3/REPORT.md` and `results/plan3/figures/r16_*.png` from files already on disk.
- `src/pitlane/explain/` — an empty package. Real explainability is `report.explain_section()` plus
  `LatentModel.components()`. `CLAUDE.md` and the README still advertise an `explain` package.

## Adding work

New approach: create `methodologies/<ID>_<name>/` from `methodologies/_TEMPLATE/`, put reusable code
in `src/pitlane/`, write results through `harness.save_run` so the folder and the leaderboard row are
produced together. Naming and run conventions are in
[`conventions.md`](conventions.md); the full run protocol is in
`.claude/skills/pitlane-run/SKILL.md`.
