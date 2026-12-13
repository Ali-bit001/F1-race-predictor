# PitLane — F1 race-order prediction

**Research question:** can explicit separation of car strength, driver strength and circuit effects
improve out-of-time F1 race-order prediction?

Three ideas are tested, alone and in combination, on races the models have never seen:

1. **Dynamic performance** — recent races count more.
2. **Driver–car separation** — driver and constructor effects are estimated separately.
3. **Structured ranking** — the model optimises the whole finishing order, not one position at a time.

Everything runs on a CPU; no deep learning. Predictions are walk-forward: to predict a race, a model
may use only what happened before that race started.

## Start here

| Read | Why |
|---|---|
| [`docs/plans/plan-1.md`](docs/plans/plan-1.md) | The specification: splits, metrics, the factorial. Read this first. |
| [`docs/plans/plan-2.md`](docs/plans/plan-2.md) | Plan 2: practice, qualifying, sprint and weather information, a DNF model, a race simulator. |
| [`docs/plans/plan-3.md`](docs/plans/plan-3.md) | Plan 3: race pace versus qualifying pace, car development, a clean holdout. |
| [`docs/plans/plan-4.md`](docs/plans/plan-4.md) | Plan 4: exact-position accuracy — band selection, matrix recalibration, dispersion, retirement. Closed; all null. |
| [`docs/plans/README.md`](docs/plans/README.md) | Index of the four plans, what each concluded, and where the project stands. |
| [`results/plan4/PLAN4_FINAL_AUDIT.md`](results/plan4/PLAN4_FINAL_AUDIT.md) | **Start here for the current state**: ledger, closure conditions, blockers. |
| [`results/plan4/FREEZE_RECONCILIATION_REPORT.md`](results/plan4/FREEZE_RECONCILIATION_REPORT.md) | Why the frozen holdout cannot be scored against a fresh data build. |
| [`results/plan4/BACKFIELD_ERROR_REPORT.md`](results/plan4/BACKFIELD_ERROR_REPORT.md) | Where the prediction error actually sits (A7). |
| [`results/plan3/REPORT.md`](results/plan3/REPORT.md) | The plan-3 report (regenerate with `python results/plan3/make_report.py`). |
| [`results/MODEL_COMPARISON.md`](results/MODEL_COMPARISON.md) | Which configuration to use at each forecast stage. |
| [`docs/architecture/overview.md`](docs/architecture/overview.md) | Directory map, data flow, and the paths the code pins. |
| [`docs/architecture/conventions.md`](docs/architecture/conventions.md) | Identifiers, run naming, append-only files, split definitions. |
| [`methodologies/README.md`](methodologies/README.md) | Every approach tried, with status and its own method card. |
| [`experiments/LOG.md`](experiments/LOG.md) | Chronological journal, failures included. |
| [`CLAUDE.md`](CLAUDE.md) | Working rules for whoever writes the code. |

## Layout

```
README.md, CLAUDE.md
docs/
  plans/            plan-1.md … plan-4.md and their index
  architecture/     overview.md (map, data flow), conventions.md (naming, append-only files)
  proposal/         the original proposal deck
src/pitlane/        the library: data, features, models, evaluation, plan2/, plan3/
methodologies/      one folder per approach: method card, config, runner, its own results
configs/            frozen hyper-parameters with content hashes, ingestion pacing
results/            cross-method outputs: leaderboards, reports, figures, plan2/, plan3/, plan4/
experiments/LOG.md  append-only journal
data/               raw / interim / processed (git-ignored, regenerable), external (committed)
scripts/            whole-plan entry points
tests/              unit tests and the mandatory leakage tests
notebooks/          exploration only; nothing in the pipeline may depend on it
best_models/        reference copies of the three chosen configs
serve/              the frozen model as an HTTP prediction provider for the F1 FanRouter + a 4.4 MB serving snapshot
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -e . && pip install -r requirements.txt
```

## Run the study

```
python scripts/run_all.py          # plan 1: ingest -> tune on dev -> freeze -> test once -> report
python scripts/run_plan2.py        # plan 2: weekend data -> A1/A2 -> M06/M07/M08 -> freeze -> test -> report
python scripts/ingest_plan3.py     # plan 3 ingestion: laps, pit stops, stints
python methodologies/P3_final/score.py   # plan 3: third look (once) and the fresh holdout
python -m pytest                   # unit + leakage tests
```

## Serve the frozen model

`serve/` answers the F1 FanRouter's prediction contract (`PredictionRequest` -> `PredictionResult`, schema v1.0) with the
frozen plan-3 pre-race model. Python standard library only, no new dependencies, and nothing in `src/pitlane/` or the
freeze files is touched: it calls `pitlane.plan3.final` and maps the simulator's output onto the contract fields.

```
python -m serve.api --port 8100                     # GET /health, POST /predict
python -m pytest tests/test_serve_contract.py -q    # parity with predict_race, contract invariants, refusals
```

Contract mapping, deploy notes (Render) and the honesty rules - no invented probabilities, `target=qualifying` refused,
the dev-accuracy caveat carried in `notes` - are in [`serve/README.md`](serve/README.md). It is a serving layer, not a
methodology: no number in `results/` depends on it.

Plan-1 outputs: `results/REPORT.md`, `results/figures/*.png`, `results/leaderboard.csv`.
Plan-2 outputs: `results/plan2/REPORT.md`, `results/plan2/figures/*.png`, `results/plan2/leaderboard*.csv`.
Plan-3 outputs: `results/plan3/REPORT.md`, `results/plan3/*.csv`, `results/plan3/figures/*.png`.
Every run also writes one folder under `methodologies/<ID>/results/<run_id>/`.

## Status

Plans 1–4 are closed. Plan 3's model is frozen in tag `plan3-freeze`; plan 4 added no improvement and is
**closed with conditions** (`results/plan4/PLAN4_FINAL_AUDIT.md`).

**No hypothesis is confirmed, and the clean test is currently blocked.** Six mechanisms were tested on
plan 4 and all are null against the champion or against starting-grid order: band-specialised selection
(E1), matrix recalibration (E3), dispersion calibration (E4b), retirement-aware ordering (E4), the
constructor-strength prior (E7), and the earlier decoding family. No model beats grid order on
exact-position rate on dev (15.1% vs 16.3%) or on the 2024–26 third look (14.1% vs 16.2%).

**The fresh holdout cannot be scored yet.** `results/plan3/holdout_status.json` still says n = 0, and the
freeze check now refuses a fresh data build: the re-ingested dataset no longer reproduces the frozen row
hashes. `results/plan4/FREEZE_RECONCILIATION_REPORT.md` records why (decision **C**):

| File | State |
|---|---|
| `pits.parquet`, all four `data/external/*.csv` | reproduce exactly |
| `entries.parquet` | one `date` dtype difference (`us` vs `ns`) plus one added row (race 200) — 271/272 groups match after normalising |
| `entries2.parquet` | 272/272 groups differ; a value change in derived weekend features, raw inputs overwritten |
| `laps.parquet` | not reproducible: 322,579 → 100,999 rows, 2014–2022 never re-downloaded, `position` absent |

Until that is resolved, **dev results produced today are not comparable to the stored frozen results**,
and no holdout claim is possible. T4 (exact rate vs grid, read at n ≥ 40) is pre-registered in
`methodologies/P3_final/T4_PREREG.md` but not yet wired into `score.py`.

Read next: `results/plan4/PLAN4_FINAL_AUDIT.md` (closure status, ledger, outstanding blockers),
`results/plan4/FREEZE_RECONCILIATION_REPORT.md` (data integrity), and
`results/plan4/BACKFIELD_ERROR_REPORT.md` (where the error actually sits).
