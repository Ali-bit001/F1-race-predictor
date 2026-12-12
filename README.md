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
| [`docs/plans/README.md`](docs/plans/README.md) | Index of the three plans, what each concluded, and where the project stands. |
| [`results/plan3/REPORT.md`](results/plan3/REPORT.md) | The current report (regenerate with `python results/plan3/make_report.py`). |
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
  plans/            plan-1.md, plan-2.md, plan-3.md and their index
  architecture/     overview.md (map, data flow), conventions.md (naming, append-only files)
  proposal/         the original proposal deck
src/pitlane/        the library: data, features, models, evaluation, plan2/, plan3/
methodologies/      one folder per approach: method card, config, runner, its own results
configs/            frozen hyper-parameters with content hashes, ingestion pacing
results/            cross-method outputs: leaderboards, reports, figures, plan2/, plan3/
experiments/LOG.md  append-only journal
data/               raw / interim / processed (git-ignored, regenerable), external (committed)
scripts/            whole-plan entry points
tests/              unit tests and the mandatory leakage tests
notebooks/          exploration only; nothing in the pipeline may depend on it
best_models/        reference copies of the three chosen configs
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

Plan-1 outputs: `results/REPORT.md`, `results/figures/*.png`, `results/leaderboard.csv`.
Plan-2 outputs: `results/plan2/REPORT.md`, `results/plan2/figures/*.png`, `results/plan2/leaderboard*.csv`.
Plan-3 outputs: `results/plan3/REPORT.md`, `results/plan3/*.csv`, `results/plan3/figures/*.png`.
Every run also writes one folder under `methodologies/<ID>/results/<run_id>/`.

## Status

Plan 1 (WP1–WP8) and plan 2 (P0–P8) are done. Plan 3 (R0–R17) is done and frozen in tag
`plan3-freeze`; its report is `results/plan3/REPORT.md`.

**No plan-3 hypothesis is confirmed.** The gate for the primary hypothesis failed (car race-pace
persistence 0.096 against a 0.2 threshold), the dev gain of the final model over `latent_111` is
+0.0172 ρ [−0.0002, +0.0340] on the same 66 races it was selected on, and on the pooled third look
(2024–26 R20, no decision weight) the gain is +0.0006 [−0.0090, +0.0099]. No model beats starting-grid
order on exact-position rate.

The only clean test left is the fresh holdout: races after 2026 R20. It currently holds **n = 0**
races (`results/plan3/holdout_status.json`); the first eligible races are 2026 R21 onward, with
pre-registered readings at n ≥ 20 and n ≥ 40. Until then, plan-3 numbers are dev-only or descriptive.
