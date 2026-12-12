# Conventions

Mechanical rules that keep the record readable and auditable. The mandatory run protocol — what must
pass before a run, and the order in which results, log and commit are written — lives in
`.claude/skills/pitlane-run/SKILL.md` and is not duplicated here.

## Identifiers

| Prefix | Meaning | Examples |
|---|---|---|
| `M` | A model or a modelling change | `M03` latent strength, `M09` race pace, `M17` decoding |
| `A` | An analysis, not a model | `A1` ceiling, `A3` pace persistence, `A5` strength audit |
| `P3` | The final plan-3 pre-race model and its freeze | `P3_final` |
| `X` | Plan-1 extension, named when started | `X<n>_<name>` (none started) |
| `WP` | Plan-1 work package | `WP0`–`WP9` |
| `P` | Plan-2 work package | `P0`–`P8` |
| `R` | Plan-3 work package | `R0`–`R17` |

A method folder is `<ID>_<name>/`, and the index in `methodologies/README.md` says for each one what
role it plays, its status, and its best dev numbers.

### Cell notation

The plan-1 factorial is written as a 3-bit cell `[dynamic][decomposition][ranking]`, so `000` is plain
pointwise regression on one entangled strength and `111` is the proposed model. Cells are stable
identifiers; `latent_111` appears in every later plan as the reference.

## Run naming

```
run_id = YYYYMMDD-HHMM_<label>_<split>
```

- `<label>` follows the method: `latent_111`, `gbm_100`, `m09_hist_latent_111`, `m19v2b_gbm_s2_h4`,
  `p3_R15_final`.
- `<split>` is one of `dev`, `test_stable`, `test_shift`, `fresh`, `all2015_2026`, `seasons:2018-2020`.
- Known quirk: `save_run` appends the split to a label that may already carry it, which is where
  `..._p3_R15_final_test_stable_test_stable` comes from. Left as is; the files are append-only.

### Every run folder contains

`config.yaml` (a snapshot, including the git hash), `metrics.json`, `per_race_metrics.csv`,
`predictions.parquet` — plus one row appended to that plan's leaderboard. Some methods add extras
(`outcome_free_table.csv`, `position_matrices.npz`, `coefficients.json`).

## Append-only files

Never rewrite, never delete, never reorder. Corrections are new rows or new entries; superseded runs
stay visible:

| File | Notes |
|---|---|
| `results/leaderboard.csv` | Plan-1 leaderboard |
| `results/plan2/leaderboard.csv`, `results/plan2/leaderboard_dnf.csv` | Plan-2 |
| `results/plan3/leaderboard.csv` | Plan-3, includes superseded rows |
| `results/plan3/attribution.csv` | One row per tested component |
| `results/plan3/third_look.csv` | Contrast table on the already-seen blocks |
| `experiments/LOG.md` | Journal; failures and dead ends included |
| `results/plan3/holdout_verdict_n*.json` | Write-once holdout readings |

Leaderboard headers are also effectively frozen: `save_run` keeps the first header it finds, so a
metric added later exists in `metrics.json` but not as a new column. Do not read a missing column as
"not computed".

## Status values

Method cards use exactly: `planned` · `in progress` · `done` · `abandoned`.
Abandoned approaches keep their folder and say why.

## Splits and horizons

Defined in `src/pitlane/config.py`; changing them is a research-design change and goes into the plan
first, never into code silently.

| Block | Seasons / races | Role |
|---|---|---|
| `burn_in` | 2014–2020 | Fit only, never scored |
| `dev` | 2021–2023 (66 races) | Every tuning and selection decision |
| `test_stable` | 2024–2025 | Scored after the freeze |
| `test_shift` | 2026 R1–20 | Scored separately (regulation change) |
| `fresh` | after 2026 R20 | The only clean test; n = 0 as of the plan-3 report |
| warm-up | 15 races before a split | Online calibration only, never counted |

Forecast horizons are `H0` (pre-weekend) through `H3` (post-qualifying) for plan 2, and `H2`
(post-qualifying) for the plan-3 final model; the in-race horizons of M19 are `H4` (after lap 1),
`H5` (25% distance) and `H6` (50%).

## Numbers in prose

A dev number is tuning-set performance, not evidence: components are selected and reported on the same
66 races. State it as such. A claim needs either the fresh holdout or an interval from a pre-registered
test. Intervals that are reported but were found after seeing the data are labelled post hoc and carry
no decision weight.

## Data freezes

A freeze is a **row-hash spec**, not a copy of the data: `methodologies/P3_final/freeze_rowhash.json`
stores, per file, the sorted columns, the group column, a hash per group, the row count and a file digest.
`holdout.assert_unchanged` refuses to score if any of those move, which is why the holdout cannot be
scored against a dataset rebuilt after the freeze.

Two traps, both hit in practice:

- **`pd.util.hash_pandas_object` includes dtype resolution.** A rebuild under pandas 3 writes
  `datetime64[us]` where the freeze build wrote `[ns]`, and every row hash changes without a single value
  changing. The digest itself is otherwise stable across pandas 2.3.3 and 3.1.2 (verified against
  `pits.parquet`, which matches exactly).
- **Group hashes are order-sensitive within a group** by construction, so a re-sort is indistinguishable
  from a value change at hash level. Compare counts and, where possible, a derived artefact that embeds
  the values (predictions, method-card tables).

When a build genuinely diverges, the outcome is a **new, versioned freeze** — never an in-place edit of
the existing one. The audit trail is `results/plan4/FREEZE_RECONCILIATION_REPORT.md`; the tooling is
`scripts/freeze_reconcile.py`, with invariants pinned by `tests/test_freeze_invariants.py`.
