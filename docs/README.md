# Docs

Everything that explains the project, as opposed to producing its numbers.

| Path | What it is |
|---|---|
| [`plans/`](plans/README.md) | The three research plans, in order. Start at `plans/plan-1.md`. |
| [`architecture/overview.md`](architecture/overview.md) | What each directory is for, how data flows through the code, which paths the code pins. |
| [`architecture/conventions.md`](architecture/conventions.md) | Identifiers, run naming, append-only files, split definitions. |
| [`proposal/`](proposal/) | The original proposal deck the plans came from. |

## Not in here

These are outputs, not docs, and they stay where the code writes them:

| Path | What it is |
|---|---|
| `results/REPORT.md` | Plan-1 report |
| `results/plan2/REPORT.md` | Plan-2 report |
| `results/plan3/REPORT.md` | Plan-3 report (regenerate with `python results/plan3/make_report.py`) |
| `results/MODEL_COMPARISON.md` | Hand-written cross-stage summary of what to use at each forecast stage |
| `methodologies/` | One folder per approach: method card, config, runner, its own results |
| `experiments/LOG.md` | Append-only chronological journal, failures included |
| `CLAUDE.md` | Working rules for whoever (or whatever) writes the code |

## Reading order

1. `README.md` at the root — what the project asks and where it stands.
2. `plans/README.md` — which plan is which, and what each one concluded.
3. `architecture/overview.md` — where the code for each plan lives.
4. For a specific method, its card under `methodologies/<ID>/README.md`.
