# Plans

Three plans, run in order. Each one keeps every rule of the one before it unless it amends it
explicitly. This file is the index; the plans themselves are the specification.

**Read [`plan-1.md`](plan-1.md) first.** It defines the prediction cutoff, the temporal splits, the
metrics and the factorial, and none of that has changed since.

| Plan | File | Research question | Work packages | State | Results |
|---|---|---|---|---|---|
| 1 | [`plan-1.md`](plan-1.md) | Can explicit separation of car strength, driver strength and circuit effects improve *out-of-time* F1 race-order prediction? | WP0–WP9 (WP1–WP8 done; WP9 extensions X1–X11 not done) | Done | `results/REPORT.md`, `results/leaderboard.csv` |
| 2 | [`plan-2.md`](plan-2.md) | Which pre-race information, and which race structure, add predictive value beyond qualifying order? | P0–P8 | Done | `results/plan2/REPORT.md`, `results/plan2/leaderboard*.csv` |
| 3 | [`plan-3.md`](plan-3.md) | Does information about *race* pace, as distinct from one-lap pace, and about car development improve the predicted finishing order beyond qualifying order, on races nobody has scored? | R0–R17 | Done and frozen (tag `plan3-freeze`); holdout open | `results/plan3/REPORT.md`, `results/plan3/*.csv` |
| 4 | [`plan-4.md`](plan-4.md) | Does band-specialised selection, or a matrix calibrated on realised grid-slot mass, make the pre-race exact-position rate beat starting-grid order? | E0–E6 | E0/E1/E3 done (dev, post-hoc); E4/E5 need ingestion; E6 verified; no lever beats grid | `methodologies/E0_band_audit`, `E1_band_select`, `E3_matrix_calib` |

## What each plan concluded

- **Plan 1** — all trained models tie with qualifying order on the locked 2024–25 block
  (`latent_111` 0.703 against qualifying 0.701, Spearman ρ). Only the dynamic factor helped, and
  slightly: +0.010 ρ, p = 0.04. Frozen config hash `5980a1f6ddba`.
- **Plan 2** — no information group passed the decision rule. The simulator improved probabilities
  and not order (RPS 0.1218 → 0.1093, ρ unchanged at 0.702). Retirements are mostly unpredictable
  (DNF model AUC 0.55 on dev). Frozen config hash `0d1b7c074d80`.
- **Plan 3** — no question confirmed. The Q1 persistence gate failed (0.096 against a 0.2 threshold),
  so Q2 is a null; Q3 and Q7 are untested; M15 was cut and Q17 needs a rule change. The final model
  beats `latent_111` on dev by +0.0172 ρ [−0.0002, +0.0340] but that interval includes 0 and the
  bundle was selected on those same 66 races. Third look pooled: +0.0006 [−0.0090, +0.0099].
  No model beats starting-grid order on exact-position rate. Frozen config hash `24ef86b6…be00`.

## Where the project stands

The only clean test left is the **fresh holdout**: races after 2026 R20, i.e. 2026 R21 onward.
As of the plan-3 report it holds **n = 0** races (`results/plan3/holdout_status.json`), so nothing in
plan 3 has a verdict. Pre-registered tests T1–T3 in
[`HOLDOUT_PREREG.md`](../../methodologies/P3_final/HOLDOUT_PREREG.md) are read once at n ≥ 20 and
again at n ≥ 40, Holm-corrected over the three. Until then every plan-3 number is "dev only" or
"descriptive".

## Known drift after this reorg

The reorg moved and renamed the plan files without touching any code. Two consequences:

| Old name | New name |
|---|---|
| `PLAN.md` | `docs/plans/plan-1.md` |
| `PLAN2.md` | `docs/plans/plan-2.md` |
| `PLAN3.md` | `docs/plans/plan-3.md` |

- Comments and docstrings in `.py` files still say `PLAN.md` / `PLAN2.md` / `PLAN3.md`. They are
  comments; nothing reads them. Fixing them means editing code, which this reorg deliberately avoided.
- Generated reports (`results/plan3/REPORT.md` and anything `make_report.py` rewrites) still contain
  the old names, because the generator's text is code. Regenerating will not fix it until the code is
  edited.

Section numbers (`§4`, `§5`, …) were not changed, so every existing citation still resolves.
