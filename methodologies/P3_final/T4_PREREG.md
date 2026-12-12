# T4 — pre-registration: exact-position rate against grid order

**Written before the first fresh-holdout race is scored. Holdout n = 0 at the time of writing.** No holdout
performance has been inspected; nothing here may change after the first fresh race is scored.

Status: **amendment to the frozen pre-registration**, filed separately because
`methodologies/P3_final/HOLDOUT_PREREG.md` is SHA-256-verified against `FREEZE.md` and
`results/plan3/holdout_status.json`; editing it would break `score.py`'s freeze check. The frozen
pre-registration itself anticipates this: *"A later change is a new pre-registration, and races run
before that change cannot count for it."* No fresh race has been scored, so this amendment can cover all
of them.

## 1. Why an amendment is needed — a recorded conflict

The two existing statements disagree:

| Source | What it says | Consequence |
|---|---|---|
| Frozen `HOLDOUT_PREREG.md` §5 | exact rate against grid is **secondary**, "counts as met only if the interval excludes 0 at n ≥ 20", no verdict weight | n = 20, secondary |
| `docs/plans/plan-4.md` §2 | `T4` (exact rate vs grid) is a **primary** test, read at **n ≥ 40**, Holm with T1–T3 | n = 40, primary |

This file resolves the conflict in favour of plan-4, as a new pre-registration, and states the cost: the
frozen §5 wording is superseded **for the confirmatory claim only**. §5's descriptive reporting of exact
rates continues unchanged.

## 2. Hypothesis

> **H-T4:** on fresh-holdout races, the frozen champion `final` achieves a higher mean per-race
> exact-position rate than starting-grid order.

Stated in the direction the project has been failing: no model has beaten grid on this metric on dev
(15.1% vs 16.3%) or on the 2024–26 third look (14.1% vs 16.2%), so the prior is that this is false.

## 3. Population and boundaries

- **Races:** every race with `race_id > 271` that has a classified result, in date order — the same
  definition as `HOLDOUT_PREREG.md` §1. No race is added or removed after its outcome is seen.
- **Entries:** every scored entry of those races, exactly as the harness emits them.
- **Timestamp:** pre-race, post-qualifying (H2). Grid, qualifying and practice are known; nothing from the
  race itself enters a feature.
- **Prediction source:** the walk-forward score order from `src/pitlane/plan3/final.py` as run by
  `methodologies/P3_final/score.py`, which is the path that produced the dev headline numbers. The grid
  baseline is the stored grid order with outcome-free `driverId` ties.

## 4. Test

- **Contrast:** per race, `exact_rate(final) − exact_rate(grid)`. Positive = the champion is better.
- **Metric:** exact-position rate = share of entries whose predicted place equals the actual place.
- **Inference:** paired per-race bootstrap, 10,000 resamples, seed 0, 95% percentile interval — the same
  code path as `attribution.paired_gain`.
- **Read schedule:** **once, at the first point where n ≥ 40.** No reading at n = 20, and no stopping
  earlier because a result looks good. A single read, written once.
- **Multiplicity:** Holm across **T1–T4** (four tests, familywise 0.05). Adding T4 changes the frozen
  family from three to four; that is stated here as the cost of promoting the test.

## 5. Acceptance and rejection

- **Confirmed:** the bootstrap interval lies strictly above 0 **after** Holm over T1–T4.
- **Rejected:** the interval includes 0, or lies below 0. Reported as "grid order remains the best
  pre-race exact-hit predictor" — the prior of plan-4 §6.
- **Not reportable:** any read before n ≥ 40, any uncorrected interval, any reading taken twice.
- No "promising", no "trend towards".

## 6. Leakage prevention

- No hyper-parameter, threshold or model variant is chosen on any race with `race_id > 271`.
- Ties in both orders are broken by `driverId`, never by row order (row order is finishing order).
- The frozen config hash (`24ef86b6…be00`) and row hashes for `race_id ≤ 271` are verified by
  `score.py` before any scoring; a mismatch stops the run.
- This file's SHA-256 is recorded in `T4_PREREG.sha256` and is reported alongside any T4 reading.

## 7. Known gap — wiring (blocking)

`score.py` currently computes and writes T1–T3 only (`TESTS` in that file lists three). T4 cannot be read
by the existing code without a change to `methodologies/P3_final/score.py` and `src/pitlane/plan3/holdout.py`
(the test list and the verdict payload). **That change has not been made**, because this task may not
modify scoring code. Until it lands — and before the first fresh race — T4 is pre-registered but not
executable. Recording that is the point: the protocol exists; the plumbing is owed.
