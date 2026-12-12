# A7 — back-field error decomposition (diagnostic)

**Status:** done (dev, diagnostic; no model change)
**Plan reference:** `docs/plans/plan-4.md` §7 (D0) and the mission's back-field decomposition task
**Factors:** none — the champion is read, never modified

## Purpose

D0 found that back-field finishers carry most of the absolute error and that front constructors are
overrated / back constructors underrated. This audit answers *where* that error sits, whether it is
persistent, and whether any of it is recoverable — without fitting anything.

## Method

- Champion `final` dev predictions (66 races, 1,311 entries, `race_id ≤ 203`), ranked outcome-free.
- Finishers and retirements analysed **separately**; retirement error never enters pace analysis.
- `SSE = Σ n_g·bias_g² + Σ n_g·var_g` per group (lineage, driver, band, season) — descriptive.
- Cluster bootstrap over races (2,000, seed 0) for group CIs; Holm across the 10 lineages.
- Controls: finishers-only, teammate-relative, season split, qualifying/grid re-ordering within bands.
- Leave-one-race-out on every headline number.

## Results

| Question | Answer | Tag |
|---|---|---|
| Front/back constructor bias? | yes, 7 of 10 lineages survive Holm; mercedes −1.26, williams +3.18 | supported |
| Is the front bias real? | mostly **retirements**: red_bull −1.71 all rows → −0.57 finishers | supported |
| Persistent across seasons? | yes, Spearman 0.69–0.89 | supported |
| Driver effects beyond the car? | little: driver bias vs car bias ρ = 0.83 | supported |
| Does the model compress more than grid? | **no**: slope 0.710 vs grid 0.636 | refuted |
| Does qualifying explain the error? | **no**: within-band re-ordering is worse (3.399/3.425 vs 3.236) | refuted |
| Error at band boundaries? | no: 2.72 vs 2.67 | refuted |
| One race dominating? | no: LOO max shift 0.066 MAE, 0.003 exact | confirmed |
| Structural vs noise | ≥96.3% of squared error unexplained by persistent means | descriptive |

Full report: `results/plan4/BACKFIELD_ERROR_REPORT.md`.

## Leakage / scope notes

Read-only against the champion and `entries`; no fitting, no decoder change, no holdout, no ingestion.
The one derivation that touches group means (variance accounting) is in-sample, so the residual share is
a lower bound on noise — stated as such in the report.

## Open questions

Recommended next hypothesis (report §10): a car-strength **level** correction fitted inside the
likelihood on finishers only — deliberately not the post-hoc rank offset that failed in E4b.
