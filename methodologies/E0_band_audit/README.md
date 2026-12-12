# E0 — Five-band exact-position audit

**Status:** done
**Plan reference:** docs/plans/plan-4.md §3 (E0)
**Factors:** n/a — measurement/audit of stored predictions; no model is fitted.

## Hypothesis

Plan 4 §1 reports that the pre-race exact-position rate is the one headline metric no stored model beats
grid order on, and that the losses are band-specific (front-band loss in `latent_111`, front-band repair
in `reverse_only` given back at 4–10 and 11+, front-band loss reintroduced in `final`). E0 has no
hypothesis to confirm or refute — it is the measurement E1/E3 will be read against: the five-band
exact-position table (places 1–3, 4–6, 7–10, 11–15, 16+) for grid order, `latent_111`, `reverse_only`
and `final`, on dev 2021–23 and on the 2024–26 third look, from stored predictions only. Acceptance
(plan-4 §3): table stored, no model fitted.

## Method

Sources (stored files only; no fitting, no network, no ingestion):

- **Dev 2021–23 (66 races).** `run_dir` resolved from the leaderboards, last row per (label, split):
  - grid: `results/plan3/leaderboard.csv`, label `m17_grid_free` → `methodologies/M17_decoding/results/20261116-2028_m17_grid_free_dev` (the stored outcome-free grid run; its score equals `grid_utility(grid, driverId)`, checked max diff 0.0).
  - `latent_111`: `results/leaderboard.csv`, label `latent_111`, split `dev` → `methodologies/M03_latent_strength/results/20261115-1847_latent_111_dev`. Its scores are identical to the plan-3 reference `p3_ref_latent_111` (verified max diff 0.0 on the merge), so either source gives the same table; the plan-1 file is used because plan-4 names the model `latent_111`.
  - `reverse_only`: `results/plan3/leaderboard.csv`, label `m11_latent_111_reverse` → `methodologies/M11_likelihood_variants/results/20261116-2036_m11_latent_111_reverse_dev`.
  - `final`: `results/plan3/leaderboard.csv`, label `p3_final_model` → `methodologies/P3_final/results/20261118-0705_p3_final_model_dev`.
- **Third look 2024–26 (68 races).** `methodologies/P3_final/results/20261118-1407_p3_R15_score/predictions.parquet` (rows with `model` ∈ {grid, latent_111, reverse_only, final}) and its `per_race_metrics.csv`. This pools test_stable (2024–25) and test_shift (2026 R1–20); descriptive only, no decision weight (plan-4 §2).

Ranking is **outcome-free**: every model's stored score is passed through `pitlane.plan3.runutil.outcome_free`
(ties broken by `driverId`, never by row order, which is finishing order), then `pred_rank`. Grid order's
score is `pitlane.plan3.decode.grid_utility(grid, driverId)` (pit-lane `grid = 0` goes to the back; no
zero-grid rows occur in these blocks). The stored grid scores were checked against `grid_utility` per race
(max diff 0.0 in both blocks before any re-ranking).

Bands reuse the repo's definition — `pitlane.plan3.attribution.exact_by_band`: per race, the share of
entries whose **actual** place lies in the band that were predicted at exactly that place. That helper
ships three bands (1–3, 4–10, 11+); E0 takes 1–3 directly from it and subdivides 4–10 into 4–6 / 7–10 and
11+ into 11–15 / 16+ with the identical rule, asserting at every race that the subdivisions recompose the
helper's 4–10 and 11+ values (weighted by band entry counts). The headline aggregation is the **mean of
per-race rates** (unit of analysis = race, as in plan 3); pooled entry-level rates are also written to
`band_table.csv`. All entries are scored (classified finishers and retirees alike, `pos` = derived finishing
order of all entries), matching plan 3's "overall" rows. No intervals are computed in E0 and nothing is
called an improvement.

## Leakage notes

E0 fits nothing and reads only stored predictions written before their races were scored. The one
outcome-adjacent risk in re-scoring stored runs is tie-breaking by input row order, because stored
prediction rows are in finishing order — a tie broken by row order would peek at the outcome. All ranking
here is therefore forced outcome-free (`outcome_free`, key = `driverId`; grid via `grid_utility(grid, driverId)`).
The third-look block has already been seen (plan-2/plan-3 third look); it is reported descriptively and
carries no decision weight, and no tuning of any kind was done on it. Dev numbers are tuning-set
performance by the repo's convention (components were selected on the same 66 races) and are stated as
measurements, not evidence.

## How to run

```
$env:PYTHONPATH = "$PWD\src"
.venv\Scripts\python methodologies\E0_band_audit\run.py --config methodologies\E0_band_audit\config.yaml
```

Writes `methodologies/E0_band_audit/results/<run_id>/` (`config.yaml` with rule + git hash, `metrics.json`,
`band_table.csv`, `per_race_metrics.csv`, `git_commit.txt`) and prints the table as markdown to stdout.
A missing stored file stops the run with `FileNotFoundError` rather than substituting anything. Uses
`.venv\Scripts\python` (pandas 3.1.2, scipy 1.18.1; `py` lacks scipy/pyarrow here). No leaderboard row is
appended: E0 is a measurement, not a scored model run, and the task forbids editing `results/*.csv`.

## Results

Run `20261212-0328_e0_band_audit` (git `4f2faa2+dirty`). Mean of per-race exact rates by actual-place band;
`overall` is the plan-4 §1 headline exact rate.

| Block | Model | n races | 1–3 | 4–6 | 7–10 | 11–15 | 16+ | Overall |
|---|---|---|---|---|---|---|---|---|
| dev 2021–23 | grid | 66 | 0.3586 | 0.1919 | 0.1212 | 0.1212 | 0.1068 | 0.1638 |
| dev 2021–23 | latent_111 | 66 | 0.2576 | 0.1364 | 0.1439 | 0.1091 | 0.0947 | 0.1397 |
| dev 2021–23 | reverse_only | 66 | 0.4394 | 0.1768 | 0.1250 | 0.1091 | 0.0970 | 0.1697 |
| dev 2021–23 | final | 66 | 0.3636 | 0.1869 | 0.0833 | 0.1152 | 0.0894 | 0.1512 |
| third look 2024–26 R20 | grid | 68 | 0.3676 | 0.2157 | 0.1360 | 0.0824 | 0.1091 | 0.1624 |
| third look 2024–26 R20 | latent_111 | 68 | 0.3382 | 0.1814 | 0.1287 | 0.0794 | 0.0914 | 0.1458 |
| third look 2024–26 R20 | reverse_only | 68 | 0.3333 | 0.1814 | 0.1434 | 0.0794 | 0.1026 | 0.1504 |
| third look 2024–26 R20 | final | 68 | 0.2990 | 0.1569 | 0.1213 | 0.0735 | 0.1199 | 0.1414 |

Checks: the recomputed overall exact matches the stored per-race mean for all eight (block, model) cells
at 0.0 (dev grid/latent/reverse/final = 0.1638/0.1397/0.1697/0.1512 and third-look
0.1624/0.1458/0.1504/0.1414, i.e. plan-4 §1), and each race's five bands recompose the helper's 1–3, 4–10
and 11+ values. One stored-reference caveat: the plan-1 `latent_111` dev per-race file (and its leaderboard)
has no `exact` column, so its stored reference is recomputed from its stored predictions as stored; the
outcome-free re-ranking leaves it unchanged (0.139673 in both). Pooled entry-level rates are in
`band_table.csv` and differ from the per-race means only in the 16+ band (dev grid 0.1059 pooled vs 0.1068
per-race mean), an artifact of unequal race sizes at the tail.

## What we learned

- The five-band split sharpens plan-4 §1's three-band story without changing any headline number. On dev,
  `reverse_only`'s overall edge over grid is entirely a 1–3 effect (0.4394 vs 0.3586) bought at 4–6
  (0.1768 vs 0.1919), 11–15 (0.1091 vs 0.1212) and 16+ (0.0970 vs 0.1068), with 7–10 a wash (0.1250 vs
  0.1212). No interval is computed here, so none of these differences is claimed as an improvement.
- `final` on dev matches grid at 1–3 (0.3636 vs 0.3586) but loses the overall rate (0.1512 vs 0.1638)
  mainly at 7–10 (0.0833 vs 0.1212) and 16+ (0.0894 vs 0.1068) — consistent with plan-4 §1's note that the
  M09 pace column reintroduces the front-band loss via leave-one-out, here visible instead as a midfield/tail loss.
- The third look does not repeat the dev pattern: `reverse_only` scores *below* grid at 1–3 there
  (0.3333 vs 0.3676) while staying level at 4–6, and `final` is below grid in every band except 16+
  (0.1199 vs 0.1091). E0 takes no decision from this (third look is descriptive), but it is the sign-flip
  risk plan-4 §5 names for E1's band-specialised rule: a rule fixed on dev's 1–3 pattern would not have
  helped on the already-seen block.
- Band sizes are uneven by construction (3 / 3 / 4 / 5 / ~5 entries per race), so 1–3 and 4–6 rates rest on
  three entries per race; per-race means there are coarse (multiples of 1/3), which is why E1 needs the
  paired-interval gate rather than point-estimate band picking.

## Open questions / next tries

- E1 (band-specialised selection) can now be scored against this table; its rule must be fixed before
  scoring and both directions reported, per plan-4 §5. E0 deliberately computes no paired intervals.
- The 16+ band mixes genuine tail accuracy with retirement-order noise (retirees sit behind all finishers
  in `pos`); E4's retirement channel is the natural follow-up, not a band redefinition here.
- Whether the third-look 1–3 reversal for `reverse_only` is noise or a regime effect (2026 regulation
  change is inside test_shift) cannot be resolved on already-seen data; the fresh holdout (T4, n ≥ 40)
  decides, per plan-4 §2.
