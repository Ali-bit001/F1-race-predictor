# E1 — Band-specialised selection (reverse for 1–3, reference for 4+)

**Status:** done (dev, post-hoc, no decision weight)
**Plan reference:** docs/plans/plan-4.md §3 E1 (decision rule §2)
**Factors:** n/a — no model is fitted; stored out-of-sample predictions are recombined

> Exploratory only. This is a post-hoc recombination of predictions that were already scored on the
> same 66 dev races. It is **not a finding** and carries no decision weight (plan-4 §3, §5). The only
> clean test is the fresh holdout; nothing here was scored on 2024–26.

## Hypothesis

Plan-4 §1 diagnostics: `reverse_only` repairs the 1–3 band (exact 1–3: 0.4394 vs grid 0.3586,
`latent_111` 0.2576) but gives the gain back at 4–10 and 11+. If the two parents' strengths really
were band-localised, taking places 1–3 from `reverse_only` and the remaining places ordered by
`latent_111` would beat both parents and grid order on the overall exact rate. Plan-4 §3 expects
+1.0–1.5 points vs grid; failure is a 95% interval including 0. Against §2's dev gate
(point estimate ≥ grid and ≥ +1.0 point vs grid), the primary rule below reaches +0.34 points
with an interval covering 0 — i.e. it does not clear the gate, and the interval failure criterion applies.

## Method

Nothing is fitted. Stored dev (2021–23, 66 races, 1,311 entries) walk-forward predictions are
recombined per race:

- **Primary rule (`band_primary`, fixed before scoring):** predicted places 1–3 are the top 3
  drivers in `reverse_only`'s ordering, in that order; places 4+ are the remaining drivers
  ordered by `latent_111`'s score.
- **Mirror control (`band_mirror`):** places 1–3 from `latent_111`, places 4+ from `reverse_only`.
- **Parents alone:** `reverse_only` and `latent_111` rankings as stored.

Parents, located via `results/plan3/leaderboard.csv` (`run_dir`, split `dev`):

| Parent | Leaderboard label | Stored run |
|---|---|---|
| `reverse_only` | `m11_latent_111_reverse` | `methodologies/M11_likelihood_variants/results/20261116-2036_m11_latent_111_reverse_dev` |
| `latent_111` | `m11_ref_latent_111` | `methodologies/M11_likelihood_variants/results/20261116-2036_m11_ref_latent_111_dev` |

Identity checks (all max diff 0.0 over 1,311 entries): the `reverse_only` scores are identical to
the P3-family dev chain stored as `p3_loo_r1_minus_pace_hist`, and the `latent_111` scores are
identical to both the plan-1 M03 `latent_111` run and `p3_ref_latent_111`. The literals
`reverse_only` / `latent_111` are plan-4 display names, not plan-3 leaderboard labels; the runs
above are the ones whose dev exact rates match plan-4 §1 (0.1697 / 0.1397).

Ranking is outcome-free: stored scores go through `pitlane.plan3.runutil.outcome_free`
(ties by `driverId`, never row order — in fact neither parent has any tied scores in dev).
The cut at 3 is the plan-4 rule; no other cut is scored. The combined ordering is written as
`score = -place`, so `pitlane.plan3.attribution.race_table` applied to `predictions.parquet`
reproduces it exactly. Grid order is `pitlane.plan3.decode.grid_utility(grid, driverId)`
on the stored `grid` column (checked equal to the stored `m17_grid_free` scores, max diff 0.0).

Metrics: per-race exact-position rate and exact-by-band rates (1–3, 4–10, 11+) from `race_table`
(which applies `exact_by_band`: share of entries whose *actual* place is in the band predicted at
exactly that place), then paired per-race bootstrap gains from `paired_gain`
(10,000 resamples, seed 0) vs grid order, vs `reverse_only` and vs `latent_111`.
No new statistics are implemented in `run.py`.

## Leakage notes

Nothing is fitted and only stored out-of-sample predictions are combined. Both parents are
walk-forward (refit before every dev race on earlier races only), so every stored score for a race
was produced from pre-race information; the recombination uses only those scores plus `driverId`
for tie-breaking. `pos` / `classified` are read solely for scoring, as in every stored run.
No 2024–26 prediction is touched. The residual leakage is selection-level, not temporal: the rule
was motivated by dev band diagnostics, and both parents' hyperparameters were also chosen on dev.
That is why this carries no decision weight.

## How to run

```
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe methodologies\E1_band_select\run.py --config methodologies\E1_band_select\config.yaml
```

Writes `results/20261212-0328_e1_band_select_dev/` (`config.yaml`, `metrics.json`,
`per_race_metrics.csv`, `predictions.parquet`, `paired_gains.csv`, `git_commit.txt`).
`predictions.parquet` holds all four variants (`variant` column, 1,311 rows each) so every
number below can be recomputed from the file alone with `race_table`.

## Results

Dev 2021–23, 66 races. Exact rates are mean per-race rates. Gains are paired per-race
bootstrap (10,000 resamples, seed 0); positive = candidate better. Intervals are post hoc.

| Variant | exact | exact 1–3 | exact 4–10 | exact 11+ |
|---|---|---|---|---|
| `band_primary` (1–3 reverse, 4+ latent) | 0.1673 | 0.4394 | 0.1407 | 0.1030 |
| `band_mirror` (1–3 latent, 4+ reverse) | 0.1384 | 0.2576 | 0.1364 | 0.1029 |
| `reverse_only` (parent) | 0.1697 | 0.4394 | 0.1472 | 0.1029 |
| `latent_111` (parent) | 0.1397 | 0.2576 | 0.1407 | 0.1030 |
| grid order | 0.1638 | 0.3586 | 0.1515 | 0.1138 |

| Candidate vs reference | exact gain | 95% CI |
|---|---|---|
| `band_primary` vs grid | +0.34 pts | [−3.07, +3.26] |
| `band_primary` vs `reverse_only` | −0.24 pts | [−1.90, +1.38] |
| `band_primary` vs `latent_111` | +2.76 pts | [+1.38, +4.11] |
| `band_mirror` vs grid | −2.55 pts | [−6.53, +0.93] |
| `band_mirror` vs `reverse_only` | −3.13 pts | [−4.35, −1.91] |
| `band_mirror` vs `latent_111` | −0.13 pts | [−1.73, +1.52] |
| `reverse_only` vs grid | +0.58 pts | [−3.32, +4.06] |
| `reverse_only` vs `latent_111` | +2.998 pts | [+0.92, +5.06] |
| `latent_111` vs grid | −2.42 pts | [−6.11, +0.69] |

Band detail for the primary rule (`results/.../paired_gains.csv`): vs grid, 1–3 is
+8.08 pts [−2.02, +18.18] (identical to `reverse_only` by construction), 4–10 is
−1.08 [−5.63, +3.46] and 11+ is −1.08 [−4.78, +2.17]. Vs `latent_111` the whole gain is the
1–3 band (+18.18 [+11.11, +24.75]); the tail is unchanged by construction at 11+ and
0.00 [−1.95, +1.95] at 4–10 (pooled hits: primary 219/1,311 vs reverse 222, latent 183, grid 215).

## What we learned

- The primary rule does **not** beat its best parent: 0.1673 vs `reverse_only` 0.1697
  (−0.24 pts [−1.90, +1.38]). Swapping the tail from `reverse_only` to `latent_111` changes
  almost nothing — the two tails score nearly identically (4–10: 0.1407 vs 0.1472; 11+: tied) —
  so there is no band-localised tail advantage to harvest. The parents' top-3 sets already overlap
  heavily (mean 2.44 of 3 drivers), which limits what any 1–3/4+ split can do.
- Vs grid the primary rule is +0.34 pts with an interval spanning zero ([−3.07, +3.26]):
  below the plan-4 §2 dev gate (+1.0 point) and a failure by the §3 criterion (CI includes 0).
  The 1–3 repair (+8.08 pts vs grid along the `reverse_only` ordering) is real as a *repair of the
  reference's defect* — `latent_111` sits −10.10 pts below grid there — but both grid contrasts
  on that band include 0, and the losses at 4–10/11+ vs grid cancel it overall.
- The mirror control behaves as a sanity check should: putting `latent_111` on 1–3 reproduces
  `latent_111`'s front-band deficit (−10.10 pts vs grid on 1–3) and lands at 0.1384 overall.
  The ordering information is in the front band, not in the recombination.
- Weakest point: the primary-vs-`reverse_only` contrast is essentially the only question this
  design can answer, and it is a near-null on 66 races with a ±~1.6-pt resolution — the tail
  parents are too similar for the split to be identified, so "no measurable difference" here
  cannot distinguish "no band effect" from "band effect smaller than the noise". Combined with
  the post-hoc motivation on the same races, this result should be read as a measurement that
  the recombination adds nothing detectable, not as evidence about band specialisation in general.

## Open questions / next tries

- None within E1's scope (no other cut, no tuning — per plan-4 §3 the mirror is the only control).
  If band selection is ever carried forward, it needs the fresh holdout (`T4`, n ≥ 40) and a rule
  fixed before those races; dev cannot resolve a 1–1.5-pt effect (plan-4 §2, §5).
- The 1–3 repair itself (`reverse_only` vs grid, +8.08 pts [−2.02, +18.18]) remains the live
  exact-rate lead from plan 3; E1 adds no evidence for or against it beyond the controls above.
