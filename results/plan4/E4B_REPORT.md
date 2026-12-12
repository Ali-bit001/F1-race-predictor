# E4b — dispersion calibration: experiment report

**Verdict: FAIL.** The champion (`final`) is retained. No rung improves the order without a larger
regression elsewhere, rung A is zero by proof, and the single positive estimate is retirement
contamination (shown below).

Branch `plan4/e4e5` · run `methodologies/E4b_dispersion/results/20261212-0432_e4b_dispersion_dev` ·
dev 2021–23, 66 races, 1,311 entries · nothing at or after the third look was read.

## 1. Hypothesis and its source

D0 found a systematic front/back bias: front teams over-rated (red_bull −1.96, mercedes −1.83,
ferrari −1.37 places/row), back teams under-rated (haas +1.81, williams +1.71, sauber +1.26), same sign
in every season, 10/61 lineage-seasons surviving Holm. Hypothesis: if that is a calibration defect, a
lightweight correction should raise exact-position accuracy and MAE, especially at the back.

**Selected after seeing D0.** It is exploratory; a dev pass would have been weaker evidence than a
pre-declared one. It failed anyway.

## 2. The invariance result (rung A)

Order metrics are functions of the predicted **order**; the champion's order is the ranking of its score
vector. Any per-race strictly increasing transform therefore leaves the order unchanged.

Measured: nine non-identity transforms (temperature 0.5/2/4, power 0.5/2, variance ×1.5/×2, rank→normal,
isotonic) plus T = 1 as the identity control. **Max |difference| over 12 metrics × 66 races = 0.0 for
every one**, and 0 of 1,311 entries change rank.

**Interpretation:** the compression D0 measured is a *location* error per car, not a *spread* error. No
dispersion fix can exist in this family — including any future "widen the distribution" proposal. The
caveat: this holds for order metrics. Score magnitude still enters the Plackett–Luce probabilities and
RPS with τ held fixed; those are not in this claim set.

## 3. Rungs B and C

Walk-forward, offsets from strictly earlier races only, `utility = −predicted_place + β`, `driverId` ties
(outcome-free), λ ∈ {1, 5, 20, 50}.

| Variant | exact | MAE | ρ | winner | 11+ exact |
|---|---|---|---|---|---|
| champion `final` | 0.1512 | 3.2358 | 0.6632 | 0.636 | 0.1027 |
| B λ=1 | 0.1358 | 3.3109 | 0.6598 | 0.636 | — |
| B λ=50 (best band) | 0.1479 | 3.2545 | 0.6632 | 0.636 | — |
| C λ=5 (best lineage) | **0.1572** | 3.3395 | 0.6495 | 0.606 | 0.0840 |
| C λ=50 | 0.1481 | 3.2632 | 0.6600 | 0.591 | 0.1025 |

Paired per-race gains vs champion (positive = better), 10,000 resamples, seed 0:

| Variant | exact | MAE | ρ | winner |
|---|---|---|---|---|
| B λ=1 | −1.54 pts | −0.075 | −0.0033 | 0.000 |
| B λ=50 | −0.33 pts | −0.019 | +0.0001 | 0.000 |
| C λ=5 | **+0.60 pts [−1.50, +2.81]** | **−0.104 [−0.160, −0.047]** | **−0.0136 [−0.0214, −0.0056]** | −0.030 [−0.121, +0.061] |
| C λ=50 | −0.31 pts | −0.027 [−0.057, +0.001] | −0.0032 [−0.0069, +0.0006] | −0.045 [−0.106, 0.000] |

B is negative on exact, MAE and ρ for every λ (only `top3_exact` moves up, +6.1 pts at λ=50, and that
metric is coarse: 13→17 races of 66). C λ=5 buys +0.6 points of exact rate and pays with a worse MAE
(CI excluding 0), a worse ρ (CI excluding 0), a worse winner hit and a worse back-field exact rate.

**Season split (exact):** C λ=5 2021 +2.51 pts, 2022 **−1.16**, 2023 +0.45 — it sign-flips, unlike the
bias it was meant to exploit. **Drop-one:** without race 203 the gain is +0.23 pts; dropping the top two
races flips it to −0.10. Race 203 alone is 63% of the summed gain.

### 3a. The result is retirement contamination (post-hoc diagnostic)

The skeptic's counterfactual, now stored as a diagnostic variant: fit C's offsets on **classified
entries only**, λ = 5. Exact falls to **0.1435**, below the champion's 0.1512 (−0.77 pts).

So the nominal car-level bias is mostly DNF contamination: front cars are demoted because their
retirements produce large negative residuals, not because their pace was mispriced. D0 already showed
retirements are 12.0% of rows but 26.9% of absolute error; this diagnostic shows that is what the
"correction" was fitting.

## 4. Acceptance gate

| Requirement | Result |
|---|---|
| exact **or** MAE improves | exact +0.60 pts, but MAE −0.104 with a CI excluding 0 → no net improvement |
| paired interval excludes 0 | exact [−1.50, +2.81] includes 0 → fail |
| gain not driven by ≤2 races | drop race 203 → +0.23 pts; drop top two → −0.10 → fail |
| back-field improves without front regression | 11+ exact −1.87 pts → fail |
| ρ and winner hit not materially worse | ρ −0.0136 (CI excludes 0), winner −3.0 pts → fail |
| reproducible from stored artifacts | yes after the fix in §5 — `predictions.parquet` now holds per-entry predictions for all variants |

**FAIL.** Champion retained; no rung re-tuned.

## 5. Corrections made during review

- `top3_exact` was first computed as `set(rk[rk<=3]) == set(pos[pos<=3])`, which is always true. Fixed to
  compare entry indices; the champion's value, 0.197, now matches D0's 13/66.
- `predictions.parquet` first stored per-race metric tables for B/C instead of per-entry predictions, which
  made the claim chain unauditable. Fixed: 13,110 rows = 10 variants × 1,311 entries.
- Both are recorded here rather than quietly patched.

## 6. Statistics and multiplicity

18 configurations were run (9 non-identity A transforms, all mathematically zero; 4 B; 4 C), plus one
post-hoc diagnostic. Among the **8 non-degenerate** rungs exactly one exact estimate is positive
(z = 0.54, sign test p = 0.88); simulating a null with the empirical covariance of the eight gain series
gives P(best-of-8 ≥ observed) ≈ 0.83. No rung's 95% interval excludes 0, so a Holm adjustment over the
eight could only widen intervals; it changes no conclusion.

## 7. Known limitations

- Post-hoc hypothesis chosen after D0; cannot be confirmatory.
- Offsets use only earlier dev races, so the first races have no history (identity).
- `lineage` absorbs rebrands; a genuine mid-season change cannot be separated.
- The residual signal is dominated by retirements (see §3a), so a car constant is the wrong instrument.
- No third-look or holdout evaluation: the rung failed before reaching them.

## 8. Recommendation

Retain `final`. Do not ship dispersion, bandwise or lineage calibration. This closes the "make the
distribution look right" family (proved for monotone transforms, measured for learned offsets). The
remaining lever is the one that changes *which* entries are ranked — the retirement channel (E4) — and it
carries the same warning this experiment just demonstrated: retirement signal contaminates anything
fitted on residuals. Confirmation still rests on the pre-registered holdout at n ≥ 40.

## 9. Review record

- **Tester:** two tests added (`tests/test_e4b_invariance.py`, `tests/test_e4b_leakage.py`), both passing;
  all E4b numbers reproduced at 0.0 from stored artifacts; full suite 936 passed, 631 skipped, 21 failed,
  25 errors — the failures are the known pre-existing CRLF/code-stamp/empty-`data` groups plus M14/M10/M20
  reproduction tests that need git-ignored data.
- **Skeptic:** FAIL verdict confirmed; re-derived every number; found the `predictions.parquet` defect and
  the finisher-only counterfactual now stored in §3a.
