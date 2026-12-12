# Plan 4 — exact-position accuracy (amendment 4 to plan 3)

Follows [`plan-1.md`](plan-1.md), [`plan-2.md`](plan-2.md), [`plan-3.md`](plan-3.md). Everything not
changed here still applies: CPU only, no neural networks, walk-forward evaluation, no temporal leakage,
paired per-race statistics, dev-only tuning, append-only results, the working rules in `CLAUDE.md` and
the run protocol in `.claude/skills/pitlane-run/SKILL.md`.

**Status: CLOSED WITH CONDITIONS (see `results/plan4/PLAN4_FINAL_AUDIT.md`).** E0, E1, E3 (dev,
post-hoc) and E4, E4b, A7, E7 (dev, diagnostic) are done; E2 is a recorded decision; E6 is partially
verified; **E5 is dropped by owner decision** (duplicated plan-3's M19; see §3). Outstanding: the
freeze/data divergence blocks holdout scoring (`results/plan4/FREEZE_RECONCILIATION_REPORT.md`,
decision C); historical laps stopped at 63/~180 files; T4 needs wiring into `score.py`.

---

## 1. Why a fourth plan

The one headline metric plan 3 failed to move is the pre-race exact-position rate.

| Model | Dev 2021–23 (66 races) | Third look 2024–26 R20 (68) |
|---|---|---|
| grid order (baseline) | **0.1638** | **0.1624** |
| `final` (frozen) | 0.1512 | 0.1414 |
| `reverse_only` | 0.1697 | 0.1504 |
| `latent_111` | 0.1397 | 0.1458 |

No stored model beats grid on this metric with a 95% interval excluding 0, on either block. 17–19% is
plan-3 §2.2's declared *ceiling*, not a current value; 25% is oracle-with-retirements level (28.0%).

Two stored diagnostics say where the hits go:

1. **Band 1–3.** Grid gets 0.3586 exact there; `latent_111` gets 0.2576 (paired −10.10 pts
   [−19.70, −0.51]). The reverse likelihood repairs exactly that band (+8.08 pts vs grid) but gives the
   gain back at 4–10 and 11+, and `final` reintroduces the front-band loss via the M09 pace column
   (leave-one-out −0.0185 [−0.0382, −0.0000]).
2. **The matrix, not the decoder.** The plan-2 simulator assigns 11.78% mass to the grid slot where
   16.38% is realised; its own expected exact rate is 14.90%, so no decoder of it can reach grid order
   unless the matrix changes (M17 README). Retirement spread explains ~37% of the gap.

**Research question 4:** does band-specialised model selection, or a matrix calibrated on realised
grid-slot mass, make the pre-race exact-position rate beat starting-grid order on races nobody has scored?

## 2. Target and decision rule (fixed before any run)

- **Primary metric:** mean per-race exact-position rate, paired vs grid order.
- **Dev gate (2021–23):** point estimate ≥ grid and ≥ +1.0 point. Dev resolves only ~2 points
  (per-race mean SE ≈ 1.1), so this is a gate, not a claim.
- **Third look (2024–26 R20):** same sign, descriptive, no decision weight.
- **Confirmation:** `T4` (exact rate vs grid) added to `methodologies/P3_final/HOLDOUT_PREREG.md`
  before the first fresh race; read at **n ≥ 40**, not 20.
- **Failure:** dev point estimate below grid, third-look sign flip, or no gain at holdout n ≥ 40.
  Reported as a null: "grid order remains the best pre-race exact-hit predictor".
- **Budget:** ≤ 30 configurations per variant, dev only. Nothing tuned on 2024–26.

## 3. Work packages

| WP | Deliverable | Acceptance | Expected / failure |
|---|---|---|---|
| **E0** | Five-band exact table (1–3, 4–6, 7–10, 11–15, 16+) for grid, `latent_111`, `reverse_only`, `final`, dev and third look, from stored `predictions.parquet` | table stored, no model fitted | n/a (measurement) |
| **E1** | Band-specialised selection: reverse likelihood for places 1–3, reference for 4+, fixed before scoring | paired exact gain vs grid and vs both parents | +1.0–1.5 pts; failure: CI includes 0 |
| **E2** | Role split documented: `final` for rho, `reverse_only` for exact; pace column dropped from the exact-hit model if T3 confirms | doc + decision, no refit | n/a (decision) |
| **E3** | Matrix recalibration toward realised grid-slot mass, then decode D0/D1/D2 | gain with CI; RPS reported unchanged/no degradation | grid parity ≈ +1.4 pts; failure: cannot exceed 16.54% |
| **E4** | Retirement channel: new features from ingested laps/stops; measure exact through the matrix | AUC movement and exact effect | small; failure: no AUC movement |
| **E5** | In-race descriptive read at H5 with `lam_x` fixed in advance | reported separately | 25% target — **DROPPED (owner decision, 2026-12-12; see `results/plan4/PLAN4_FINAL_AUDIT.md` §5). It duplicated plan-3's M19, which already lost to running order at every horizon pair; the 25% figure describes running order, not a model; and with monthly data 2021–22 un-ingested it could not run.** |
| **E6** | 2027 prerequisites: entry list, `expected_teams[2027]`, OpenF1 refresh, unused speed-trap/sector fields | checklist closed before 2027 R1 | n/a (operational) |

### Offline vs online

`data/raw|interim|processed` are git-ignored and empty in a fresh clone. Therefore:

- **Offline (stored artifacts only):** E0 (predictions), E1 (stored model predictions), E3 (stored
  `position_matrices.npz`), E2 (documentation).
- **Online (needs ingestion, ≈5 h):** any refit, E4, E5, and every fresh-holdout score.

E1 and E3 are therefore **post-hoc recombinations of already-scored predictions**, not new model fits.
They are labelled exploratory and cannot by themselves become a finding.

## 4. Do not re-run

Weekend information (all rungs), M05 ensemble, M12 two-stage, M09 race pace (credited to car form),
M11 finishers-only/top-10, M16 S4–S7, M17 decoders on the unrecalibrated matrix, M18 dead-band (proof),
M20 racecraft (4 of 5 fail persistence), A4 rolling re-tune, M14 supplier pooling, stronger driver
penalty, car-penalty re-tune. Measured nulls or proofs; listed with intervals in `attribution.csv`.

## 5. Risks

| Risk | Mitigation |
|---|---|
| Post-hoc band selection fits noise | Rule fixed before scoring; both directions reported; third look checked |
| A 1.5-point gain is below dev resolution | T4 read at holdout n ≥ 40; dev result only a gate |
| Matrix recalibration damages probabilities | RPS reported alongside; guard on its own noise |
| Nothing replicable on 2024–26 | Third look is descriptive only; the holdout decides |
| Fresh holdout empty until 2026 R21 | Nothing can be confirmed in 2026; E6 must land before 2027 R1 |

## 6. Results (written after the E0/E1/E3 runs; nothing here is confirmed)

**E0 — measurement, holds.** The five-band table is
`methodologies/E0_band_audit/results/20261212-0328_e0_band_audit/band_table.csv`. Every stored overall
exact rate reproduces at 0.0 (tester and skeptic both re-derived it independently). Dev, per race mean:

| Model | 1–3 | 4–6 | 7–10 | 11–15 | 16+ | overall |
|---|---|---|---|---|---|---|
| grid | 0.3586 | 0.1919 | 0.1212 | 0.1212 | 0.1068 | 0.1638 |
| `latent_111` | 0.2576 | 0.1364 | 0.1439 | 0.1091 | 0.0947 | 0.1397 |
| `reverse_only` | 0.4394 | 0.1768 | 0.1250 | 0.1091 | 0.0970 | 0.1697 |
| `final` | 0.3636 | 0.1869 | 0.0833 | 0.1152 | 0.0894 | 0.1512 |

Third look: the 1–3 ordering **flips** (grid 0.3676 vs `reverse_only` 0.3333). No intervals; E0 is a
measurement and takes no decision.

**E1 — null, fails the §2 dev gate.** `band_primary` (1–3 from `reverse_only`, 4+ from `latent_111`)
scores 0.1673: +0.34 pts [−3.07, +3.26] vs grid and −0.24 [−1.90, +1.38] vs `reverse_only`. The mirror
rule (1–3 from `latent_111`) is 0.1384, so the direction is not arbitrary — but neither clears the
+1.0-pt gate, and the skeptic found the reverse-vs-grid front-band effect is negative in dev 2021 and
−3.43 [−9.80, +2.94] on the third look. The parents are near-collinear (mean ρ 0.979, 8.2 inversions of
190 per race, top-3 sets overlapping 2.44/3), so there was little band-localised signal to harvest.

**E3 — parity at best, and it costs probabilities.** The mass-matching target is infeasible: at T→0 the
tempered grid-slot mass caps at 0.2174 (pooled) against a realised 2021 value of 0.2288. Fitting T by
grid-slot log-likelihood on 2021 gives T = 0.687. Out of sample on 2022–23, D0 goes 0.1318 → 0.1421
against grid 0.1315: +1.06 pts [−1.79, +3.83]. D2 0.1319 → 0.1364. All-dev is 0.1411, still below grid
0.1638. RPS degrades by −0.0028 [−0.0042, −0.0014]. The M17 grid blend with a CI: 0.1662, +0.24
[−0.30, +0.79]. **Verdict: undetermined vs grid; fails the §3 criterion.**

**E2 — decision recorded.** `final` for rho, `reverse_only` for exact hits: the M09 pace column costs
−1.85 pts exact (CI excluding 0) and is credited to car form, not race pace. T3 on the holdout decides
whether the pace column leaves the exact-hit model.

**E6 — verified, with two corrections.** Jolpica's 2027 driver/constructor endpoints exist but return
`total: 0` today, so `expected_teams[2027]` cannot come from there yet. OpenF1 already serves 2027
sessions, but 2027 is missing from `configs/ingest3.yaml:18` and the `range(2014, 2027)` loader loop.
Speed-trap and sector fields are already ingested for **Race** sessions only (fields whitelisted in
`ingest3.py:33-34`, stored at `:301-302`); a pre-race trait would need Q/P-session ingestion.
`fia_docs.py:539-546` raises on the first 2027 document without `expected_teams[2027]`.

**Reading:** no work package produced an exact-rate gain over grid order. The prior for T4 at holdout
n ≥ 40 should be "grid order remains the best pre-race exact-hit predictor". E1 and E3 combined stored
predictions and matrices *after* the fact; they cannot become findings under §2.

## 7. D0 diagnosis (read-only, from stored predictions; the gate for E4)

Four analyses in `results/plan4/` (`error_driver`, `error_team`, `error_circuit`, `error_prediction`).
Dev = 66 races, `final`, outcome-free ranking. All recompute the stored metrics at max diff 0.0.

**Where the error is.** Retirements are 12.0% of entries but **26.9% of total absolute error** (mean
|error| 7.27 places against 2.69 for finishers). Errors of ≥4 places carry **70.5%** of MAE. The problem
is not a few catastrophic races: ~23% of all pairs are inverted (42.9 adjacent swaps per race, against
grid's 49.2), i.e. many small errors plus a heavy tail.

**By share of absolute error** the order is: back-of-field finishers 36.8%, mid-field finishers 29.2%,
retirements 26.9%, front band 7.1%. **By per-entry size** it is retirements 7.27, back field ~3, front ~1.

**Headroom.** Giving the model perfect retirement *positions* — a ceiling, not classification — would take
`final` from exact 0.1512 to **0.3108**, MAE 3.236 → 1.948, ρ 0.663 → 0.857 on dev (0.1414 → 0.2937 on
the third look). The same construction on `latent_111` reproduces the stored 28% oracle (0.268), so the
method is sound.

**Other findings that matter more than expected.**
- *Winner prediction flips.* `final` wins 42/66 = 63.6% on dev against grid's 54.5%, but 31/68 = 45.6% on
  the third look against grid's 60.3%. The champion's strongest-looking claim does not replicate.
- *Compression bias is systematic.* Front teams are over-rated (red_bull −1.96, mercedes −1.83,
  ferrari −1.37 places/row pooled), back teams under-rated (haas +1.81, williams +1.71, sauber +1.26),
  in every season; 10 of 61 lineage-seasons survive Holm.
- *Teammate ordering is not better than grid:* 0.701 vs 0.693, McNemar p = 0.22.
- *No circuit-type effect:* all 18 type contrasts include 0. Monaco is the only repeated loss (n = 3+3).
  One degenerate race, Spa 2021 R12 (1 lap), is 19.6% of dev's negative exact differences; excluding it,
  the dev exact difference is −0.13 pts.
- *DNF hazard:* AUC 0.550 dev, 0.607 (2024–25), 0.726 (2026); calibration ragged (dev top decile predicts
  0.212, observed 0.145), so the mechanism is learnable but the probabilities are not usable as they stand.

### Gate decision (taken after seeing D0 — recorded, not hidden)

The research plan's gate required E4 to address **the largest single error source**. By share of
absolute error it does not: back-of-field finisher ordering is larger (36.8% vs 26.9%). The gate as
written therefore **fails for E4**, and that is stated rather than reinterpreted silently.

E4 is nevertheless kept, on a criterion now stated explicitly: **largest recoverable error with an
identified signal.** Back-of-field ordering has no identified signal in this data (that is why it has
survived every lever tried); retirements have a measured hazard that is 0.607–0.726 AUC outside dev.
Choosing this criterion after seeing D0 is a selection decision and is recorded as one.

**Consequence for expectations.** The +15.96-point bound credits perfect retirement *positions*. A
classifier cannot deliver that. The realistic target stays what §3 of the research plan states: AUC
0.550 → ≥ 0.60 on dev, +1–2 points exact, ρ +0.005. If the hazard improves but the order does not, that
is a null for the order and must be reported as one.

**New candidate raised by D0 (E4b, now run):** a dispersion/calibration term against the systematic
compression (front over-rated, back under-rated). It targets the 36.8% back-field share and is cheaper
than E4, but no stored experiment had isolated it, so it stayed a second rung.

## 8. Experiment ledger, plan 4 (what was tried, what it did)

| WP | Idea | Result | Where |
|---|---|---|---|
| E0 | five-band exact audit | measurement only; reproduces every stored rate at 0.0; dev 1–3 = grid 0.3586, latent 0.2576, reverse 0.4394; third look flips | `results/plan4/`, `methodologies/E0_band_audit` |
| E1 | band-specialised selection (reverse front, latent tail) | **null**: +0.34 pts [−3.07, +3.26] vs grid; −0.24 vs reverse | `methodologies/E1_band_select` |
| E2 | role split (final for rho, reverse for exact) | decision recorded; pace column costs −1.85 pts exact | §6 |
| E3 | matrix recalibration to realised grid-slot mass | **parity at best**: +1.06 [−1.79, +3.83] vs grid on 2022–23; RPS −0.0028 [−0.0042, −0.0014] | `methodologies/E3_matrix_calib` |
| D0 | error diagnosis | retirements 26.9% of error; ≥4-place errors 70.5% of MAE; winner flips (63.6% dev vs 45.6% third look); compression bias systematic | `results/plan4/error_*` |
| E4b | dispersion / band / lineage calibration | **FAIL** (champion retained). A = 0.0 by proof; B negative everywhere; C best +0.60 pts [−1.50, +2.81] with worse MAE/ρ; finishers-only fit 0.1435 < 0.1512, so the signal was retirement contamination | `methodologies/E4b_dispersion`, `results/plan4/E4B_REPORT.md` |
| E4 | retirement hazard + classification-aware ordering | **FAIL**. Label audit found 2.52% of entries classified-but-retired. Restricted hazard refit AUC 0.506/0.519 vs M07 0.551/0.558. Decoders: C1 exact −0.08 pts and retiree MAE −0.034; C2 L2 exact −0.46; C0's grid never reordered (needs λ > 6.7). No favourable interval anywhere | `methodologies/E4_retirement`, `results/plan4/E4_REPORT.md` |
| E6 | 2027 prerequisites | verified with two corrections (Jolpica 2027 empty; 2027 missing from ingest config/loader; Q/P session speed fields not fetched) | §6 |
| E5 | in-race read at H5 with `lam_x` fixed | **DROPPED** by owner decision: duplicate of M19 (which lost to running order at all six horizon pairs), the 25% figure describes running order rather than a model, and the prerequisite laps were not ingested | §3, audit §5 |

**Closed families (do not re-run):** monotone score transforms of any kind (proved zero), band offsets
(negative), lineage offsets fitted on all rows (contamination), grid blending (twice null), metric-matched
decoding on the unrecalibrated matrix (null), dead-band (proof), retirement-aware reordering of the order
(neutral to worse, and it costs retiree accuracy). What remains open is not a decoder or a calibration:
it is new information, and the only confirmatory test is the fresh holdout at n ≥ 40.
