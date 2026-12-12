# Constructor-strength challenger (E7) — result

**Verdict: FAIL.** No credible development-set improvement; champion retained; no further tuning.
Full detail: `methodologies/E7_constructor_strength/README.md`.

## What was tested

A7's deferred hypothesis: the likelihood under-states persistent constructor differences because each
`b[lineage, season]` is learned within one season and shrunk toward zero/previous season. Challenger: one
optional penalty shrinking `b[l,s]` toward its lineage's **cross-season mean**, fitted on **classified
finishers only**, with the mean masked to training seasons. One switch (`lam_p`, default 0 = bitwise old
model), fixed λ grid {2, 5, 20, 50}, no other architecture.

## Headline numbers (dev, 66 races)

| Arm | exact | MAE | ρ |
|---|---|---|---|
| cell 111 (`plain`) | 0.1379 | 3.3650 | 0.6451 |
| finishers-only (`fin`) | 0.1579 | 3.3005 | 0.6465 |
| challenger, best λ (5 or 20) | 0.1594 | 3.3128 / 3.3356 | 0.6442 / 0.6409 |

Versus its own finishers-only control, the challenger is **+0.14 pts exact [−0.77, +1.13]** — inside the
noise — while MAE and ρ are significantly worse at three of four λ (e.g. λ=20: MAE −0.035 [−0.064, −0.007],
ρ −0.0056 [−0.0092, −0.0021]). Season split for the best arm: +4.3 / −0.2 / −1.7 pts. Nothing survives the
decision gate.

## The result that outranks the challenger

**The base model no longer reproduces on the rebuilt data.** Cell 111 run fresh gives exact **0.1379**
against the stored `latent_111` **0.1397**, with a maximum per-race difference of **0.116** and winner hit
**−19.7 pts**. The model is unchanged; the data was re-ingested this session. Consequences:

1. Any "gain vs stored champion" in this experiment is confounded by the rebuild, not a model effect.
2. The rebuild independently shifts dev results by ≈1.3 pts exact and ≈0.13 MAE — the same freeze/data
   divergence already blocking the holdout, now quantified on an unchanged model.

## Leakage and integrity

Finisher-only restriction enforced; walk-forward refit each race; prior mean masked to training seasons;
`lam_p = 0` bitwise identical to the old objective; analytic gradient equal to finite differences;
`race_id ≤ 203` asserted; no holdout read. Three property tests added and passing.

## Decision record

Per the agreed gate, the tester and skeptic passes were **not** run because the challenger failed before
that stage. The branch `plan4/constructor-strength` holds the experiment; the champion, frozen config and
holdout are untouched.

## Recommended next action

Not modelling. Resolve the freeze/data divergence first: until an unchanged model reproduces on a fresh
build, no dev result — including this one — can be compared to anything stored.
