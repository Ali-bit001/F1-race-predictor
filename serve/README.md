# serve — the frozen plan-3 model as a prediction provider

The F1 FanRouter publishes a prediction contract (`FanRouter/docs/prediction-contract.md`, `GET /api/model/schema`) and
POSTs a `PredictionRequest` to whatever `PREDICTION_API_URL` points at. This directory answers it with the frozen plan-3
pre-race model (`methodologies/P3_final`, config sha256 `24ef86b6…be00`).

Nothing here re-fits, re-tunes or edits the model. `src/pitlane/**` and every freeze file are untouched; this layer only
calls the public entry points of `pitlane.plan3.final` and maps their output onto the contract.

```
POST /predict   PredictionRequest  →  PredictionResult
GET  /health    status, model version, config hash, data cutoff
```

## Run it locally

```bash
# from the repository root
python -m serve.api --port 8100                      # or: PYTHONPATH=src python -m serve.api
python -m serve.api --port 8100 --token devtoken      # require Authorization: Bearer devtoken
```

It refuses to start if `frozen_config.yaml` no longer matches `FREEZE.md`, if the serving snapshot is incomplete, or if
`latent_strengths.parquet` is not row-aligned with `entries2.parquet`. The first boot loads ~5,600 rows and the pace table
(≈1 s); each race then costs ≈0.3 s and is memoised per round for the process lifetime.

Then point the FanRouter at it and restart its API:

```bash
# F1 FanRouter/server/.env
PREDICTION_PROVIDER=http
PREDICTION_API_URL=http://127.0.0.1:8100/predict
PREDICTION_API_TOKEN=devtoken
PREDICTION_TIMEOUT_MS=60000
```

```bash
curl -s localhost:8100/health | head -c 400
curl -s -X POST localhost:8100/predict -H 'Content-Type: application/json' \
     -H 'Authorization: Bearer devtoken' -d @serve/tests/fixture_request_2026_r14.json
```

## Contract mapping

Request fields read: `schemaVersion` (`1.0`), `target` (`race` only), `season`, `round`, and
`drivers[].{driverId,code,driverNumber}` for labelling. The rest of the request — standings, points, wins, recentForm,
gridPosition, context — is part of the published contract but **not** an input of this model; the model reads its own
walk-forward tables, and the answer says so in `notes` rather than pretending otherwise.

| `PredictionResult` | Source |
|---|---|
| `schemaVersion` | `"1.0"` |
| `modelVersion` | `p3-final-<first 8 of the verified config sha256>` |
| `provider`, `isMock` | `http` / `false` (the FanRouter overwrites both anyway) |
| `generatedAt`, `target`, `season`, `round` | UTC now / echoed from the request |
| `entries` | the model's rows for that race, restricted to drivers present in the request, in decoder D0 order — the array order **is** the predicted order, because the interface renders it unchanged |
| `driverId` | the model's `driverId`, same Jolpica/Ergast namespace as the request |
| `driverNumber`, `code` | copied from the request (the model does not carry them) |
| `expectedPosition` | `e_pos` = simulator `E[position]`, 2 dp |
| `winProbability` | `P_[:, 0]` — simulated win share |
| `podiumProbability` | `P_[:, :3].sum()` |
| `pointsProbability` | `P_[:, :10].sum()` |
| `expectedPoints` | `Σ_pos P_[driver, pos] · points(pos)` with `25,18,15,12,10,8,6,4,2,1`; retirees sit in the tail rows, so a DNF scores 0 |
| `confidence` | `1 − H(P_[driver]) / log n` — how concentrated the simulator is about that driver's slot |
| `overallConfidence` | mean of the entry confidences |
| `latencyMs` | service-side compute time |

`podium ≥ win` and `points ≥ podium` hold by construction (`P_` is a position distribution), and the field's expected
points sum to the 101 points on offer — both are asserted in `tests/test_serve_contract.py`.

**Honesty rules.** No probability is invented: every number comes from the simulator's matrix. Drivers in the request
with no model row (a reserve who did not enter the race) are omitted and named in `notes`, never given a placeholder.
`target=qualifying` answers `422 UNSUPPORTED_TARGET`: the frozen model has no qualifying target, and its practice-only H1
horizon predicts race order without probabilities. The dev-accuracy caveat travels to the interface in `notes`: Spearman
rho 0.663 and exact-position rate 0.151 against starting-grid order 0.164, holdout `n = 0`.

## Refusals

| Code | HTTP | When |
|---|---|---|
| `VALIDATION` | 400 | body is not JSON, wrong `schemaVersion`, missing/duplicate-free `drivers`, non-integer season/round |
| `UNAUTHORIZED` | 401 | `PREDICTOR_API_TOKEN` is set and the bearer token does not match |
| `UNKNOWN_ROUND` | 404 | the race is not in the snapshot (nothing ingested yet), or no requested driver is in its field |
| `UNSUPPORTED_TARGET` | 422 | `target: "qualifying"` |
| `UNAVAILABLE` | 503 | the snapshot or the frozen config is unusable |
| `INTERNAL` | 500 | unexpected failure while scoring |

The FanRouter maps any non-2xx to `503 PROVIDER_UNAVAILABLE` and shows its own failure state, so the reason is written to
this process's stderr (`POST /predict refused …`) — read the Render logs.

## Tests

```bash
PYTHONPATH=src python -m pytest tests/test_serve_contract.py -q
```

21 tests, ~6 s: request validation, the freeze refusal, the snapshot manifest, parity with
`pitlane.plan3.final.predict_race` on 2026 R1/R9/R14 (probabilities to 1e-4, identical driver order), the contract
invariants, the points-sum identity, and every HTTP path including the token.

## Deploy on Render

`render.yaml` at the repository root describes a Docker web service built from `serve/Dockerfile` with the serving
snapshot baked in (`serve/data/`, 4.4 MB, committed because `data/` is git-ignored and `laps.parquet` is not reproducible
— see `serve/data/README.md`).

1. Render dashboard → **New → Blueprint** → pick this repository → apply. The service builds, then
   `GET /health` must answer `{"status":"ok",…}` before traffic shifts.
2. Set `PREDICTOR_API_TOKEN` in the dashboard (it is `sync: false` in the blueprint) to a long random string.
3. Copy the service URL and wire the **FanRouter API** service on Render:

   ```
   PREDICTION_PROVIDER=http
   PREDICTION_API_URL=https://<service>.onrender.com/predict
   PREDICTION_API_TOKEN=<same string>
   PREDICTION_TIMEOUT_MS=60000
   ```

4. Redeploy the FanRouter API, then check the model from the FanRouter repo: `npm run model:check` (it POSTs a captured
   fixture and validates the answer with the shared zod schema).

**Free plan caveat.** The instance spins down when idle; the first request after that pays a container cold start
(typically 30–60 s), which can exceed the FanRouter's `PREDICTION_TIMEOUT_MS` ceiling of 60000. The retry button then
succeeds because the container is warm again. Switch `plan: starter` in `render.yaml` if the first visit must never wait.
Measured footprint: ~252 MB resident after a prediction, against 512 MB on the free plan, with one scoring thread.

**Size and build.** The image is ≈600 MB (Python 3.13 + numpy/pandas/pyarrow/scipy/scikit-learn/lightgbm + 4.4 MB of
data). If the plan's disk budget ever bites, the data is the only part that must stay.

## Refreshing the data

The image is a snapshot through 2026 R23. New races need an ingest, a re-copy into `serve/data/`, and a rebuild — the
steps are in [`data/README.md`](data/README.md). `/health` reports the cutoff, so a stale deployment is visible without
reading logs.
