"""E0 — five-band exact-position table (plan 4 §3, E0). Measurement only; nothing is fitted.

    python methodologies/E0_band_audit/run.py [--config methodologies/E0_band_audit/config.yaml]

Reads stored `predictions.parquet` (+ `per_race_metrics.csv` for cross-checks) for the four models
(grid order, latent_111, reverse_only, final) on two blocks (dev 2021-23; the 2024-26 third look),
ranks outcome-free (ties by driverId, never row order), and writes the five-band exact-position table
(places 1-3, 4-6, 7-10, 11-15, 16+) to a new results/<run_id>/ folder: config.yaml, metrics.json,
band_table.csv, per_race_metrics.csv. No model is fitted, no network, no ingestion; a missing stored
file stops the run (no substitutes).

Band definition reuses `pitlane.plan3.attribution.exact_by_band`: per race, the share of entries whose
ACTUAL place lies in the band that were predicted at exactly that place. That helper ships three bands
(1-3, 4-10, 11+); E0 subdivides the latter two at the E0 cut points (4-6 / 7-10, 11-15 / 16+) with the
identical rule, takes 1-3 directly from the helper, and asserts the five bands recompose the helper's
4-10 and 11+ (and the overall exact rate) and match the stored per-race values. Aggregation is the
mean of per-race rates (unit of analysis = race, as in plan 3); pooled entry-level rates are also
written. Grid order is `pitlane.plan3.decode.grid_utility(grid, driverId)`; the stored grid scores are
checked against it (max diff 0.0) — the dev grid model is the stored outcome-free `m17_grid_free` run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pitlane.config import METHODS, ROOT, load_yaml, save_yaml
from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import attribution as A
from pitlane.plan3 import decode as DEC
from pitlane.plan3.runutil import outcome_free

OUT = METHODS / "E0_band_audit"
BANDS5 = {"exact_1_3": (1, 3), "exact_4_6": (4, 6), "exact_7_10": (7, 10),
          "exact_11_15": (11, 15), "exact_16p": (16, 10_000)}
MODELS = ["grid", "latent_111", "reverse_only", "final"]


def git_id() -> str:
    h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=ROOT).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "methodologies/E0_band_audit"],
                                    text=True, cwd=ROOT).strip()
    return h + ("+dirty" if dirty else "")


def need(path: Path) -> Path:
    """Fail loudly on a missing stored file instead of substituting anything."""
    if not path.exists():
        raise FileNotFoundError(f"E0: required stored file missing: {path}")
    return path


def resolve_dev_run(leaderboard: str, label: str, split: str) -> tuple[str, Path]:
    """Last (run_id, run_dir) for (label, split) in a leaderboard, per the task's source rule."""
    lb = pd.read_csv(need(ROOT / leaderboard))
    sub = lb[(lb["label"] == label) & (lb["split"] == split)]
    if len(sub) == 0:
        raise ValueError(f"E0: no leaderboard row for label={label!r} split={split!r} in {leaderboard}")
    row = sub.iloc[-1]
    return str(row["run_id"]), need(ROOT / str(row["run_dir"]))


def band_hit(rk: np.ndarray, pos: np.ndarray, lo: int, hi: int) -> float:
    """Same rule as attribution.exact_by_band for one band: share with actual place in [lo, hi] hit exactly."""
    m = (pos >= lo) & (pos <= hi)
    return float((rk[m] == pos[m]).mean()) if m.any() else float("nan")


def per_race_bands(preds: pd.DataFrame) -> pd.DataFrame:
    """Per-race five-band exact rates (outcome-free ranking) + recomposition checks vs exact_by_band."""
    rows = []
    for rid, g in preds.groupby("race_id", sort=True):
        pos = g["pos"].to_numpy(float)
        cls = g["classified"].to_numpy(bool)
        rk = pred_rank(g["score"].to_numpy(float))
        b3 = A.exact_by_band(rk, pos, cls)               # repo helper: exact_fin, exact_1_3, exact_4_10, exact_11p
        row = {"race_id": rid, "season": int(g["season"].iloc[0]), "n": len(g), "exact_overall": float((rk == pos).mean())}
        for name, (lo, hi) in BANDS5.items():
            row[name] = band_hit(rk, pos, lo, hi)
            row[f"n_{name}"] = int(((pos >= lo) & (pos <= hi)).sum())
        # 1-3 is the helper's own band; 4-6/7-10 subdivide 4-10 and 11-15/16+ subdivide 11+ (identical rule)
        assert abs(row["exact_1_3"] - b3["exact_1_3"]) < 1e-12
        n410 = row["n_exact_4_6"] + row["n_exact_7_10"]
        assert abs((row["exact_4_6"] * row["n_exact_4_6"] + row["exact_7_10"] * row["n_exact_7_10"]) / n410 - b3["exact_4_10"]) < 1e-9
        n11p = row["n_exact_11_15"] + row["n_exact_16p"]
        assert abs((row["exact_11_15"] * row["n_exact_11_15"] + row["exact_16p"] * row["n_exact_16p"]) / n11p - b3["exact_11p"]) < 1e-9
        row["exact_4_10_helper"] = b3["exact_4_10"]
        row["exact_11p_helper"] = b3["exact_11p"]
        rows.append(row)
    return pd.DataFrame(rows)


def check_grid_scores(df: pd.DataFrame, where: str) -> float:
    """Stored grid score must equal grid_utility(grid, driverId) (outcome-free). Returns max abs diff."""
    mx = 0.0
    for _, g in df.groupby("race_id"):
        u = DEC.grid_utility(g["grid"].to_numpy(float), g["driverId"].to_numpy())
        mx = max(mx, float(np.abs(u - g["score"].to_numpy(float)).max()))
    assert mx < 1e-9, f"E0: stored grid score != grid_utility in {where} (max diff {mx})"
    return mx


def load_dev(cfg: dict) -> dict[str, pd.DataFrame]:
    """Dev 2021-23 predictions per model, resolved from leaderboard run_dirs (stored files only)."""
    out, meta = {}, {}
    for model in MODELS:
        s = cfg["blocks"]["dev"]["sources"][model]
        run_id, d = resolve_dev_run(s["leaderboard"], s["label"], s["split"])
        raw = pd.read_parquet(need(d / "predictions.parquet"))
        per = pd.read_csv(need(d / "per_race_metrics.csv"))
        # Stored reference for the overall-exact cross-check. Plan-1 M03's per-race file (and its
        # leaderboard) has no `exact` column, so there the reference is recomputed from the stored
        # predictions as stored (row-order ranks) — which also verifies outcome-free re-ranking did
        # not move the overall rate. Source is recorded per model in metrics.json.
        if "exact" in per:
            stored_exact, stored_src = float(per["exact"].mean()), "per_race_metrics.csv"
        else:
            stored_exact = float(np.mean([
                float((pred_rank(g["score"].to_numpy(float)) == g["pos"].to_numpy(float)).mean())
                for _, g in raw.groupby("race_id")]))
            stored_src = "recomputed_from_stored_predictions (no exact column stored)"
        preds = outcome_free(raw.copy())                 # ties by driverId, never row order
        if model == "grid":
            check_grid_scores(preds, f"dev grid ({run_id})")
        out[model] = preds
        meta[model] = {"run_id": run_id, "run_dir": str(d.relative_to(ROOT)), "label": s["label"],
                       "leaderboard": s["leaderboard"], "stored_exact_mean": stored_exact,
                       "stored_exact_source": stored_src,
                       "n_races": int(preds["race_id"].nunique()),
                       "seasons": sorted(int(x) for x in preds["season"].unique())}
    return out, meta


def load_third_look(cfg: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """2024-26 third look: stored predictions with a `model` column; descriptive only, no decision weight."""
    t = cfg["blocks"]["third_look"]
    preds = pd.read_parquet(need(ROOT / t["predictions"]))
    per = pd.read_csv(need(ROOT / t["per_race_metrics"]))
    out, meta = {}, {}
    for model in MODELS:
        sub = preds[preds["model"] == model].copy()
        if len(sub) == 0:
            raise ValueError(f"E0: third-look model {model!r} missing from {t['predictions']}")
        sub = outcome_free(sub)
        if model == "grid":
            check_grid_scores(sub, "third-look grid")
        out[model] = sub
        pm = per[per["model"] == model]
        meta[model] = {"stored_exact_mean": float(pm["exact"].mean()), "n_races": int(sub["race_id"].nunique()),
                       "seasons": sorted(int(x) for x in sub["season"].unique()),
                       "blocks": sorted(str(x) for x in sub["block"].unique()) if "block" in sub else []}
    meta["_source"] = {"predictions": t["predictions"], "per_race_metrics": t["per_race_metrics"]}
    return out, meta


def pooled_bands(preds: pd.DataFrame) -> dict[str, float]:
    """Entry-level (pooled) five-band rates: every entry weighted equally. Reported alongside per-race means."""
    hit, pos = [], []
    for _, g in preds.groupby("race_id"):
        hit.append(pred_rank(g["score"].to_numpy(float)) == g["pos"].to_numpy(float))
        pos.append(g["pos"].to_numpy(float))
    hit, pos = np.concatenate(hit), np.concatenate(pos)
    return {k: float(hit[(pos >= lo) & (pos <= hi)].mean()) for k, (lo, hi) in BANDS5.items()} | {"overall": float(hit.mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(OUT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_id = f"{stamp}_e0_band_audit"
    outdir = OUT / "results" / run_id
    outdir.mkdir(parents=True, exist_ok=True)

    dev, dev_meta = load_dev(cfg)
    third, third_meta = load_third_look(cfg)

    per_all, table_rows = [], []
    for block_name, block in (("dev", dev), ("third_look", third)):
        for model in MODELS:
            per = per_race_bands(block[model])
            per.insert(0, "block", block_name)
            per.insert(1, "model", model)
            per_all.append(per)
            means = {k: float(per[k].mean()) for k in BANDS5}
            pl = pooled_bands(block[model])
            table_rows.append({"block": block_name, "model": model, "n_races": len(per),
                               **{f"{k}_per_race_mean": v for k, v in means.items()},
                               "exact_overall_per_race_mean": float(per["exact_overall"].mean()),
                               **{f"{k}_pooled": v for k, v in pl.items()}})

    per_race = pd.concat(per_all, ignore_index=True)
    band_table = pd.DataFrame(table_rows)

    # Cross-check: recomputed overall exact must match the stored per-race exact means (plan-4 §1 numbers).
    stored = {"dev": {m: dev_meta[m]["stored_exact_mean"] for m in MODELS},
              "third_look": {m: third_meta[m]["stored_exact_mean"] for m in MODELS}}
    checks = {}
    for _, r in band_table.iterrows():
        diff = abs(r["exact_overall_per_race_mean"] - stored[r["block"]][r["model"]])
        checks[f"{r['block']}:{r['model']}"] = {"recomputed": float(r["exact_overall_per_race_mean"]),
                                                "stored": float(stored[r["block"]][r["model"]]),
                                                "abs_diff": float(diff), "ok": bool(diff < 1e-9)}
    assert all(v["ok"] for v in checks.values()), "E0: recomputed overall exact disagrees with stored per-race metrics"

    gid = git_id()
    snap = {**cfg, "git_commit": gid, "run_id": run_id, "sources_resolved": {"dev": dev_meta, "third_look": third_meta}}
    save_yaml(snap, outdir / "config.yaml")
    per_race.to_csv(outdir / "per_race_metrics.csv", index=False)
    band_table.to_csv(outdir / "band_table.csv", index=False)
    metrics = {"run_id": run_id, "date": stamp[:8], "git_commit": gid,
               "plan_reference": "docs/plans/plan-4.md §3 E0",
               "note": "Measurement only (E0 acceptance: table stored, no model fitted). No paired intervals computed; no improvement claimed. Third look is descriptive, no decision weight.",
               "bands": BANDS5, "models": MODELS,
               "blocks": {b: {m: {"per_race_mean": {k: float(band_table[(band_table.block == b) & (band_table.model == m)][f"{k}_per_race_mean"].iloc[0]) for k in BANDS5},
                                 "overall_per_race_mean": float(band_table[(band_table.block == b) & (band_table.model == m)]["exact_overall_per_race_mean"].iloc[0]),
                                 "pooled": {k: float(band_table[(band_table.block == b) & (band_table.model == m)][f"{k}_pooled"].iloc[0]) for k in list(BANDS5) + ["overall"]},
                                 "n_races": int(band_table[(band_table.block == b) & (band_table.model == m)]["n_races"].iloc[0])}
                             for m in MODELS} for b in ("dev", "third_look")},
               "checks_vs_stored_exact": checks,
               "sources": {"dev": dev_meta, "third_look": third_meta}}
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (outdir / "git_commit.txt").write_text(gid + "\n", encoding="utf-8")

    md = band_table[["block", "model", "n_races"] + [f"{k}_per_race_mean" for k in BANDS5] + ["exact_overall_per_race_mean"]].copy()
    md.columns = ["block", "model", "n_races", "1-3", "4-6", "7-10", "11-15", "16+", "overall"]
    print(f"E0 run_id={run_id} git={gid} out={outdir.relative_to(ROOT)}")
    print("Overall-exact checks vs stored per-race means (must be 0): "
          + ", ".join(f"{k}={v['abs_diff']:.2e}" for k, v in checks.items()))
    print("| block | model | n_races | 1-3 | 4-6 | 7-10 | 11-15 | 16+ | overall |")
    print("|---|---|---|---|---|---|---|---|---|")
    for _, r in md.iterrows():
        print(f"| {r['block']} | {r['model']} | {int(r['n_races'])} | {r['1-3']:.4f} | {r['4-6']:.4f} | "
              f"{r['7-10']:.4f} | {r['11-15']:.4f} | {r['16+']:.4f} | {r['overall']:.4f} |")


if __name__ == "__main__":
    main()
