"""E1 — band-specialised selection (plan 4 §3, E1). Test WITHOUT fitting anything.

    python methodologies/E1_band_select/run.py [--config methodologies/E1_band_select/config.yaml]

Recombines two stored walk-forward predictions on dev 2021-23 (66 races):
  reverse_only  = reverse-likelihood latent_111   (leaderboard label m11_latent_111_reverse)
  latent_111    = forward reference latent_111    (leaderboard label m11_ref_latent_111;
                    scores identical to the plan-1 M03 latent_111 run)

PRIMARY RULE (fixed before scoring, plan-4 §2/§3 — do not tune):
  predicted places 1-3 come from reverse_only's ordering (its top 3 drivers, in its order);
  places 4+ are the REMAINING drivers ordered by latent_111's score.
Controls: the mirrored rule (1-3 latent_111, 4+ reverse_only) and both parents alone.

Ranking is outcome-free throughout: stored scores are passed through
`pitlane.plan3.runutil.outcome_free` (ties by driverId, never row order); the band rule
takes the top-`k` by that ranking with driverId as the final tie-break, and the tail by
the second parent's ranking the same way. The combined score written to
predictions.parquet is `-place`, so `pitlane.plan3.attribution.race_table` reproduces
the combined ordering exactly from the file. Grid order uses
`pitlane.plan3.decode.grid_utility(grid, driverId)` on the `grid` column of the same
stored rows (checked equal to the stored m17_grid_free scores).

Metrics: per-race exact-position rate from `race_table` (which applies
`exact_by_band`), then paired per-race bootstrap gains from `paired_gain`
(10,000 resamples, seed 0) vs grid order, vs reverse_only and vs latent_111.
No new statistics are written here. Nothing is fitted; only stored out-of-sample
scores are recombined. Exploratory, post-hoc: no decision weight (plan-4 §3).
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
from pitlane.plan3 import attribution as A
from pitlane.plan3 import decode as DEC
from pitlane.plan3.runutil import outcome_free

OUT = METHODS / "E1_band_select"
KEY = ["race_id", "driverId"]
PRED_COLS = ["race_id", "season", "round", "driverId", "lineage", "pos", "grid", "classified", "score"]


def git_id() -> str:
    h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=ROOT).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "methodologies/E1_band_select"],
                                     text=True, cwd=ROOT).strip()
    return h + ("+dirty" if dirty else "")


def need(path: Path) -> Path:
    """Fail loudly on a missing stored file instead of substituting anything."""
    if not path.exists():
        raise FileNotFoundError(f"E1: required stored file missing: {path}")
    return path


def resolve_run(leaderboard: str, label: str, split: str) -> tuple[str, Path]:
    """Last (run_id, run_dir) for (label, split), per the E0 source rule."""
    lb = pd.read_csv(need(ROOT / leaderboard))
    sub = lb[(lb["label"] == label) & (lb["split"] == split)]
    if len(sub) == 0:
        raise ValueError(f"E1: no leaderboard row for label={label!r} split={split!r} in {leaderboard}")
    row = sub.iloc[-1]
    return str(row["run_id"]), need(ROOT / str(row["run_dir"]))


def sorted_by_score(g: pd.DataFrame, score: np.ndarray) -> list[str]:
    """Drivers best-first: score desc, driverId asc (outcome-free; never row order)."""
    order = sorted(range(len(g)), key=lambda i: (-float(score[i]), str(g["driverId"].iloc[i])))
    return [str(g["driverId"].iloc[i]) for i in order]


def band_places(top_preds: pd.DataFrame, tail_preds: pd.DataFrame, k: int = 3) -> dict[tuple, int]:
    """Combined predicted places: top-k drivers by `top_preds` score (in that order),
    then the remaining drivers by `tail_preds` score. Both inputs must already be
    outcome-free (`outcome_free`); driverId is the final tie-break either way."""
    tail_score = {(r.race_id, r.driverId): float(r.score) for r in tail_preds.itertuples()}
    places: dict[tuple, int] = {}
    for rid, g in top_preds.groupby("race_id", sort=True):
        drivers = g["driverId"].astype(str).tolist()
        top_order = sorted_by_score(g, g["score"].to_numpy(float))
        head = top_order[:k]
        head_set = set(head)
        tail_scores = np.array([tail_score[(rid, d)] for d in drivers], dtype=float)
        tail_order = [d for d in sorted_by_score(g, tail_scores) if d not in head_set]
        for i, d in enumerate(head + tail_order):
            places[(rid, d)] = i + 1
    return places


def with_places(base: pd.DataFrame, places: dict[tuple, int]) -> pd.DataFrame:
    """Copy of `base` with score = -predicted place (higher = better; unique per race)."""
    out = base.copy()
    out["score"] = [-float(places[(r.race_id, r.driverId)]) for r in out.itertuples()]
    return out


def grid_scores(preds: pd.DataFrame) -> np.ndarray:
    """grid_utility(grid, driverId) per race (pit-lane 0 to the back; ties by driverId)."""
    out = np.empty(len(preds))
    for _, ix in preds.groupby("race_id").indices.items():
        ix = np.asarray(ix)
        out[ix] = DEC.grid_utility(preds["grid"].to_numpy(float)[ix], preds["driverId"].to_numpy()[ix])
    return out


def load_parent(cfg: dict, name: str) -> tuple[pd.DataFrame, dict]:
    s = cfg["parents"][name]
    run_id, d = resolve_run(s["leaderboard"], s["label"], s["split"])
    raw = pd.read_parquet(need(d / "predictions.parquet"))
    per = pd.read_csv(need(d / "per_race_metrics.csv"))
    preds = outcome_free(raw.copy())  # ties by driverId, never row order
    meta = {"run_id": run_id, "run_dir": str(d.relative_to(ROOT)), "label": s["label"],
            "leaderboard": s["leaderboard"],
            "stored_exact_mean": float(per["exact"].mean()) if "exact" in per else None,
            "n_races": int(preds["race_id"].nunique()), "n_entries": int(len(preds)),
            "seasons": sorted(int(x) for x in preds["season"].unique())}
    return preds, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(OUT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    assert cfg["split"] == "dev", "plan 4 E1: dev 2021-23 only"
    k = int(cfg["rule"]["k_top"])
    n_boot, seed = int(cfg["bootstrap"]["n_boot"]), int(cfg["bootstrap"]["seed"])
    metrics = list(cfg["metrics"])

    rev, rev_meta = load_parent(cfg, "reverse_only")
    lat, lat_meta = load_parent(cfg, "latent_111")

    # Alignment: identical (race_id, driverId) sets and identical outcome columns.
    assert set(map(tuple, rev[KEY].to_numpy())) == set(map(tuple, lat[KEY].to_numpy())), \
        "E1: parent (race_id, driverId) sets differ"
    lat_idx = lat.set_index(KEY).loc[rev.set_index(KEY).index].reset_index()
    for c in ("pos", "grid", "season", "round"):
        assert bool((rev[c].to_numpy() == lat_idx[c].to_numpy()).all()), f"E1: parents disagree on {c}"
    assert bool((rev["classified"].astype(bool).to_numpy() == lat_idx["classified"].astype(bool).to_numpy()).all()), \
        "E1: parents disagree on classified"

    # Grid reference: stored m17_grid_free scores must equal grid_utility(grid, driverId).
    gs = cfg["grid_reference"]
    grid_run_id, grid_dir = resolve_run(gs["leaderboard"], gs["label"], gs["split"])
    grid_raw = pd.read_parquet(need(grid_dir / "predictions.parquet"))
    grid_check = float(np.abs(grid_raw["score"].to_numpy(float) - grid_scores(grid_raw)).max())
    assert grid_check < 1e-9, f"E1: stored grid score != grid_utility(grid, driverId) (max diff {grid_check})"
    grid_preds = rev.copy()
    grid_preds["score"] = grid_scores(rev)

    # Variants (all outcome-free). band_* scores are -place, so race_table reproduces them.
    variants: dict[str, pd.DataFrame] = {
        "band_primary": with_places(rev, band_places(rev, lat, k)),
        "band_mirror": with_places(lat, band_places(lat, rev, k)),
        "reverse_only": rev.copy(),
        "latent_111": lat.copy(),
    }
    tables = {name: A.race_table(df) for name, df in variants.items()}
    tables["grid"] = A.race_table(grid_preds)

    # Parents must reproduce their stored per-race exact means under outcome-free ranking.
    checks = {}
    for name, meta in (("reverse_only", rev_meta), ("latent_111", lat_meta)):
        diff = abs(float(tables[name]["exact"].mean()) - meta["stored_exact_mean"])
        checks[name] = {"recomputed": float(tables[name]["exact"].mean()),
                        "stored": meta["stored_exact_mean"], "abs_diff": float(diff), "ok": bool(diff < 1e-9)}
    assert all(v["ok"] for v in checks.values()), "E1: parent exact does not reproduce stored per-race metrics"

    # Paired gains (repo helper only): candidates vs grid / reverse_only / latent_111.
    gain_frames = []
    for cand in ("band_primary", "band_mirror", "reverse_only", "latent_111"):
        for ref in ("grid", "reverse_only", "latent_111"):
            if cand == ref:
                continue
            g = A.paired_gain(tables[ref], tables[cand], metrics=metrics, n_boot=n_boot, seed=seed)
            g.insert(0, "candidate", cand)
            g.insert(1, "reference", ref)
            gain_frames.append(g)
    paired = pd.concat(gain_frames, ignore_index=True)

    means = {name: {m: float(tables[name][m].mean()) for m in metrics} for name in
             ("band_primary", "band_mirror", "reverse_only", "latent_111", "grid")}
    n_races = int(len(tables["band_primary"]))

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_id = f"{stamp}_e1_band_select_dev"
    outdir = OUT / "results" / run_id
    outdir.mkdir(parents=True, exist_ok=True)
    gid = git_id()

    snap = {**cfg, "git_commit": gid, "run_id": run_id,
            "sources_resolved": {"reverse_only": rev_meta, "latent_111": lat_meta,
                                 "grid": {"run_id": grid_run_id, "run_dir": str(grid_dir.relative_to(ROOT)),
                                          "label": gs["label"], "leaderboard": gs["leaderboard"],
                                          "max_abs_diff_vs_grid_utility": grid_check}}}
    save_yaml(snap, outdir / "config.yaml")

    # predictions.parquet: one row per variant per entry (score = -predicted place for band
    # variants; outcome-free stored score for parents), so every variant is re-scorable.
    pred_frames = []
    for name in ("band_primary", "band_mirror", "reverse_only", "latent_111"):
        f = variants[name][PRED_COLS].copy()
        f.insert(0, "variant", name)
        pred_frames.append(f)
    pd.concat(pred_frames, ignore_index=True).to_parquet(outdir / "predictions.parquet", index=False)

    per_frames = []
    for name, t in tables.items():
        f = t.copy()
        f.insert(0, "variant", name)
        per_frames.append(f)
    pd.concat(per_frames, ignore_index=True).to_csv(outdir / "per_race_metrics.csv", index=False)
    paired.to_csv(outdir / "paired_gains.csv", index=False)

    def gain_of(cand: str, ref: str, metric: str = "exact") -> dict:
        r = paired[(paired.candidate == cand) & (paired.reference == ref) & (paired.metric == metric)].iloc[0]
        return {"gain": float(r["gain"]), "lo": float(r["lo"]), "hi": float(r["hi"]),
                "ref_mean": float(r["ref_mean"]), "cand_mean": float(r["cand_mean"]), "n_races": int(r["n"])}

    metrics_json = {
        "run_id": run_id, "date": stamp[:8], "git_commit": gid,
        "plan_reference": "docs/plans/plan-4.md §3 E1",
        "status": "done (dev, post-hoc, no decision weight)",
        "note": ("Exploratory recombination of stored out-of-sample predictions; nothing fitted. "
                 "Rule fixed before scoring (plan-4 §2/§3). Not a finding; carries no decision weight."),
        "rule": cfg["rule"], "k_top": k, "n_races": n_races, "n_entries": int(len(rev)),
        "variants": list(variants),
        "exact_means_per_race": {n: means[n]["exact"] for n in means},
        "band_means_per_race": {n: {m: means[n][m] for m in ("exact_1_3", "exact_4_10", "exact_11p")} for n in means},
        "paired_gains_exact": {
            f"{c}_vs_{r}": gain_of(c, r) for c in ("band_primary", "band_mirror", "reverse_only", "latent_111")
            for r in ("grid", "reverse_only", "latent_111") if c != r},
        "parent_reproduction_checks": checks,
        "grid_max_abs_diff_vs_grid_utility": grid_check,
        "sources": {"reverse_only": rev_meta, "latent_111": lat_meta,
                    "grid": {"run_id": grid_run_id, "run_dir": str(grid_dir.relative_to(ROOT))}},
        "bootstrap": {"n_boot": n_boot, "seed": seed, "helper": "pitlane.plan3.attribution.paired_gain"},
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    (outdir / "git_commit.txt").write_text(gid + "\n", encoding="utf-8")

    print(f"E1 run_id={run_id} git={gid} out={outdir.relative_to(ROOT)} races={n_races} entries={len(rev)}")
    print("Parent reproduction (recomputed - stored exact): "
          + ", ".join(f"{n}={v['abs_diff']:.2e}" for n, v in checks.items())
          + f"; grid max|stored-grid_utility|={grid_check:.2e}")
    hdr = f"{'variant':<16} {'exact':>8} {'1-3':>8} {'4-10':>8} {'11+':>8}"
    print(hdr)
    for n in ("band_primary", "band_mirror", "reverse_only", "latent_111", "grid"):
        print(f"{n:<16} {means[n]['exact']:>8.4f} {means[n]['exact_1_3']:>8.4f} "
              f"{means[n]['exact_4_10']:>8.4f} {means[n]['exact_11p']:>8.4f}")
    print("\nPaired exact gains (positive = candidate better; 95% bootstrap CI, 10k, seed 0):")
    pd.set_option("display.width", 200)
    print(paired[paired["metric"] == "exact"]
          [["candidate", "reference", "ref_mean", "cand_mean", "gain", "lo", "hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
