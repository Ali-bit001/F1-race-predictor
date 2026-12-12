"""E7 — constructor-strength challenger: hierarchical prior on the seasonal car effects.

Hypothesis (A7 §10): the likelihood under-states persistent constructor differences because each
`b[lineage, season]` is learned from one season and shrunk toward zero / the previous season only. This
runner adds ONE penalty — shrink `b[l,s]` toward its lineage's cross-season mean — and evaluates it
walk-forward on dev, fitted on **classified finishers only**.

Control arms:
  plain   = the frozen plan-1 cell 111 (must reproduce the stored dev numbers)
  fin     = plain + finishers_only (the M11 switch, already known null)
  chall   = fin + lam_p, for the fixed grid in config.yaml

No champion change, no holdout, no decoder change.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pitlane.config import ROOT, load_yaml, save_yaml
from pitlane.evaluation.harness import _git_hash, walk_forward
from pitlane.evaluation.metrics import pred_rank
from pitlane.models.registry import build_model
from pitlane.pipeline import load_entries
from pitlane.plan3 import attribution as A
from pitlane.plan3 import runutil as U

MDIR = Path(__file__).resolve().parent
RES = MDIR / "results"
POINT = ["spearman", "mae", "exact", "win_hit", "exact_1_3", "exact_4_10", "exact_11p"]


def log(m: str) -> None:
    print(m, flush=True)


def extra(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in U.outcome_free(preds, "driverId").groupby("race_id", sort=True):
        pos, rk = g["pos"].to_numpy(float), pred_rank(g["score"].to_numpy(float))
        cls = g["classified"].to_numpy(bool)
        rows.append(dict(race_id=rid,
                         top3_exact=float(np.array_equal(np.where(rk <= 3)[0], np.where(pos <= 3)[0])),
                         exact_fin=float((rk == pos)[cls].mean()) if cls.any() else np.nan,
                         mae_back=float(np.abs(rk - pos)[pos >= 11].mean()) if (pos >= 11).any() else np.nan,
                         exact_back=float((rk == pos)[pos >= 11].mean()) if (pos >= 11).any() else np.nan))
    return pd.DataFrame(rows)


def table(preds: pd.DataFrame) -> pd.DataFrame:
    return A.race_table(U.outcome_free(preds, "driverId")).merge(extra(preds), on="race_id")


def gains(ref: pd.DataFrame, cands: dict[str, pd.DataFrame], n_boot: int, seed: int) -> pd.DataFrame:
    known = [k for k in POINT if k in A.HIGHER_BETTER]
    out = []
    for name, t in cands.items():
        g = A.paired_gain(ref, t, known, n_boot=n_boot, seed=seed)
        extra_metrics = {"win_hit": True, "top3_exact": True, "mae_fin": False, "exact_fin": True,
                         "mae_back": False, "exact_back": True}
        m = ref.merge(t, on="race_id", suffixes=("_r", "_c"))
        for k, higher in extra_metrics.items():
            if f"{k}_r" not in m:
                continue
            a, b = m[f"{k}_r"].to_numpy(float), m[f"{k}_c"].to_numpy(float)
            ok = ~(np.isnan(a) | np.isnan(b))
            if ok.sum() < 3:
                continue
            d = (b - a)[ok] if higher else (a - b)[ok]
            rng = np.random.default_rng([seed, 1234 + hash(k) % 1000])
            means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            g = pd.concat([g, pd.DataFrame([dict(metric=k, gain=float(d.mean()), lo=float(lo), hi=float(hi),
                                                 n=int(len(d)), ref_mean=float(a[ok].mean()),
                                                 cand_mean=float(b[ok].mean()))])], ignore_index=True)
        out.append(g.assign(variant=name))
    return pd.concat(out, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(MDIR / "config.yaml"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    pd.set_option("display.width", 240, "display.max_columns", 40)
    mx = cfg["max_scored_race_id"]
    entries = load_entries()
    entries = entries[entries["race_id"] <= mx].reset_index(drop=True)
    assert entries["race_id"].max() <= mx and entries["season"].max() <= 2023

    run_id = f"{datetime.now():%Y%m%d-%H%M}_e7_constructor_dev"
    out = RES / run_id
    out.mkdir(parents=True, exist_ok=True)
    log(f"E7 run_id={run_id} git={_git_hash()} entries={len(entries)} races={entries.race_id.nunique()}")

    fz = load_yaml(ROOT / cfg["sources"]["frozen"])
    base = dict(fz["M03"]["111"])
    base.setdefault("kind", "latent")
    base.setdefault("cell", "111")
    variants = {"plain": dict(base), "fin": dict(base, finishers_only=True)}
    for lp in cfg["lam_p"]:
        variants[f"chall_p{lp}"] = dict(base, finishers_only=True, lam_p=float(lp))

    tabs, preds = {}, {}
    for name, c in variants.items():
        p, per = walk_forward(entries, build_model(c, entries), "dev", refit_every=1)
        tabs[name] = table(p)
        preds[name] = p
        log(f"  {name:<12} exact={tabs[name]['exact'].mean():.4f} mae={tabs[name]['mae'].mean():.4f} "
            f"rho={tabs[name]['spearman'].mean():.4f}")

    # stored references
    refs = {}
    for name, path in cfg["sources"]["refs"].items():
        d = pd.read_parquet(ROOT / path)
        d = d[d["race_id"] <= mx]
        refs[name] = table(d)
    champ = refs["final"]

    # plain must reproduce the stored plan-1 dev numbers
    rep = float(np.max(np.abs(tabs["plain"]["exact"] - refs["latent_111"]["exact"])))
    log(f"\nreproduction check plain vs stored latent_111 per-race exact: max |diff| = {rep:.2e}")

    all_c = {k: v for k, v in tabs.items()}
    g = gains(champ, all_c, cfg["n_boot"], cfg["seed"])
    log("\nGAINS VS CHAMPION (positive = better)")
    log(g[g["metric"].isin(["exact", "mae", "spearman", "win_hit", "mae_back", "exact_back"])]
        .pivot_table(index="variant", columns="metric", values="gain").round(4).to_string())

    # pairwise: challenger vs its own control (the honest contrast)
    g_ctrl = gains(tabs["fin"], {k: v for k, v in tabs.items() if k.startswith("chall")}, cfg["n_boot"], cfg["seed"])
    log("\nGAINS VS finishers-only CONTROL (isolates lam_p)")
    log(g_ctrl[g_ctrl["metric"].isin(["exact", "mae", "spearman"])]
        .pivot_table(index="variant", columns="metric", values="gain").round(4).to_string())

    season = {k: t.groupby("season")[["exact", "mae", "spearman"]].mean().round(4).to_dict() for k, t in tabs.items()}
    robust = {}
    best = g[g["metric"] == "exact"].sort_values("gain", ascending=False).iloc[0]["variant"]
    m = champ.merge(tabs[best], on="race_id", suffixes=("_b", "_c"))
    d = m["exact_c"] - m["exact_b"]
    robust = dict(best=best, gain=float(d.mean()), n=int(len(d)),
                  drop_two=float(d.drop(d.abs().nlargest(2).index).mean()),
                  per_season={int(s): float(d[m["season_b"] == s].mean()) for s in sorted(m["season_b"].unique())})

    save_yaml(dict(cfg, variants={k: {kk: vv for kk, vv in v.items() if kk in ("kind", "cell", "finishers_only", "lam_p")}
                                  for k, v in variants.items()}, git_commit=_git_hash()),
              out / "config.yaml")
    (out / "metrics.json").write_text(json.dumps(dict(
        run_id=run_id, git=_git_hash(), reproduction_max_abs_diff=rep,
        means={k: {m_: float(t[m_].mean()) for m_ in ["exact", "mae", "spearman", "win_hit", "mae_fin", "mae_back"]}
               for k, t in {**tabs, **refs}.items()},
        season=season, robustness=robust), indent=2, default=str), encoding="utf-8")
    g.to_csv(out / "paired_gains.csv", index=False)
    g_ctrl.to_csv(out / "paired_gains_vs_control.csv", index=False)
    pd.concat([t.assign(variant=k) for k, t in tabs.items()], ignore_index=True).to_csv(out / "per_race_metrics.csv", index=False)
    pd.concat([p.assign(variant=k) for k, p in preds.items()], ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    (out / "git_commit.txt").write_text(_git_hash() + "\n", encoding="utf-8")
    log(f"\nwrote {out}\nrobustness: {robust}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
