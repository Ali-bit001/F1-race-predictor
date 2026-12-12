"""E4 — retirement-aware prediction (post-hoc on stored champion predictions; dev only).

Phase A is reported in results/plan4/E4_REPORT.md. This runner does Phase B (hazard) and Phase C
(classification-aware ordering) and evaluates both against the unchanged champion.

Coherence: a retirement probability is not a position. The decoder computes
    E[place] = (1-p)*E[place | finisher] + p*E[place | retirement]
and orders by it, so the output is always a permutation of all entries.
"""
from __future__ import annotations

import argparse
import json
import warnings
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn 1.10 C= deprecation notice only

from pitlane.config import ROOT, load_yaml, save_yaml
from pitlane.evaluation.harness import _git_hash
from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import attribution as A
from pitlane.plan3 import decode as DEC
from pitlane.plan3 import runutil as U

MDIR = Path(__file__).resolve().parent
RES = MDIR / "results"
POINT = ["spearman", "mae", "exact", "win_hit", "exact_1_3", "exact_4_10", "exact_11p"]
FINISHED = ("Finished", "Lapped")


def log(m: str) -> None:
    print(m, flush=True)


def is_finish_status(s: pd.Series) -> pd.Series:
    t = s.astype(str)
    return t.str.startswith(FINISHED) | t.str.match(r"^\+\d+ Laps?$")


def extra(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in U.outcome_free(preds, "driverId").groupby("race_id", sort=True):
        pos, rk = g["pos"].to_numpy(float), pred_rank(g["score"].to_numpy(float))
        cls = g["classified"].to_numpy(bool)
        old = np.abs(rk - pos)
        rows.append(dict(race_id=rid,
                         top3_exact=float(np.array_equal(np.where(rk <= 3)[0], np.where(pos <= 3)[0])),
                         exact_fin=float((rk == pos)[cls].mean()) if cls.any() else np.nan,
                         mae_ret=float(old[~cls].mean()) if (~cls).any() else np.nan))
    return pd.DataFrame(rows)


def table(preds: pd.DataFrame) -> pd.DataFrame:
    return A.race_table(U.outcome_free(preds, "driverId")).merge(extra(preds), on="race_id")


def local_gain(ref: pd.DataFrame, cand: pd.DataFrame, weights: dict[str, bool],
               n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    m = ref.merge(cand, on="race_id", suffixes=("_r", "_c"))
    out = []
    for k, higher in weights.items():
        if f"{k}_r" not in m:
            continue
        a, b = m[f"{k}_r"].to_numpy(float), m[f"{k}_c"].to_numpy(float)
        ok = ~(np.isnan(a) | np.isnan(b))
        if ok.sum() < 3:
            continue
        d = (b - a)[ok] if higher else (a - b)[ok]
        rng = np.random.default_rng([seed, zlib.crc32(k.encode())])
        means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        out.append(dict(metric=k, gain=float(d.mean()), lo=float(lo), hi=float(hi), n=int(len(d)),
                        ref_mean=float(a[ok].mean()), cand_mean=float(b[ok].mean())))
    return pd.DataFrame(out)


def gains(ref: pd.DataFrame, cands: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = []
    for name, t in cands.items():
        g = pd.concat([A.paired_gain(ref, t, [k for k in POINT if k in A.HIGHER_BETTER]),
                       local_gain(ref, t, {"win_hit": True, "top3_exact": True, "mae_fin": False,
                                           "exact_fin": True, "mae_ret": False})], ignore_index=True)
        out.append(g.assign(variant=name))
    return pd.concat(out, ignore_index=True)


def hazard_scores(feat: pd.DataFrame, cols: list[str], target: str, c_grid: list[float]) -> tuple[pd.Series, float, list[dict]]:
    """Walk-forward logistic: for each dev race, fit on strictly earlier races."""
    X = feat[cols].fillna(0.0).to_numpy(float)
    y = feat[target].to_numpy(float)
    race = feat["race_id"].to_numpy()
    p = np.full(len(feat), np.nan)
    tuning = []
    for C in c_grid:
        scores, losses = [], []
        for r in sorted(set(race)):
            tr, te = (race < r), (race == r)
            if tr.sum() < 50 or y[tr].sum() < 5:
                continue
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=C, max_iter=500).fit(sc.transform(X[tr]), y[tr])
            q = m.predict_proba(sc.transform(X[te]))[:, 1]
            yy = y[te]
            eps = 1e-6
            losses.append(float(-(yy * np.log(q + eps) + (1 - yy) * np.log(1 - q + eps)).mean()))
            scores.append((te, q))
        tuning.append(dict(C=C, logloss=float(np.mean(losses)) if losses else np.nan))
    best = min(tuning, key=lambda d: d["logloss"])
    for r in sorted(set(race)):
        tr, te = (race < r), (race == r)
        if tr.sum() < 50 or y[tr].sum() < 5:
            p[te] = float(y[tr].mean()) if tr.sum() else 0.12   # expanding prior; the first race has none
            continue
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=best["C"], max_iter=500).fit(sc.transform(X[tr]), y[tr])
        p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return pd.Series(p, index=feat.index), float(best["C"]), tuning


def hazard_report(y: np.ndarray, p: np.ndarray) -> dict:
    eps = 1e-6
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    cal = pd.DataFrame({"q": dec, "p": p, "y": y}).groupby("q").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                logloss=float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()),
                calibration=cal.reset_index().to_dict("records"))


def expected_place(u: pd.Series, p: pd.Series) -> pd.Series:
    """E[place] = (1-p) E[place|fin] + p E[place|ret], both bounded to [1, n].

    Finisher slots are the n_fin slots the race is expected to fill; a finisher's place is its rank
    scaled into them, so a car predicted 3rd but likely to retire does not consume slot 3. Retirees are
    ranked by p inside the remaining slots. With p = 0 the map is a monotone rescaling of the rank, so
    the champion order is preserved exactly.
    """
    u = np.asarray(u, float)
    p = np.asarray(p, float)
    n = len(u)
    n_fin = float(np.round((1.0 - p).sum()))
    n_fin = float(min(max(n_fin, 1.0), n))
    fin_rank = pred_rank(u) * (n_fin / n)              # 1..n -> 1..n_fin, monotone
    r = pred_rank(-p)                                  # 1 = most likely to retire
    e_ret = n_fin + (r / n) * (n - n_fin)              # retiree slots, n_fin..n
    return pd.Series((1.0 - p) * fin_rank + p * e_ret, index=pd.RangeIndex(n))


def decode(preds: pd.DataFrame, p: pd.Series, lam: float | None = None) -> pd.DataFrame:
    """`lam` given -> C0 adjusted-rank decoder; else the deterministic expected-place decoder."""
    out = []
    for rid, g in preds.groupby("race_id", sort=False):
        gg = g.copy()
        pp = p.loc[gg.index].to_numpy(float)
        if lam is not None:
            util = -(pred_rank(gg["score"].to_numpy(float)) + lam * pp)
        else:
            util = -expected_place(gg["score"], pd.Series(pp, index=pd.RangeIndex(len(gg)))).to_numpy()
        gg["score"] = DEC.break_ties(util, gg["driverId"].to_numpy())
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(MDIR / "config.yaml"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    pd.set_option("display.width", 240, "display.max_columns", 40)
    mx = cfg["max_scored_race_id"]

    champ = pd.read_parquet(ROOT / cfg["sources"]["champion"])
    # the rebuilt feature table also holds the new 2026 races; dev is all this work package may read
    feat = pd.read_parquet(ROOT / cfg["sources"]["features"])
    feat = feat[feat["race_id"] <= mx].reset_index(drop=True)
    m07 = pd.read_parquet(ROOT / cfg["sources"]["m07_dev"])
    m07 = m07[m07["race_id"] <= mx]
    assert champ["race_id"].max() <= mx, "holdout or test race read"
    assert feat["season"].max() <= 2023 and m07["race_id"].max() <= mx
    champ = champ.reset_index(drop=True)
    # entries holds one extra dev row the champion does not score (no derived finishing order); align on keys
    feat = champ[["race_id", "driverId"]].merge(feat, on=["race_id", "driverId"], how="left")
    assert len(feat) == len(champ), (len(feat), len(champ))
    assert feat["season"].notna().all(), "feature row missing for a scored entry"
    base_tab = table(champ)
    run_id = f"{datetime.now():%Y%m%d-%H%M}_e4_retirement_dev"
    out = RES / run_id
    out.mkdir(parents=True, exist_ok=True)
    log(f"E4 run_id={run_id} git={_git_hash()}")
    log(f"champion dev: races={len(base_tab)} exact={base_tab['exact'].mean():.4f} "
        f"mae={base_tab['mae'].mean():.4f} rho={base_tab['spearman'].mean():.4f}")

    # ---------------- Phase A: label audit
    f = feat[feat["race_id"].isin(champ["race_id"].unique())].reset_index(drop=True)
    fin = is_finish_status(f["status"])
    ret_official = (~f["classified"].astype(bool)) | (f["classified"].astype(bool) & ~fin)
    f["L1"] = (~f["classified"].astype(bool)).astype(int)
    f["L2"] = ret_official.astype(int)
    audit = dict(entries=int(len(f)), dnf_L1=int(f["L1"].sum()), dnf_L1_share=float(f["L1"].mean()),
                 retired_L2=int(f["L2"].sum()), retired_L2_share=float(f["L2"].mean()),
                 classified_but_retired=int((f["classified"].astype(bool) & ~fin).sum()),
                 share_of_entries=float((f["classified"].astype(bool) & ~fin).mean()),
                 label_disagreement=int((f["L1"] != f["L2"]).sum()))
    log(f"\nPHASE A label audit: L1 (dnf=~classified) {audit['dnf_L1']} ({audit['dnf_L1_share']:.3%}), "
        f"L2 (official retirement) {audit['retired_L2']} ({audit['retired_L2_share']:.3%}), "
        f"classified-but-retired {audit['classified_but_retired']} ({audit['share_of_entries']:.2%} of entries)")

    # ---------------- Phase B: hazard
    cols = cfg["hazard"]["features"]
    report: dict = {"audit": audit, "hazard": {}}
    probs: dict[str, pd.Series] = {}
    m07i = m07.set_index(["race_id", "driverId"])
    key = list(zip(champ["race_id"], champ["driverId"]))
    probs["H_A_stored"] = pd.Series([m07i.loc[k, "p_dnf"] for k in key], index=champ.index)
    for label in ("L1", "L2"):
        p, C, tuning = hazard_scores(f, cols, label, cfg["hazard"]["c_grid"])
        probs[f"H_B_{label}"] = pd.Series(p.to_numpy(), index=champ.index)
        yy = f[label].to_numpy(float)
        report["hazard"][f"H_B_{label}"] = dict(C=C, **hazard_report(yy, p.to_numpy()))
        report["hazard"][f"H_A_stored_{label}"] = hazard_report(yy, probs["H_A_stored"].to_numpy(float))
        log(f"  hazard {label}: AUC B={report['hazard'][f'H_B_{label}']['auc']:.3f} "
            f"A={report['hazard'][f'H_A_stored_{label}']['auc']:.3f} (C={C})")

    # ---------------- Phase C: decoders
    cands: dict[str, pd.DataFrame] = {}
    decoded: dict[str, pd.DataFrame] = {}
    best_lam = {}
    for lam in cfg["decoders"]["c0_lambda"]:
        d = decode(champ, probs["H_A_stored"], lam=lam)
        t = table(d)
        cands[f"C0_lam{lam}"], decoded[f"C0_lam{lam}"] = t, d
        best_lam[lam] = float(t["exact"].mean())
    lam_best = max(best_lam, key=best_lam.get)
    log(f"\nPHASE C C0 lambda grid exact: " + ", ".join(f"{k}={v:.4f}" for k, v in best_lam.items()))
    keep = f"C0_lam{lam_best}"
    cands, decoded = {keep: cands[keep]}, {keep: decoded[keep]}
    for name in ("H_A_stored", "H_B_L1", "H_B_L2"):
        lab = f"C1_{name}" if name == "H_A_stored" else f"C2_{name}"
        d = decode(champ, probs[name])
        cands[lab], decoded[lab] = table(d), d

    g = gains(base_tab, cands)
    log("\nGAINS VS CHAMPION (positive = better; exact/MAE/rho/winner)")
    log(g[g["metric"].isin(["exact", "mae", "spearman", "win_hit", "mae_fin", "mae_ret"])]
        .pivot_table(index="variant", columns="metric", values="gain").round(4).to_string())

    season = {k: t.groupby("season")[["exact", "mae", "spearman"]].mean().round(4).to_dict()
              for k, t in {"champion": base_tab, **cands}.items()}
    robust = {}
    for metric, higher in (("exact", True), ("mae", False)):
        cand_rows = g[g["metric"] == metric].sort_values("gain", ascending=False)   # best candidate
        if not len(cand_rows):
            continue
        v = cand_rows.iloc[0]["variant"]
        m = base_tab.merge(cands[v], on="race_id", suffixes=("_b", "_c"))
        d = (m[f"{metric}_c"] - m[f"{metric}_b"]) if higher else (m[f"{metric}_b"] - m[f"{metric}_c"])
        robust[metric] = dict(variant=v, gain=float(d.mean()), n=int(len(d)),
                              drop_two=float(d.drop(d.abs().nlargest(2).index).mean()))

    save_yaml(cfg, out / "config.yaml")
    (out / "metrics.json").write_text(json.dumps(dict(run_id=run_id, git=_git_hash(), **report,
        champion={k: float(base_tab[k].mean()) for k in ["exact", "mae", "spearman", "win_hit"]},
        candidates={k: {m: float(t[m].mean()) for m in ["exact", "mae", "spearman", "win_hit"]} for k, t in cands.items()},
        season=season, robustness=robust), indent=2, default=str), encoding="utf-8")
    g.to_csv(out / "paired_gains.csv", index=False)
    pd.concat([t.assign(variant=k) for k, t in {"champion": base_tab, **cands}.items()], ignore_index=True).to_csv(out / "per_race_metrics.csv", index=False)
    pd.concat([champ.assign(variant="champion"),
               *[d.assign(variant=k) for k, d in decoded.items()]], ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame({"race_id": champ["race_id"], "driverId": champ["driverId"],
                  **{k: v for k, v in probs.items()}}).assign(
        L1=f.set_index(["race_id", "driverId"]).loc[key, "L1"].to_numpy(),
        L2=f.set_index(["race_id", "driverId"]).loc[key, "L2"].to_numpy()
    ).to_csv(out / "retirement_probabilities.csv", index=False)
    (out / "git_commit.txt").write_text(_git_hash() + "\n", encoding="utf-8")
    log(f"\nwrote {out}\nrobustness: {robust}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
