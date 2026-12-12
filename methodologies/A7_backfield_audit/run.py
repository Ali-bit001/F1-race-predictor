"""A7 — back-field prediction error decomposition. Diagnostic only: reads stored predictions, writes tables.

No model is fitted, no feature is added, no decoder changed, nothing outside this folder is written.
Protocol: C:\\Users\\LENOX\\.commandcode\\plans\\backfield-error-decomposition.md
"""
from __future__ import annotations

import argparse
import json
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pitlane.config import ROOT, load_yaml, save_yaml
from pitlane.evaluation.harness import _git_hash
from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import attribution as A
from pitlane.plan3 import runutil as U

MDIR = Path(__file__).resolve().parent
RES = MDIR / "results"
BANDS3 = {"1_3": (1, 3), "4_10": (4, 10), "11p": (11, 99)}
BANDS5 = {"1_3": (1, 3), "4_6": (4, 6), "7_10": (7, 10), "11_15": (11, 15), "16p": (16, 99)}
N_BOOT = 2000
SEED = 0


def log(m: str) -> None:
    print(m, flush=True)


def load(cfg: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    mx = cfg["max_scored_race_id"]
    champ = pd.read_parquet(ROOT / cfg["sources"]["champion"])
    ent = pd.read_parquet(ROOT / cfg["sources"]["entries"])
    ent = ent[ent["race_id"] <= mx]
    for d in (champ, ent):
        assert d["race_id"].max() <= mx
    champ = champ.reset_index(drop=True)
    base = U.outcome_free(champ, "driverId")
    base["pred"] = np.concatenate([pred_rank(g["score"].to_numpy(float)) for _, g in base.groupby("race_id", sort=False)])
    cols = ["race_id", "driverId", "circuitId", "raceName", "quali_pos", "quali_norm", "q1_gap",
            "circuit_type", "circuit_type", "dnf", "status", "n"]
    ent2 = ent[[c for c in dict.fromkeys(cols) if c in ent.columns]]
    df = base.merge(ent2, on=["race_id", "driverId"], how="left", suffixes=("", "_e"))
    assert len(df) == len(base)
    df["season"] = df["season"].astype(int)
    df["err"] = df["pred"] - df["pos"]
    df["abserr"] = df["err"].abs()
    df["fin"] = df["classified"].astype(bool)
    df["band"] = np.select([df["pos"].between(1, 3), df["pos"].between(4, 10)], ["1_3", "4_10"], "11p")
    df["back"] = df["pos"] >= 11
    df["mid"] = df["pos"].between(4, 10)
    others = {}
    for k, src in cfg["sources"]["baselines"].items():
        p = pd.read_parquet(ROOT / src)
        p = p[p["race_id"] <= mx]
        q = U.outcome_free(p, "driverId")
        q["pred"] = np.concatenate([pred_rank(g["score"].to_numpy(float)) for _, g in q.groupby("race_id", sort=False)])
        others[k] = q.merge(df[["race_id", "driverId", "fin", "band", "back", "mid", "season"]],
                            on=["race_id", "driverId"], how="inner")
        others[k]["err"] = others[k]["pred"] - others[k]["pos"]
        others[k]["abserr"] = others[k]["err"].abs()
    return df, others


def _race_sums(df: pd.DataFrame) -> np.ndarray:
    """Per-race sufficient statistics for the mean error: (sum_err, n)."""
    s = df.groupby("race_id")["err"].agg(s="sum", n="size")
    return np.column_stack([s["s"].to_numpy(float), s["n"].to_numpy(float)])


def race_boot_stat(df: pd.DataFrame, fn=None, n_boot: int = N_BOOT, seed: int = SEED):
    """Cluster bootstrap over races using per-race sums (mean error). Returns (estimate, lo, hi)."""
    st = _race_sums(df)
    est = float(st[:, 0].sum() / st[:, 1].sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(st), size=(n_boot, len(st)))
    vals = st[idx, 0].sum(1) / st[idx, 1].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def p_boot(df: pd.DataFrame, fn=None, n_boot: int = N_BOOT, seed: int = SEED) -> float:
    st = _race_sums(df)
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, len(st), size=(n_boot, len(st)))
    vals = st[idx, 0].sum(1) / st[idx, 1].sum(1)
    ph = float(np.mean(vals >= 0))
    return float(2 * min(ph, 1 - ph))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, prev = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k], prev = adj, adj
    return out


def decompose(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """SSE = between-group (n·bias²) + within-group (n·var); shares are descriptive."""
    sse = float((df["err"] ** 2).sum())
    g = df.groupby(by)["err"].agg(n="size", bias="mean", var="var")
    g["var"] = g["var"].fillna(0.0)
    g["between"] = g["n"] * g["bias"] ** 2
    g["within"] = g["n"] * g["var"]
    g["sse_share"] = (g["between"] + g["within"]) / sse
    g["between_share"] = g["between"] / sse
    g["mae"] = df.groupby(by)["abserr"].mean()
    g["exact"] = df.groupby(by).apply(lambda d: float((d["err"] == 0).mean()), include_groups=False)
    g = g.rename(columns={"n": "g_n", "bias": "g_bias", "var": "g_var", "mae": "g_mae", "exact": "g_exact"})
    return g.reset_index()


def compression_slope(df: pd.DataFrame, pred_col: str = "pred") -> tuple[float, float, float]:
    """Slope of actual on predicted, within race (demeaned); cluster bootstrap on per-race Sxy/Sxx."""
    rows = []
    for _, g in df.groupby("race_id"):
        x = g[pred_col].to_numpy(float)
        y = g["pos"].to_numpy(float)
        x = x - x.mean()
        y = y - y.mean()
        rows.append((float((x * y).sum()), float((x * x).sum())))
    st = np.asarray(rows)
    slope = float(st[:, 0].sum() / st[:, 1].sum())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(st), size=(N_BOOT, len(st)))
    vals = st[idx, 0].sum(1) / st[idx, 1].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return slope, float(lo), float(hi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(MDIR / "config.yaml"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    pd.set_option("display.width", 240, "display.max_columns", 40)
    df, others = load(cfg)
    run_id = f"{datetime.now():%Y%m%d-%H%M}_a7_backfield_dev"
    out = RES / run_id
    out.mkdir(parents=True, exist_ok=True)
    log(f"A7 run_id={run_id} git={_git_hash()}")
    log(f"entries={len(df)} races={df['race_id'].nunique()} finishers={int(df['fin'].sum())} "
        f"retired={int((~df['fin']).sum())}")
    log(f"champion: exact={float((df['err'] == 0).mean()):.4f} mae={float(df['abserr'].mean()):.4f}")

    fin = df[df["fin"]].copy()
    ret = df[~df["fin"]].copy()
    summary: dict = {
        "n_entries": int(len(df)), "n_races": int(df["race_id"].nunique()),
        "n_finishers": int(len(fin)), "n_retired": int(len(ret)),
        "mae_all": float(df["abserr"].mean()), "mae_fin": float(fin["abserr"].mean()),
        "mae_ret": float(ret["abserr"].mean()) if len(ret) else None,
        "sse_share_back": float((df[df["back"]]["err"] ** 2).sum() / (df["err"] ** 2).sum()),
        "sse_share_mid": float((df[df["mid"]]["err"] ** 2).sum() / (df["err"] ** 2).sum()),
        "sse_share_front": float((df[df["pos"] <= 3]["err"] ** 2).sum() / (df["err"] ** 2).sum()),
    }

    # ---------------- constructor (lineage), with controls
    log("\nCONSTRUCTOR decomposition (finishers only unless stated)")
    cons = decompose(fin, "lineage")
    cons = cons.sort_values("sse_share", ascending=False)
    cons_rows = []
    for lin, g in fin.groupby("lineage"):
        est, lo, hi = race_boot_stat(g, lambda d: float(d["err"].mean()))
        p = p_boot(g, lambda d: float(d["err"].mean()))
        r = ret[ret["lineage"] == lin]
        gg = fin[fin["lineage"] == lin]
        # teammate-relative: residual minus the other car's residual in the same race/lineage
        tm = []
        for rid, q in gg.groupby("race_id"):
            if len(q) == 2:
                tm += list(q["err"].to_numpy(float) - q["err"].to_numpy(float).mean() * 0)  # placeholder
        cons_rows.append(dict(lineage=lin, n=int(len(g)), bias=est, lo=lo, hi=hi, p=p,
                              mae=float(g["abserr"].mean()), exact=float((g["err"] == 0).mean()),
                              median=float(g["err"].median()), var=float(g["err"].var()),
                              bias_2021=float(g[g["season"] == 2021]["err"].mean()) if (g["season"] == 2021).any() else np.nan,
                              bias_2022=float(g[g["season"] == 2022]["err"].mean()) if (g["season"] == 2022).any() else np.nan,
                              bias_2023=float(g[g["season"] == 2023]["err"].mean()) if (g["season"] == 2023).any() else np.nan,
                              bias_all_rows=float(df[df["lineage"] == lin]["err"].mean()),
                              n_retired=int(len(r)), mae_retired=float(r["abserr"].mean()) if len(r) else np.nan))
    cons_tab = pd.DataFrame(cons_rows)
    adj = holm(dict(zip(cons_tab["lineage"], cons_tab["p"])))
    cons_tab["p_holm"] = cons_tab["lineage"].map(adj)
    cons_tab = cons_tab.merge(cons, on="lineage", how="left")
    log(cons_tab.sort_values("bias").round(3).to_string(index=False))

    # persistence
    wide = cons_tab[["lineage", "bias_2021", "bias_2022", "bias_2023"]].set_index("lineage").dropna()
    pers = {}
    for x, y in (("bias_2021", "bias_2022"), ("bias_2022", "bias_2023"), ("bias_2021", "bias_2023")):
        pers[f"{x}_vs_{y}"] = float(wide[x].corr(wide[y], method="spearman")) if len(wide) > 3 else np.nan
    summary["constructors"] = cons_tab.to_dict("records")
    summary["persistence_spearman"] = pers

    # qualifying control: within the model's predicted band, order by qualifying / grid
    def hybrid_mae(kind: str) -> float:
        parts = []
        for rid, g in df.groupby("race_id"):
            gg = g.copy()
            # band from the model's predicted place (numeric rank: 0/1/2 — never sort band labels)
            gg["band_rank"] = np.select([gg["pred"].between(1, 3), gg["pred"].between(4, 10)], [0, 1], 2)
            key = {"model": "score", "quali": "quali_pos", "grid": "grid"}[kind]
            asc = [True, False] if key == "score" else [True, True]
            gg = gg.sort_values(["band_rank", key], ascending=asc)
            gg["place"] = np.arange(1, len(gg) + 1)
            parts.append(gg)
        h = pd.concat(parts, ignore_index=True)
        return float((h["place"] - h["pos"]).abs().mean())
    quals = {k: hybrid_mae(k) for k in ("model", "quali", "grid")}
    log(f"\nQUALIFYING control (band from model, order within band): MAE " +
        ", ".join(f"{k}={v:.3f}" for k, v in quals.items()))
    summary["within_band_mae"] = quals

    # ---------------- bands
    band_rows = []
    for name, (lo, hi) in BANDS5.items():
        b = fin[fin["pos"].between(lo, hi)]
        if not len(b):
            continue
        est, cl, ch = race_boot_stat(b, lambda d: float(d["err"].mean()))
        band_rows.append(dict(band=name, n=int(len(b)), mae=float(b["abserr"].mean()),
                              bias=est, lo=cl, hi=ch, exact=float((b["err"] == 0).mean())))
    bands = pd.DataFrame(band_rows)
    log("\nPOSITION BANDS (finishers)")
    log(bands.round(3).to_string(index=False))
    summary["bands"] = bands.to_dict("records")

    slopes = {name: compression_slope(fin) for name in ("pred",)}
    for k, o in others.items():
        slopes[k] = compression_slope(o[o["fin"]])
    log("\nCOMPRESSION slope of actual on predicted (1.0 = no compression)")
    for k, (s, lo, hi) in slopes.items():
        log(f"  {k:<10} slope={s:.3f} [{lo:.3f}, {hi:.3f}]")
    summary["compression"] = {k: dict(slope=v[0], lo=v[1], hi=v[2]) for k, v in slopes.items()}

    # boundary concentration
    boundary = fin[fin["pos"].isin([3, 4, 10, 11, 15, 16])]
    interior = fin[~fin["pos"].isin([3, 4, 10, 11, 15, 16])]
    summary["boundary_vs_interior_mae"] = dict(boundary=float(boundary["abserr"].mean()),
                                              interior=float(interior["abserr"].mean()),
                                              n_boundary=int(len(boundary)), n_interior=int(len(interior)))

    # ---------------- drivers
    drv_rows = []
    for d, g in fin.groupby("driverId"):
        if len(g) < 20:
            continue
        est, lo, hi = race_boot_stat(g, lambda x: float(x["err"].mean()))
        drv_rows.append(dict(driverId=d, n=int(len(g)), bias=est, lo=lo, hi=hi,
                             mae=float(g["abserr"].mean()), exact=float((g["err"] == 0).mean()),
                             car_bias=float(cons_tab.set_index("lineage").loc[g["lineage"].iloc[0], "bias"])
                             if g["lineage"].iloc[0] in set(cons_tab["lineage"]) else np.nan))
    drv = pd.DataFrame(drv_rows)
    if len(drv) > 3:
        summary["driver_bias_vs_car_bias_spearman"] = float(drv["bias"].corr(drv["car_bias"], method="spearman"))
    # teammate-relative biases
    tm_rows = []
    for (rid, lin), g in fin.groupby(["race_id", "lineage"]):
        if len(g) != 2:
            continue
        for _, r in g.iterrows():
            other = g[g["driverId"] != r["driverId"]]
            tm_rows.append(dict(driverId=r["driverId"], rel=float(r["err"] - other["err"].iloc[0])))
    tm = pd.DataFrame(tm_rows)
    if len(tm):
        t = tm.groupby("driverId")["rel"].agg(n="size", rel_bias="mean").reset_index()
        t = t[t["n"] >= 20].sort_values("rel_bias")
        summary["teammate_relative"] = t.to_dict("records")
        log("\nTEAMMATE-RELATIVE bias (n>=20), most negative first")
        log(t.round(3).head(6).to_string(index=False) + "\n  ...\n" + t.round(3).tail(4).to_string(index=False))
    else:
        t = pd.DataFrame(columns=["driverId", "n", "rel_bias"])

    # ---------------- races + LOO
    race_rows = []
    for rid, g in df.groupby("race_id"):
        b = g[g["back"]]
        go = {k: o[o["race_id"] == rid] for k, o in others.items()}
        race_rows.append(dict(race_id=int(rid), season=int(g["season"].iloc[0]),
                              mae_all=float(g["abserr"].mean()), mae_back=float(b["abserr"].mean()) if len(b) else np.nan,
                              n_back=int(len(b)),
                              mae_back_grid=float(go["grid"][go["grid"]["back"]]["abserr"].mean()) if len(go["grid"]) else np.nan,
                              exact=float((g["err"] == 0).mean()),
                              exact_grid=float((go["grid"]["err"] == 0).mean()) if len(go["grid"]) else np.nan))
    races = pd.DataFrame(race_rows).sort_values("mae_back", ascending=False)
    log("\nWORST 5 RACES BY BACK-FIELD MAE")
    log(races.head(5).round(3).to_string(index=False))

    def headline(d: pd.DataFrame) -> dict:
        f = d[d["fin"]]
        b = d[d["back"]]
        return dict(exact=float((d["err"] == 0).mean()), mae=float(d["abserr"].mean()),
                    mae_fin=float(f["abserr"].mean()), mae_back=float(b["abserr"].mean()) if len(b) else np.nan)
    loo_rows = [dict(dropped=None, **headline(df))]
    for rid in df["race_id"].unique():
        loo_rows.append(dict(dropped=int(rid), **headline(df[df["race_id"] != rid])))
    loo = pd.DataFrame(loo_rows)
    deltas = (loo[loo["dropped"].notna()][["exact", "mae", "mae_fin", "mae_back"]]
              - loo[loo["dropped"].isna()][["exact", "mae", "mae_fin", "mae_back"]].iloc[0])
    summary["loo_max_abs_shift"] = deltas.abs().max().to_dict()
    log("\nLOO max |shift| of headline numbers: " + json.dumps(summary["loo_max_abs_shift"]))

    # ---------------- residual (unpredictable) share
    sub = fin.copy()
    sub["car_mean"] = sub.groupby("lineage")["err"].transform("mean")
    sub["drv_mean"] = sub.groupby("driverId")["err"].transform("mean")
    resid = sub["err"] - sub["car_mean"] - sub["drv_mean"] + sub["err"].mean()
    tot = float(((sub["err"] - sub["err"].mean()) ** 2).sum())
    summary["variance_accounting"] = dict(total=float(tot),
                                          car=float((sub["car_mean"] - sub["err"].mean()).pow(2).sum()),
                                          driver=float((sub["drv_mean"] - sub["err"].mean()).pow(2).sum()),
                                          residual=float((resid ** 2).sum()),
                                          residual_share=float((resid ** 2).sum() / tot),
                                          note="expanding/descriptive only; within-race dependence not modelled")
    log("\nVARIANCE ACCOUNTING (finishers, descriptive): " +
        json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary["variance_accounting"].items()}))

    save_yaml(cfg, out / "config.yaml")
    (out / "decomposition.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    df.to_csv(out / "entries.csv", index=False)
    cons_tab.to_csv(out / "constructor.csv", index=False)
    drv.to_csv(out / "driver.csv", index=False)
    t.to_csv(out / "teammate_relative.csv", index=False)
    bands.to_csv(out / "bands.csv", index=False)
    races.to_csv(out / "races.csv", index=False)
    loo.to_csv(out / "loo.csv", index=False)
    (out / "git_commit.txt").write_text(_git_hash() + "\n", encoding="utf-8")
    log(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
