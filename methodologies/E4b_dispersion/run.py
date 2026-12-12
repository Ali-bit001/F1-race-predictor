"""E4b — dispersion calibration (post-hoc, exploratory). Plan reference: docs/plans/plan-4.md §7.

Rung A: per-race monotone transforms of the champion score. Order metrics are functions of the ranking,
so the expected difference is exactly 0.0; a non-zero means the harness ranks something else.
Rung B: shrunken band offsets, fitted walk-forward on race_id < r.
Rung C: the same construction grouped by lineage (data, never constants).

No model is refitted, no feature recomputed, nothing at or after the third look is read.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pitlane.config import ROOT, load_yaml, save_yaml
from pitlane.evaluation.harness import _git_hash
from pitlane.evaluation.metrics import pred_rank
from pitlane.plan3 import attribution as A
from pitlane.plan3 import decode as DEC
from pitlane.plan3 import runutil as U

MDIR = Path(__file__).resolve().parent
RES = MDIR / "results"
BANDS = {"b1_3": (1, 3), "b4_10": (4, 10), "b11p": (11, 99)}
POINT = ["spearman", "mae", "exact", "win_hit", "podium", "exact_1_3", "exact_4_10", "exact_11p",
         "top3_exact", "mae_b1_3", "mae_b4_10", "mae_b11p"]
# paired_gain only knows the attribution registry; the rest are bootstrapped here with the same scheme
GAIN_KNOWN = [k for k in POINT if k in A.HIGHER_BETTER]
GAIN_EXTRA = {"win_hit": True, "podium": True, "top3_exact": True,
              "mae_b1_3": False, "mae_b4_10": False, "mae_b11p": False}


def paired_gain_local(ref: pd.DataFrame, cand: pd.DataFrame, weights: dict[str, bool],
                      n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Same construction as attribution.paired_gain (per-metric RNG stream, percentile CI)."""
    import zlib
    m = ref.merge(cand, on="race_id", suffixes=("_r", "_c"))
    out = []
    for k, higher in weights.items():
        if f"{k}_r" not in m:
            continue
        a = m[f"{k}_r"].to_numpy(float)
        b = m[f"{k}_c"].to_numpy(float)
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


def log(msg: str) -> None:
    print(msg, flush=True)


def gbm_path(cfg: dict) -> Path:
    lb = pd.read_csv(ROOT / cfg["sources"]["leaderboard"])
    m = lb[(lb["label"] == cfg["sources"]["gbm_100_label"]) & (lb["split"] == cfg["split"])]
    assert len(m), "gbm_100 dev row not found"
    return ROOT / str(m.iloc[-1]["run_dir"]).replace("\\", "/") / "predictions.parquet"


def load(cfg: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("champion", "latent_111", "grid"):
        out[name] = pd.read_parquet(ROOT / cfg["sources"][name])
    out["gbm_100"] = pd.read_parquet(gbm_path(cfg))
    for k, d in out.items():
        assert d["race_id"].max() <= cfg["guardrail"]["max_scored_race_id"], f"{k}: third look read"
        d["lineage"] = d["lineage"].astype(str)
    return out


def with_place(preds: pd.DataFrame) -> pd.DataFrame:
    """Per-entry predicted place from the outcome-free ranking of `score`."""
    p = U.outcome_free(preds, "driverId").copy()
    p["place"] = np.concatenate([pred_rank(g["score"].to_numpy(float)) for _, g in p.groupby("race_id", sort=False)])
    return p


def extra_columns(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, g in U.outcome_free(preds, "driverId").groupby("race_id", sort=True):
        pos = g["pos"].to_numpy(float)
        rk = pred_rank(g["score"].to_numpy(float))
        d = {"race_id": rid, "top3_exact": float(np.array_equal(np.where(rk <= 3)[0], np.where(pos <= 3)[0]))}
        for name, (lo, hi) in BANDS.items():
            m = (pos >= lo) & (pos <= hi)
            d[f"mae_{name}"] = float(np.abs(rk - pos)[m].mean()) if m.any() else np.nan
        rows.append(d)
    return pd.DataFrame(rows)


def table(preds: pd.DataFrame) -> pd.DataFrame:
    t = A.race_table(U.outcome_free(preds, "driverId"))
    ex = extra_columns(preds)
    return t.merge(ex, on="race_id")


def transform(preds: pd.DataFrame, kind: str, arg: float | None) -> pd.DataFrame:
    """Per-race strictly increasing transform of `score`. The order must not change."""
    out = preds.copy()
    vals = []
    for _, g in out.groupby("race_id", sort=False):
        s = g["score"].to_numpy(float)
        if kind == "temperature":
            v = s / float(arg)
        elif kind == "power":
            v = np.sign(s) * np.abs(s) ** float(arg)
        elif kind == "variance":
            m = s.mean()
            v = m + float(arg) * (s - m)
        elif kind == "rank_normal":
            r = stats.rankdata(s, method="ordinal")
            v = -stats.norm.ppf((len(s) - r + 0.5) / len(s))
        elif kind == "isotonic":
            v = stats.rankdata(s, method="ordinal").astype(float)
        else:
            raise ValueError(kind)
        vals.append(np.asarray(v, float))
    out["score"] = np.concatenate(vals)
    return out


def walk_offsets(base: pd.DataFrame, group_col: str, lams: list[int],
                 finishers_only: bool = False) -> dict[int, pd.DataFrame]:
    """Offsets from strictly earlier races only; utility = -place + shrunken mean residual.

    `finishers_only` is a post-hoc diagnostic: fit the residuals on classified entries only, to test
    whether a nominal car-level bias is really retirement contamination.
    """
    races = sorted(base["race_id"].unique())
    acc: dict[int, list[pd.DataFrame]] = {lam: [] for lam in lams}
    keys = [c for c in ("race_id", "season", "round", "driverId", "lineage", "pos", "classified", "grid") if c in base]
    for rid in races:
        hist = base[base["race_id"] < rid]
        if finishers_only:
            hist = hist[hist["classified"].astype(bool)]
        cur = base[base["race_id"] == rid]
        if len(hist):
            h = hist.assign(res=hist["place"] - hist["pos"]).groupby(group_col)["res"].agg(["sum", "count"])
            sums = h["sum"].to_dict()
            cnts = h["count"].to_dict()
        else:
            sums, cnts = {}, {}
        for lam in lams:
            off = {c: sums[c] / (cnts[c] + lam) for c in sums}
            adj = cur[keys].copy()
            adj["score"] = DEC.break_ties(
                -cur["place"].to_numpy(float) + cur[group_col].map(off).fillna(0.0).to_numpy(float),
                cur["driverId"].to_numpy())
            acc[lam].append(adj)
    return {lam: pd.concat(v, ignore_index=True) for lam, v in acc.items()}


def gain_block(title: str, ref: pd.DataFrame, cands: dict[str, pd.DataFrame]) -> list[dict]:
    rows = []
    for name, t in cands.items():
        g = pd.concat([A.paired_gain(ref, t, GAIN_KNOWN), paired_gain_local(ref, t, GAIN_EXTRA)],
                      ignore_index=True)
        for _, r in g.iterrows():
            rows.append(dict(label=title, variant=name, metric=r["metric"], gain=r["gain"],
                             lo=r["lo"], hi=r["hi"], n=r["n"], ref_mean=r["ref_mean"], cand_mean=r["cand_mean"]))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(MDIR / "config.yaml"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    pd.set_option("display.width", 240, "display.max_columns", 40)
    data = load(cfg)
    run_id = f"{datetime.now():%Y%m%d-%H%M}_e4b_dispersion_dev"
    out = RES / run_id
    out.mkdir(parents=True, exist_ok=True)
    log(f"E4b run_id={run_id} git={_git_hash()}")

    base_preds = data["champion"]
    base_place = with_place(base_preds)
    base_tab = table(base_preds)
    log(f"champion dev: races={len(base_tab)} entries={len(base_preds)} "
        f"exact={base_tab['exact'].mean():.4f} mae={base_tab['mae'].mean():.4f} rho={base_tab['spearman'].mean():.4f}")

    rows: list[dict] = []
    settings = cfg["rungs"]["A"]
    specs: list[tuple[str, float | None]] = [("temperature", t) for t in settings["temperature"]]
    specs += [("power", p) for p in settings["power"]]
    specs += [("variance", v) for v in settings["variance_scale"]]
    if settings["rank_normal"]:
        specs.append(("rank_normal", None))
    if settings["isotonic"]:
        specs.append(("isotonic", None))

    log("\nRUNG A - per-race monotone transforms (expected exactly 0.0 on every order metric)")
    a_rows = []
    for kind, arg in specs:
        t = table(transform(base_preds, kind, arg))
        m = base_tab.merge(t, on="race_id", suffixes=("_b", "_a"))
        diffs = {k: float(np.nanmax(np.abs(m[f"{k}_b"] - m[f"{k}_a"]))) for k in POINT if f"{k}_b" in m}
        worst = max(diffs.values())
        a_rows.append(dict(kind=kind, arg=(np.nan if arg is None else float(arg)), max_abs_diff=worst,
                           **{f"diff_{k}": v for k, v in diffs.items()}))
        log(f"  {kind:<11} {str(arg):>5}  max |metric diff| = {worst:.3e}")
        rows += gain_block("A", base_tab, {f"{kind}_{arg}".replace(".", "p"): t})

    log("\nRUNG B - band offsets, walk-forward, lambda grid")
    bp = base_place.assign(band=np.select(
        [base_place["place"].between(*BANDS["b1_3"]), base_place["place"].between(*BANDS["b4_10"])],
        ["b1_3", "b4_10"], default="b11p"))
    b_tabs, b_preds = {}, {}
    for lam, preds in walk_offsets(bp, "band", cfg["rungs"]["B"]["lam"]).items():
        t = table(preds)
        b_tabs[f"B_lam{lam}"], b_preds[f"B_lam{lam}"] = t, preds
        log(f"  lam={lam:<3} exact={t['exact'].mean():.4f} mae={t['mae'].mean():.4f} rho={t['spearman'].mean():.4f}")
    rows += gain_block("B", base_tab, b_tabs)

    log("\nRUNG C - lineage offsets, walk-forward, lambda grid")
    c_tabs, c_preds = {}, {}
    for lam, preds in walk_offsets(base_place, "lineage", cfg["rungs"]["C"]["lam"]).items():
        t = table(preds)
        c_tabs[f"C_lam{lam}"], c_preds[f"C_lam{lam}"] = t, preds
        log(f"  lam={lam:<3} exact={t['exact'].mean():.4f} mae={t['mae'].mean():.4f} rho={t['spearman'].mean():.4f}")
    rows += gain_block("C", base_tab, c_tabs)

    # post-hoc diagnostic (skeptic's counterfactual): is the nominal car bias retirement contamination?
    for lam, preds in walk_offsets(base_place, "lineage", [cfg["diag_lambda"]], finishers_only=True).items():
        t = table(preds)
        c_tabs[f"C_fin_lam{lam}"], c_preds[f"C_fin_lam{lam}"] = t, preds
        log(f"\nDIAGNOSTIC C finishers-only lam={lam}: exact={t['exact'].mean():.4f} "
            f"mae={t['mae'].mean():.4f} rho={t['spearman'].mean():.4f} (champion exact={base_tab['exact'].mean():.4f})")
    rows += gain_block("C_fin", base_tab, {k: v for k, v in c_tabs.items() if k.startswith("C_fin")})

    gains = pd.DataFrame(rows)
    log("\nGAIN VS CHAMPION (positive = challenger better; exact in rate units)")
    sel = gains[gains["metric"].isin(["exact", "mae", "spearman", "win_hit"])]
    log(sel.pivot_table(index=["label", "variant"], columns="metric", values="gain").round(4).to_string())

    # baselines
    base_refs = {k: table(v) for k, v in data.items() if k != "champion"}
    base_rows = []
    for name, t in base_refs.items():
        base_rows += gain_block("baseline_vs_champion", base_tab, {name: t})
    base_gains = pd.DataFrame(base_rows)

    # season tables and robustness
    season = {name: t.groupby("season")[["exact", "mae", "spearman", "win_hit"]].mean().round(4)
              for name, t in {"champion": base_tab, **b_tabs, **c_tabs}.items()}
    best = sel[sel["metric"] == "exact"].sort_values("gain", ascending=False)
    robust = {}
    if len(best):
        top = best.iloc[0]
        cand = (b_tabs if top["label"] == "B" else c_tabs)[top["variant"]]
        m = base_tab.merge(cand, on="race_id", suffixes=("_b", "_c"))
        d = m["exact_c"] - m["exact_b"]
        i = d.abs().idxmax()
        robust = dict(variant=f"{top['label']}:{top['variant']}", gain=float(top["gain"]),
                      drop_worst_race=dict(race_id=int(m.loc[i, "race_id"]), gain_without=float(d.drop(i).mean()),
                                           gain_with=float(d.mean()), n=int(len(d))))

    save_yaml(cfg, out / "config.yaml")
    (out / "metrics.json").write_text(json.dumps(dict(
        run_id=run_id, git=_git_hash(), rung_a=a_rows,
        champion={k: float(base_tab[k].mean()) for k in ["exact", "mae", "spearman", "win_hit"]},
        rung_b={k: {m: float(v[m].mean()) for m in ["exact", "mae", "spearman", "win_hit"]} for k, v in b_tabs.items()},
        rung_c={k: {m: float(v[m].mean()) for m in ["exact", "mae", "spearman", "win_hit"]}
                for k, v in c_tabs.items() if not k.startswith("C_fin")},
        diagnostic={k: {m: float(v[m].mean()) for m in ["exact", "mae", "spearman", "win_hit"]}
                    for k, v in c_tabs.items() if k.startswith("C_fin")},
        season={k: v.to_dict() for k, v in season.items()}, robustness=robust,
    ), indent=2, default=str), encoding="utf-8")
    gains.to_csv(out / "paired_gains.csv", index=False)
    base_gains.to_csv(out / "baseline_paired_gains.csv", index=False)
    pd.concat([base_tab.assign(variant="champion"),
               *[t.assign(variant=k) for k, t in {**b_tabs, **c_tabs}.items()]], ignore_index=True
              ).to_csv(out / "per_race_metrics.csv", index=False)
    pd.concat([base_preds.assign(variant="champion"),
               *[p.assign(variant=k) for k, p in b_preds.items()],
               *[p.assign(variant=k) for k, p in c_preds.items()]], ignore_index=True
              ).to_parquet(out / "predictions.parquet", index=False)
    # exported offsets so the correction is auditable
    off_rows = []
    for rid in sorted(base_place["race_id"].unique()):
        hist = base_place[base_place["race_id"] < rid]
        for lam in cfg["rungs"]["C"]["lam"]:
            h = hist.assign(res=hist["place"] - hist["pos"]).groupby("lineage")["res"].agg(["sum", "count"])
            for lin, r in h.iterrows():
                off_rows.append(dict(race_id=int(rid), lam=int(lam), lineage=lin, n=int(r["count"]),
                                     offset=float(r["sum"] / (r["count"] + lam))))
    pd.DataFrame(off_rows).to_csv(out / "calibration_offsets.csv", index=False)
    (out / "git_commit.txt").write_text(_git_hash() + "\n", encoding="utf-8")
    log(f"\nwrote {out}")
    if robust:
        log(f"robustness: {robust}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
