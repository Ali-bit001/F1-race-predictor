"""E3 — offline recalibration of the stored plan-2 S3 matrices (plan 4 §1, §3 E3).

    python methodologies/E3_matrix_calib/run.py [--config methodologies/E3_matrix_calib/config.yaml]

Input is ONLY the M17 stored artifacts: `position_matrices.npz` (66 dev races) and the
matching `predictions.parquet` (entry metadata, row-aligned with the matrices; verified
below against stored scores). No simulator refit, no ingestion, nothing tuned on 2024-26.

Method: one global temperature, P' ∝ P^(1/T) renormalised per row (zeros stay zero).
The brief's moment rule — pick T so predicted mean grid-slot mass equals the realised
rate on the fit block — has no solution on 2021 (as T -> 0 the slot mass caps at the
tied-row-argmax share 0.2174 pooled < realised 0.2288), so T is fitted by maximising the
Bernoulli log-likelihood of the realised grid-slot indicator on 2021 entries only
(pooled; the mean-of-races version is within 3e-5). Evaluation: 2021 (fit block,
in-sample), 2022-23 (primary, out-of-sample) and all-dev (labelled optimistic).
Decoders D0 (-E[position]) and D2 (assignment) with outcome-free driverId ties;
RPS of the tempered matrix so probability damage is visible. Per-band exact rates
(1-3 / 4-10 / 11+) reuse `pitlane.plan3.attribution.exact_by_band` via `race_table`.
Also recomputes the M17 grid-blend diagnostic (w = 0.20, D2) WITH paired 95% CIs,
which the M17 README reports without one. Exploratory, post-hoc: no decision weight.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from pitlane.config import METHODS, ROOT, load_yaml, save_yaml
from pitlane.evaluation.metrics import pred_rank, rps_score
from pitlane.plan3 import attribution as A
from pitlane.plan3 import calibration as CAL
from pitlane.plan3 import decode as DEC

OUT = METHODS / "E3_matrix_calib"
BLOCKS = {"2021_fit": lambda s: s == 2021, "2022_23_eval": lambda s: s >= 2022, "all_dev": lambda s: s >= 2021}
PAIRS = [("D0_cal", "grid"), ("D2_cal", "grid"), ("D0_cal", "D0_base"), ("D2_cal", "D2_base"),
         ("D2_cal", "D0_cal"), ("D0_base", "grid"), ("D2_base", "grid")]


def git_id() -> str:
    h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=ROOT).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "methodologies/E3_matrix_calib"],
                                     text=True, cwd=ROOT).strip()
    return h + ("+dirty" if dirty else "")


def need(path: Path) -> Path:
    """Fail loudly on a missing stored file instead of substituting anything."""
    if not path.exists():
        raise FileNotFoundError(f"E3: required stored file missing: {path}")
    return path


def temper(P: np.ndarray, T: float) -> np.ndarray:
    """P' ∝ P^(1/T) per row, in log space (zeros stay zero; no all-zero rows for T > 0)."""
    P = np.asarray(P, float)
    if T == 1.0:
        return P.copy()
    logp = np.where(P > 0, np.log(np.where(P > 0, P, 1.0)) / T, -np.inf)
    q = np.exp(logp - np.max(logp, axis=1, keepdims=True))
    q[~np.isfinite(logp)] = 0.0
    return q / q.sum(axis=1, keepdims=True)


def load_races(cfg: dict) -> tuple[list[dict], dict]:
    """Stored matrices + entry metadata, row-aligned per race (as M17 wrote them)."""
    npz_path = need(ROOT / cfg["sources"]["matrices"])
    pred_path = need(ROOT / cfg["sources"]["predictions"])
    z = np.load(npz_path)
    preds = pd.read_parquet(pred_path)
    assert set(z.files) == {str(r) for r in preds["race_id"].unique()}, "E3: npz keys != race_ids"
    races, max_score_diff = [], 0.0
    for rid in sorted(preds["race_id"].unique(), key=int):
        g = preds[preds["race_id"] == rid]           # stored row order (finishing order)
        P = np.asarray(z[str(rid)], float)
        assert P.shape == (len(g), len(g)), f"E3: race {rid} matrix shape {P.shape} != n={len(g)}"
        assert np.allclose(P.sum(1), 1.0, atol=1e-9) and np.allclose(P.sum(0), 1.0, atol=1e-9), \
            f"E3: race {rid} matrix not doubly stochastic"
        max_score_diff = max(max_score_diff,
                             float(np.abs(g["score"].to_numpy(float) + DEC.expected_position(P)).max()))
        pos = g["pos"].to_numpy(float)
        assert np.array_equal(np.sort(pos), np.arange(1, len(pos) + 1)), f"E3: race {rid} pos not a permutation"
        races.append(dict(race_id=int(rid), season=int(g["season"].iloc[0]), round=int(g["round"].iloc[0]),
                          driverId=g["driverId"].to_numpy(), pos=pos, grid=g["grid"].to_numpy(float),
                          cls=g["classified"].to_numpy(bool), P=P))
        races[-1]["slot"] = CAL.grid_slots(races[-1]["grid"], races[-1]["driverId"])
        races[-1]["obs_slot"] = (pos == races[-1]["slot"]).astype(float)
    meta = {"n_races": len(races), "n_entries": int(sum(len(r["pos"]) for r in races)),
            "seasons": {str(s): int(sum(r["season"] == s for r in races)) for s in (2021, 2022, 2023)},
            "max_abs_diff_stored_score_minus_neg_Epos": max_score_diff,
            "matrix_shapes": sorted({f"{r['P'].shape[0]}x{r['P'].shape[1]}" for r in races})}
    assert max_score_diff < 1e-9, "E3: stored scores do not match stored matrices (row misalignment?)"
    return races, meta


def slot_probs(races: list[dict], T: float) -> tuple[np.ndarray, np.ndarray]:
    pred, obs = [], []
    for r in races:
        Pt = temper(r["P"], T)
        pred.append(Pt[np.arange(len(r["pos"])), r["slot"] - 1])
        obs.append(r["obs_slot"])
    return np.concatenate(pred), np.concatenate(obs)


def slot_mass_of(races: list[dict], T: float) -> tuple[float, float, float, float]:
    """(pooled pred, pooled realised, mean-of-races pred, mean-of-races realised)."""
    p, o = slot_probs(races, T)
    per_p = np.array([temper(r["P"], T)[np.arange(len(r["pos"])), r["slot"] - 1].mean() for r in races])
    return float(p.mean()), float(o.mean()), float(per_p.mean()), float(np.mean([r["obs_slot"].mean() for r in races]))


def limit_slot_mass(races: list[dict]) -> float:
    """T -> 0 limit of pooled slot mass: slot cell gets 1/(#tied row-argmax cells) if argmax else 0."""
    vals = []
    for r in races:
        P = r["P"]
        am = P == P.max(axis=1, keepdims=True)
        vals.append(np.where(am[np.arange(len(P)), r["slot"] - 1], 1.0 / am.sum(1), 0.0))
    return float(np.concatenate(vals).mean())


def fit_temperature(fit_races: list[dict], bounds: tuple[float, float]) -> dict:
    """Moment root if one exists, else Bernoulli MLE on the slot indicator (fit block only)."""
    _, realised_pooled, _, _ = slot_mass_of(fit_races, 1.0)
    lim = limit_slot_mass(fit_races)

    def gap(T: float) -> float:
        return slot_mass_of(fit_races, T)[0] - realised_pooled

    def nll(T: float) -> float:
        p, o = slot_probs(fit_races, T)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-(o * np.log(p) + (1 - o) * np.log(1 - p)).mean())

    def nll_mor(T: float) -> float:
        return float(np.mean([float(-(r["obs_slot"] * np.log(np.clip(
            temper(r["P"], T)[np.arange(len(r["pos"])), r["slot"] - 1], 1e-12, 1 - 1e-12))
            + (1 - r["obs_slot"]) * np.log(1 - np.clip(
                temper(r["P"], T)[np.arange(len(r["pos"])), r["slot"] - 1], 1e-12, 1 - 1e-12))).mean())
            for r in fit_races]))

    res = minimize_scalar(nll, bounds=bounds, method="bounded", options={"xatol": 1e-10})
    res_mor = minimize_scalar(nll_mor, bounds=bounds, method="bounded", options={"xatol": 1e-10})
    root = None
    if gap(bounds[0]) > 0 > gap(1.0):            # slot mass decreases in T; root inside (lo, 1]
        root = float(brentq(gap, bounds[0], 1.0, xtol=1e-12))
    return {"T_fit": float(res.x), "moment_root": root,
            "T_fit_mean_of_races_variant": float(res_mor.x),
            "slot_nll_at_Tfit": float(res.fun), "slot_nll_at_T1": nll(1.0),
            "limit_slot_mass_T0_pooled": lim, "realised_pooled_fit": realised_pooled,
            "moment_feasible": bool(root is not None)}


def variant_frames(races: list[dict], T_fit: float) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Per-entry frames (score for ranking) + per-race RPS dicts, per variant."""
    frames, rps = {}, {}
    for name, T, dec in [("D0_base", 1.0, "D0"), ("D0_cal", T_fit, "D0"),
                         ("D2_base", 1.0, "D2"), ("D2_cal", T_fit, "D2"), ("grid", 1.0, "grid")]:
        rows_, rp = [], {}
        for r in races:
            Pt = temper(r["P"], T)
            rp[r["race_id"]] = rps_score(Pt, r["pos"])
            if dec == "D0":
                u = DEC.decode_d1(Pt, r["driverId"])
            elif dec == "D2":
                u = DEC.decode_d2(Pt, r["driverId"])
            else:
                u = DEC.grid_utility(r["grid"], r["driverId"])
            n = len(r["pos"])
            rows_.append(pd.DataFrame(dict(
                race_id=r["race_id"], season=r["season"], round=r["round"], driverId=r["driverId"],
                pos=r["pos"], grid=r["grid"], classified=r["cls"], score=u,
                p_points=Pt[:, :min(10, n)].sum(1))))
        frames[name] = pd.concat(rows_, ignore_index=True)
        rps[name] = rp
    return frames, rps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(OUT / "config.yaml"))
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    assert cfg["split"] == "dev", "plan 4 E3: dev 2021-23 only"
    bounds = tuple(float(x) for x in cfg["method"]["bounds"])
    n_boot, seed = int(cfg["bootstrap"]["n_boot"]), int(cfg["bootstrap"]["seed"])
    races, meta = load_races(cfg)
    fit = [r for r in races if r["season"] == 2021]
    evl = [r for r in races if r["season"] >= 2022]
    fitres = fit_temperature(fit, bounds)
    T_fit = fitres["T_fit"]
    print(f"E3 races={meta['n_races']} entries={meta['n_entries']} seasons={meta['seasons']} "
          f"max|stored score - (-E[pos])|={meta['max_abs_diff_stored_score_minus_neg_Epos']:.2e}")
    print(f"FIT (2021 only): T={T_fit:.6f} (mean-of-races variant {fitres['T_fit_mean_of_races_variant']:.6f}); "
          f"moment root={'none' if fitres['moment_root'] is None else round(fitres['moment_root'], 6)}; "
          f"T->0 slot-mass limit {fitres['limit_slot_mass_T0_pooled']:.4f} vs realised 2021 "
          f"{fitres['realised_pooled_fit']:.4f}; slot NLL {fitres['slot_nll_at_Tfit']:.4f} @Tfit vs "
          f"{fitres['slot_nll_at_T1']:.4f} @T=1")

    frames, rps = variant_frames(races, T_fit)
    tables = {n: A.race_table(frames[n], rps=rps[n]) for n in frames}

    # Reproduction checks vs the M17 README / plan-4 brief (before any recalibration claim).
    blk = lambda t, name: t[BLOCKS[name](t["season"].to_numpy())]  # noqa: E731
    repro = {
        "slot_mass_pooled_all_T1": slot_mass_of(races, 1.0)[0],
        "slot_mass_pooled_all_realised": slot_mass_of(races, 1.0)[1],
        "D0_free_exact_all": float(tables["D0_base"]["exact"].mean()),
        "D2_exact_all": float(tables["D2_base"]["exact"].mean()),
        "grid_free_exact_all": float(tables["grid"]["exact"].mean()),
        "grid_exact_2021": float(blk(tables["grid"], "2021_fit")["exact"].mean()),
        "grid_exact_2022_23": float(blk(tables["grid"], "2022_23_eval")["exact"].mean()),
        "expected_exact_D2_T1_all": float(np.mean([
            CAL.expected_exact(r["P"], DEC.decode_d2(r["P"], r["driverId"])) for r in races])),
    }
    print("REPRODUCTION (T=1): " + ", ".join(f"{k}={v:.4f}" for k, v in repro.items()))

    # Grid-slot mass before/after, per block + per race (the deliverable grid_slot_mass.csv).
    slot_rows = []
    for r in races:
        slot_rows.append(dict(race_id=r["race_id"], season=r["season"], round=r["round"], n=len(r["pos"]),
                              fit_role="fit_2021" if r["season"] == 2021 else "eval_2022_23",
                              pred_slot_mass_T1=float(temper(r["P"], 1.0)[np.arange(len(r["pos"])), r["slot"] - 1].mean()),
                              pred_slot_mass_Tfit=float(temper(r["P"], T_fit)[np.arange(len(r["pos"])), r["slot"] - 1].mean()),
                              realised_slot_rate=float(r["obs_slot"].mean())))
    slot_df = pd.DataFrame(slot_rows)
    slot_summary = {}
    for name, fn in BLOCKS.items():
        sub = slot_df[fn(slot_df["season"].to_numpy())]
        w = lambda c: float(np.average(sub[c], weights=sub["n"]))  # noqa: E731
        slot_summary[name] = {"pred_pooled_T1": w("pred_slot_mass_T1"), "pred_pooled_Tfit": w("pred_slot_mass_Tfit"),
                              "realised_pooled": w("realised_slot_rate"),
                              "pred_mean_of_races_T1": float(sub["pred_slot_mass_T1"].mean()),
                              "pred_mean_of_races_Tfit": float(sub["pred_slot_mass_Tfit"].mean()),
                              "realised_mean_of_races": float(sub["realised_slot_rate"].mean()),
                              "n_races": int(len(sub))}

    # Before/after exact + bands + RPS by block; paired gains (repo helper only).
    metrics = list(cfg["metrics"])
    summary, gain_frames = {}, []
    for bname, fn in BLOCKS.items():
        summary[bname] = {v: {m: float(blk(tables[v], bname)[m].mean()) for m in metrics} for v in tables}
        for cand, ref in PAIRS:
            g = A.paired_gain(blk(tables[ref], bname), blk(tables[cand], bname),
                              metrics=["exact", "rps"], n_boot=n_boot, seed=seed)
            g.insert(0, "block", bname)
            g.insert(0, "reference", ref)
            g.insert(0, "candidate", cand)
            gain_frames.append(g)
    paired = pd.concat(gain_frames, ignore_index=True)

    # M17 grid-blend diagnostic (w = 0.20) WITH paired 95% CIs (was reported without one).
    w_blend = float(cfg["method"]["blend_diagnostic"]["w"])
    blend_rows = []
    for r in races:
        Pb = CAL.blend_with_grid(r["P"], r["grid"], w_blend, r["driverId"])
        u = DEC.decode_d2(Pb, r["driverId"])
        blend_rows.append(dict(race_id=r["race_id"], season=r["season"], round=r["round"],
                               exact=float((pred_rank(u) == r["pos"]).mean())))
    blend = pd.DataFrame(blend_rows)
    blend_out = {}
    for bname, fn in BLOCKS.items():
        bb = blend[fn(blend["season"].to_numpy())]
        entry = {"exact": float(bb["exact"].mean()), "n_races": int(len(bb))}
        for ref in ("D2_base", "grid"):
            g = A.paired_gain(blk(tables[ref], bname), bb.assign(exact=bb["exact"]),
                              metrics=["exact"], n_boot=n_boot, seed=seed).iloc[0]
            entry[f"vs_{ref}"] = {"gain": float(g["gain"]), "lo": float(g["lo"]), "hi": float(g["hi"]),
                                  "ref_mean": float(g["ref_mean"]), "n_races": int(g["n"])}
        blend_out[bname] = entry
    print(f"BLEND w={w_blend}: all-dev exact={blend_out['all_dev']['exact']:.4f} "
          f"(vs D2-base {blend_out['all_dev']['vs_D2_base']['gain']:+.4f} "
          f"[{blend_out['all_dev']['vs_D2_base']['lo']:+.4f}, {blend_out['all_dev']['vs_D2_base']['hi']:+.4f}]; "
          f"vs grid {blend_out['all_dev']['vs_grid']['gain']:+.4f} "
          f"[{blend_out['all_dev']['vs_grid']['lo']:+.4f}, {blend_out['all_dev']['vs_grid']['hi']:+.4f}])")

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_id = f"{stamp}_e3_matrix_calib_dev"
    outdir = OUT / "results" / run_id
    outdir.mkdir(parents=True, exist_ok=True)
    gid = git_id()
    snap = {**cfg, "git_commit": gid, "run_id": run_id,
            "sources_resolved": {**meta, "matrices_path": cfg["sources"]["matrices"],
                                 "predictions_path": cfg["sources"]["predictions"]},
            "fitted_temperature": fitres}
    save_yaml(snap, outdir / "config.yaml")

    per_frames = []
    for name, t in tables.items():
        f = t.copy()
        f.insert(0, "variant", name)
        f["block_fit_role"] = np.where(f["season"] == 2021, "fit_2021", "eval_2022_23")
        per_frames.append(f)
    pd.concat(per_frames, ignore_index=True).to_csv(outdir / "per_race_metrics.csv", index=False)
    slot_df.to_csv(outdir / "grid_slot_mass.csv", index=False)
    paired.to_csv(outdir / "paired_gains.csv", index=False)
    blend.to_csv(outdir / "blend_w020_per_race.csv", index=False)
    pred_frames = []
    for name in ("D0_base", "D0_cal", "D2_base", "D2_cal", "grid"):
        f = frames[name][["race_id", "season", "round", "driverId", "pos", "grid", "classified", "score"]].copy()
        f.insert(0, "variant", name)
        pred_frames.append(f)
    pd.concat(pred_frames, ignore_index=True).to_parquet(outdir / "predictions.parquet", index=False)

    def gain_of(cand: str, ref: str, block: str, metric: str = "exact") -> dict:
        r = paired[(paired.candidate == cand) & (paired.reference == ref) & (paired.block == block)
                   & (paired.metric == metric)].iloc[0]
        return {"gain": float(r["gain"]), "lo": float(r["lo"]), "hi": float(r["hi"]),
                "ref_mean": float(r["ref_mean"]), "cand_mean": float(r["cand_mean"]), "n_races": int(r["n"])}

    metrics_json = {
        "run_id": run_id, "date": stamp[:8], "git_commit": gid,
        "plan_reference": "docs/plans/plan-4.md §1, §3 E3 (acceptance: gain with CI; RPS reported; failure: cannot exceed 16.54%)",
        "status": "done (dev, post-hoc, exploratory)",
        "note": ("Offline recalibration of stored M17 matrices; simulator NOT refitted. Temperature fitted on "
                 "2021 only; 2022-23 is the primary (out-of-sample) eval block; all-dev is in-sample for the "
                 "fit block and is labelled optimistic. No 2024-26 race is touched; nothing is tuned on the "
                 "test/third-look blocks."),
        "fit": {**fitres, "fit_block_season": 2021, "fit_n_races": len(fit), "fit_n_entries": int(sum(len(r['pos']) for r in fit)),
                "moment_note": ("No T solves pred==realised on 2021: T->0 limit pooled slot mass "
                                f"{fitres['limit_slot_mass_T0_pooled']:.4f} < realised {fitres['realised_pooled_fit']:.4f}. "
                                "T_fit maximises the Bernoulli log-likelihood of the realised grid-slot indicator "
                                "on 2021 entries (pooled).")},
        "sources": meta,
        "reproduction_T1": repro,
        "slot_mass_by_block": slot_summary,
        "exact_bands_rps_by_block": summary,
        "paired_gains": {b: {f"{c}_vs_{r}_{m}": gain_of(c, r, b, m) for c, r in PAIRS for m in ("exact", "rps")}
                         for b in BLOCKS},
        "blend_diagnostic_w020": {"w": w_blend, "decoder": "D2", "tie_key": "driverId",
                                  "note": ("M17 in-sample diagnostic with paired 95% CIs (M17 README reported "
                                           "16.54% at w=0.20 with no interval). w was selected in-sample on "
                                           "all-dev by M17, so the 2022-23 read is descriptive, not clean "
                                           "out-of-sample evidence."),
                                  "by_block": blend_out},
        "stored_references": {"grid_exact_all_dev_outcome_free": repro["grid_free_exact_all"], "grid_exact_2022_23": repro["grid_exact_2022_23"],
                              "stored_D0_exact_all_dev_plan2_convention_0.1357": 0.1357,
                              "failure_line_cannot_exceed": 0.1654},
        "bootstrap": {"n_boot": n_boot, "seed": seed, "helper": "pitlane.plan3.attribution.paired_gain"},
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    (outdir / "git_commit.txt").write_text(gid + "\n", encoding="utf-8")

    print(f"E3 run_id={run_id} git={gid} out={outdir.relative_to(ROOT)}")
    hdr = f"{'block':<14} {'variant':<9} {'exact':>8} {'1-3':>8} {'4-10':>8} {'11+':>8} {'RPS':>8}"
    print(hdr)
    for b in BLOCKS:
        for v in ("D0_base", "D0_cal", "D2_base", "D2_cal", "grid"):
            s = summary[b][v]
            print(f"{b:<14} {v:<9} {s['exact']:>8.4f} {s['exact_1_3']:>8.4f} {s['exact_4_10']:>8.4f} "
                  f"{s['exact_11p']:>8.4f} {s['rps']:>8.4f}")
    ex = paired[paired["metric"] == "exact"]
    print("\nPaired exact gains (positive = candidate better; 95% bootstrap CI, 10k, seed 0):")
    print(ex[["block", "candidate", "reference", "ref_mean", "cand_mean", "gain", "lo", "hi"]]
          .round(4).to_string(index=False))
    print("\nSlot mass (pooled pred T1 -> Tfit vs realised) by block:")
    for b, s in slot_summary.items():
        print(f"  {b:<14} {s['pred_pooled_T1']:.4f} -> {s['pred_pooled_Tfit']:.4f} vs realised {s['realised_pooled']:.4f} "
              f"(mean-of-races {s['pred_mean_of_races_T1']:.4f} -> {s['pred_mean_of_races_Tfit']:.4f} "
              f"vs {s['realised_mean_of_races']:.4f})")


if __name__ == "__main__":
    main()
