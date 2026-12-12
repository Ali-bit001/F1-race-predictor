"""Freeze reconciliation: compare the current data files against the plan-3 freeze row-hash spec.

Read-only. Produces:
  results/plan4/freeze_discrepancy.csv    one row per (file, group)
  results/plan4/freeze_reconciliation.json  file-level summary

Usage (run under the pandas version you want to test — the digest depends on it):
  PYTHONPATH=src python scripts/freeze_reconcile.py
The freeze spec was generated with pandas 2.3.3 / numpy 2.2.6 / Python 3.10.11.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "methodologies" / "P3_final" / "freeze_rowhash.json"
OUT = ROOT / "results" / "plan4"


def _digest(h: np.ndarray) -> str:
    return hashlib.sha256(np.sort(h.astype("<u8")).tobytes()).hexdigest()


def digests(df: pd.DataFrame, columns: list[str], group_cols: list[str]) -> dict:
    h = pd.util.hash_pandas_object(df[columns], index=False).to_numpy()
    groups = {}
    counts = {}
    for key, ix in df.groupby(group_cols, sort=True).indices.items():
        k = "-".join(str(int(x)) for x in (key if isinstance(key, tuple) else (key,)))
        groups[k] = _digest(h[ix])
        counts[k] = int(len(ix))
    return dict(n_rows=int(len(df)), digest=_digest(h), groups=groups, counts=counts)


def restrict(df: pd.DataFrame, last: dict) -> pd.DataFrame:
    if "race_id" in df.columns:
        return df[df["race_id"] <= int(last["race_id"])]
    s, r = df["season"], df["round"]
    return df[(s < int(last["season"])) | ((s == int(last["season"])) & (r <= int(last["round"])))]


def csv_row_hashes(path: Path) -> tuple[list[str], list[str]]:
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = ["\x1f".join(r) for r in d.itertuples(index=False, name=None)]
    return list(d.columns), [hashlib.sha256(r.encode("utf-8")).hexdigest() for r in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(SPEC))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--tag", default="")
    ap.add_argument("--normalise-dates", action="store_true",
                    help="cast datetime64[us] to [ns] before hashing (the freeze build's resolution)")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_normalised" if a.normalise_dates else ""
    summary: dict = {"env": {"pandas": pd.__version__, "numpy": np.__version__},
                     "normalise_dates": bool(a.normalise_dates), "files": {}, "groups": {}}

    rows = []
    for rel, s in spec["parquet"].items():
        p = ROOT / rel
        info: dict = {"exists": p.exists()}
        if not p.exists():
            summary["files"][rel] = info
            continue
        df = restrict(pd.read_parquet(p), spec["last"])
        if a.normalise_dates:
            for c in df.columns:
                if str(df[c].dtype) == "datetime64[us]":
                    df[c] = df[c].astype("datetime64[ns]")
        missing = [c for c in s["columns"] if c not in df.columns]
        info["columns_missing"] = missing
        info["n_rows_frozen"] = int(s["n_rows"])
        info["n_rows_now"] = int(len(df))
        if missing:
            summary["files"][rel] = info
            for k in sorted(set(s["groups"])):
                rows.append(dict(file=rel, group=k, status="schema-mismatch", frozen_hash=s["groups"].get(k),
                                 now_hash=None, n_rows_now=None, frozen_n_rows_total=s["n_rows"]))
            continue
        now = digests(df, s["columns"], s["group_cols"])
        info["digest_equal"] = now["digest"] == s["digest"]
        info["n_groups_frozen"] = len(s["groups"])
        info["n_groups_now"] = len(now["groups"])
        info["n_groups_changed"] = sum(1 for k in set(now["groups"]) | set(s["groups"])
                                       if now["groups"].get(k) != s["groups"].get(k))
        info["row_delta"] = info["n_rows_now"] - info["n_rows_frozen"]
        summary["files"][rel] = info
        for k in sorted(set(now["groups"]) | set(s["groups"]), key=lambda x: int(x.split("-")[0])):
            fz, cur = s["groups"].get(k), now["groups"].get(k)
            status = "match" if fz == cur else ("new-group" if fz is None else "missing-group" if cur is None else "changed")
            rows.append(dict(file=rel, group=k, status=status, frozen_hash=fz, now_hash=cur,
                             n_rows_now=now["counts"].get(k), frozen_n_rows_total=s["n_rows"]))

    for rel, s in spec["csv"].items():
        p = ROOT / rel
        info = {"exists": p.exists()}
        if not p.exists():
            summary["files"][rel] = info
            continue
        cols, hs = csv_row_hashes(p)
        info["columns_equal"] = cols == s["columns"]
        info["n_rows_frozen"], info["n_rows_now"] = int(s["n_rows"]), len(hs)
        if cols == s["columns"]:
            n = int(s["n_rows"])
            diff = [i + 2 for i in range(min(n, len(hs))) if hs[i] != s["row_hashes"][i]]
            info["changed_lines"] = diff
            info["n_rows_changed"] = len(diff)
        summary["files"][rel] = info
        rows.append(dict(file=rel, group="rows", status="columns-changed" if not info["columns_equal"] else
                         ("changed" if info.get("n_rows_changed") else "match"),
                         frozen_hash=None, now_hash=None, n_rows_now=len(hs), frozen_n_rows_total=s["n_rows"]))

    disc = pd.DataFrame(rows)
    disc.to_csv(out / f"freeze_discrepancy{suffix}.csv", index=False)
    (out / f"freeze_reconciliation{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {out/('freeze_discrepancy' + suffix + '.csv')} ({len(disc)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
