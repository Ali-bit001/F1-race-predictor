"""Plan-4 closure audit: dataset manifest, ingestion coverage, pit-stop dedupe (read-only on data).

Writes `results/plan4/{dataset_manifest.json,ingestion_audit.json,pits_dedupe_audit.csv}`.
Never modifies a data file. Run with PYTHONPATH=src.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "plan4"
FILES = {
    "entries": "data/processed/entries.parquet",
    "entries_feat": "data/processed/entries_feat.parquet",
    "entries2": "data/processed/entries2.parquet",
    "laps": "data/interim/plan3/laps.parquet",
    "pits": "data/interim/plan3/pits.parquet",
    "stints": "data/interim/plan3/stints.parquet",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception as e:  # pragma: no cover
        return f"error: {e}"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "src"))
    from pitlane.data.pits import dedupe_pits  # noqa: E402

    manifest = {
        "generated": pd.Timestamp.utcnow().isoformat(),
        "git": {"head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                "status_porcelain": git("status", "--porcelain")},
        "env": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "files": {},
    }
    for name, rel in FILES.items():
        p = ROOT / rel
        manifest["files"][rel] = dict(exists=p.exists(), bytes=p.stat().st_size if p.exists() else 0,
                                      sha256=sha(p) if p.exists() else None)
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    e = pd.read_parquet(ROOT / FILES["entries"])
    audit: dict = {"entries": dict(rows=int(len(e)), races=int(e.race_id.nunique()),
                                   seasons=[int(e.season.min()), int(e.season.max())],
                                   dup_race_driver=int(e.duplicated(["race_id", "driverId"]).sum()),
                                   missing=dict(pos=int(e.pos.isna().sum()), grid=int(e.grid.isna().sum()),
                                                quali=int(e.quali_pos.isna().sum()),
                                                lineage=int(e.lineage.isna().sum())),
                                   races_per_season=e.groupby("season")["race_id"].nunique().to_dict())}
    expected = e.groupby("season")["round"].nunique().to_dict()

    for name, key in (("laps", ["season", "round", "driverId", "lap"]), ("pits", ["season", "round", "driverId", "lap", "stop"]),
                      ("stints", ["season", "round", "driverId", "stint_number"])):
        d = pd.read_parquet(ROOT / FILES[name])
        seasons = sorted(int(s) for s in d.season.unique())
        per = d.groupby("season").agg(races=("round", "nunique"), rows=("round", "size"))
        missing_races = {int(s): int(expected.get(s, 0) - per.loc[s, "races"]) if s in per.index else int(expected.get(s, 0))
                         for s in sorted(expected)}
        audit[name] = dict(rows=int(len(d)), seasons=seasons,
                           dup_on_key=int(d.duplicated([c for c in key if c in d.columns]).sum()),
                           missing_races_by_season=missing_races,
                           source_counts=d["source"].value_counts().to_dict() if "source" in d else {},
                           null_lap_time=int(d["lap_time_s"].isna().sum()) if name == "laps" else None,
                           driver_ids_unresolved=int((~d["driverId"].isin(e["driverId"])).sum()))
        if name == "laps":
            audit["laps"]["rows_per_season"] = per["rows"].to_dict()

    pits = pd.read_parquet(ROOT / FILES["pits"])
    deduped, rep = dedupe_pits(pits)
    rep.to_csv(OUT / "pits_dedupe_audit.csv", index=False)
    audit["pits"]["after_dedupe"] = dict(rows=int(len(deduped)),
                                        remaining_duplicate_keys=int(deduped.duplicated(
                                            ["season", "round", "driverId", "lap"]).sum()),
                                        null_duration=int(deduped["duration_s"].isna().sum()) if "duration_s" in deduped else None)
    audit["pits"]["dedupe_report"] = rep.to_dict("records")
    (OUT / "ingestion_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")

    print(json.dumps({k: (v if k in ("entries",) else {kk: vv for kk, vv in v.items() if kk in
                                ("rows", "seasons", "dup_on_key", "missing_races_by_season", "source_counts")})
                      for k, v in audit.items()}, indent=2, default=str))
    print("wrote", OUT / "dataset_manifest.json", OUT / "ingestion_audit.json", OUT / "pits_dedupe_audit.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
