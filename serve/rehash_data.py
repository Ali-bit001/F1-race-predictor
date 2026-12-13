"""Rewrite `serve/data/MANIFEST.sha256` from the bytes currently in `serve/data`.

    python serve/rehash_data.py           # from the repo root

The manifest is over raw bytes (no line-ending normalisation), because its job is to prove that the image a cloud
builder produced carries exactly the data the predictions were validated against. Run it after copying a fresh
snapshot in; `sha256sum -c serve/data/MANIFEST.sha256` verifies afterwards.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

FILES = [
    "processed/entries2.parquet",
    "processed/latent_strengths.parquet",
    "interim/plan3/laps.parquet",
    "interim/plan3/pits.parquet",
    "external/circuits.csv",
    "external/lineage.csv",
    "external/power_units.csv",
    "external/scheduled_laps.csv",
]

HEADER = """# SHA-256 of the exact bytes shipped to the prediction service (raw, no line-ending normalisation).
# Verify from serve/data/:  sha256sum -c MANIFEST.sha256
# These copies are byte-identical to the research repo's working tree at snapshot time:
#   data/processed/entries2.parquet, data/processed/latent_strengths.parquet,
#   data/interim/plan3/laps.parquet, data/interim/plan3/pits.parquet, data/external/*.csv
# See README.md for the relation to methodologies/P3_final/FREEZE.md."""


def main() -> int:
    rows, missing = [], []
    for rel in FILES:
        path = DATA / rel
        if not path.exists():
            missing.append(rel)
            continue
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
    if missing:
        print(f"missing (snapshot incomplete): {', '.join(missing)}")
        return 1
    (DATA / "MANIFEST.sha256").write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    print(f"wrote {DATA / 'MANIFEST.sha256'} with {len(rows)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
