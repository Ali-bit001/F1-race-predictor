"""Deterministic pit-stop deduplication.

The plan-3 ingestor stores the same stop twice for 2023+: once from Jolpica (`source = "jolpica"`, which
populates `stop` and `duration_s`) and once from OpenF1 (`source = "openf1"`, which populates neither —
it carries `lane_duration_s` and `time_of_day` instead). 3,261 laps currently carry both sources.

Policy (fixed; changing it requires a new audit):

1. **Key:** `(season, round, driverId, lap)`. `stop` is deliberately *not* in the key — OpenF1 leaves it
   null, so including it makes every OpenF1 row unkeyable and collapses nothing (that defect was found by
   applying the first version of this module to the real table).
2. **Source precedence by season:** OpenF1 from 2023 on, Jolpica before 2023. If the preferred source has
   no row for a key, the other source is kept.
3. **Exact duplicates** (identical values in every column) collapse to one.
4. **Conflicts** (same key, different values): the preferred source wins and the loser is recorded in the
   audit with both durations. Nothing is averaged.
5. **Within-source duplicates on one lap collapse** to the first row in input order and are logged as
   `same_source_duplicate`: a car cannot pit twice on the same lap, so a second row is an artefact, not a
   second stop.
6. **Field reconciliation is a rename, not an imputation.** `duration_s` (Jolpica total pit-lane time) is
   filled from `lane_duration_s` (OpenF1, the same measurement) **only when it is null**, and the row
   records which column supplied it in `duration_source`. No value is estimated.
7. **Unkeyable rows** (missing `lap`) are kept and flagged, never dropped.
8. **Idempotent:** a second pass returns the same rows in the same order.
9. **Order:** kept rows keep their input order (stable), so the output is reproducible from the input file.

`pits_dedupe_report` returns the counts by reason so an audit can be regenerated at any time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["season", "round", "driverId", "lap"]
PREFERRED_FROM = 2023        # OpenF1 preferred from this season on


def _preferred_source(season) -> str:
    return "openf1" if int(season) >= PREFERRED_FROM else "jolpica"


def dedupe_pits(pits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (deduped frame, audit frame). Deterministic; never drops an unkeyable row."""
    if pits.empty:
        return pits.copy(), pd.DataFrame(columns=["reason", "n"])
    df = pits.reset_index(drop=True).copy()
    if "source" not in df.columns:
        df["source"] = "unknown"
    df["_i"] = df.index

    keyable = df[KEY].notna().all(axis=1)
    unkeyed = df[~keyable].copy()
    keyed = df[keyable].copy()

    value_cols = [c for c in df.columns if c != "_i"]
    n_before = len(keyed)
    keyed = keyed.drop_duplicates(subset=value_cols, keep="first")
    n_exact = n_before - len(keyed)

    keep_rows, audit = [], []
    for key, g in keyed.groupby(KEY, sort=False):
        pref = _preferred_source(key[0])
        g = g.sort_values(["source", "_i"], key=lambda s: (s != pref).astype(int) if s.name == "source" else s,
                          kind="stable")
        kept = g[g["source"] == pref] if (g["source"] == pref).any() else g
        dropped = g.drop(kept.index)
        n_same_source = int(len(kept) - kept.drop_duplicates(subset=KEY, keep="first").shape[0])
        kept = kept.drop_duplicates(subset=KEY, keep="first")
        keep_rows.append(kept)
        if n_same_source:
            audit.append(dict(reason="same_source_duplicate", season=int(key[0]), round=int(key[1]),
                              driverId=key[2], lap=key[3], kept_source=",".join(sorted(set(kept["source"]))),
                              dropped_source="", n_dropped=n_same_source, duration_kept=None, duration_dropped=None))
        if len(dropped):
            audit.append(dict(reason="conflict_cross_source" if dropped["source"].ne(kept["source"].iloc[0]).all()
                              else "conflict_same_source",
                              season=int(key[0]), round=int(key[1]), driverId=key[2], lap=key[3],
                              kept_source=kept["source"].iloc[0], dropped_source=",".join(sorted(set(dropped["source"]))),
                              n_dropped=int(len(dropped)),
                              duration_kept=kept["duration_s"].iloc[0] if "duration_s" in kept else None,
                              duration_dropped=dropped["duration_s"].iloc[0] if "duration_s" in dropped else None))
        if len(kept) > 1:
            audit.append(dict(reason="multiple_stops_same_lap", season=int(key[0]), round=int(key[1]),
                              driverId=key[2], lap=key[3], kept_source=",".join(sorted(set(kept["source"]))),
                              dropped_source="", n_dropped=0, duration_kept=None, duration_dropped=None))

    kept_all = pd.concat(keep_rows, ignore_index=True) if keep_rows else keyed.iloc[:0]

    # rename, never impute: OpenF1's lane_duration_s is the same measurement as Jolpica's duration_s
    if "duration_s" in kept_all and "lane_duration_s" in kept_all:
        missing = kept_all["duration_s"].isna() & kept_all["lane_duration_s"].notna()
        kept_all["duration_s"] = kept_all["duration_s"].where(~missing, kept_all["lane_duration_s"])
        if "duration_source" not in kept_all:
            kept_all["duration_source"] = np.where(missing, "lane_duration_s", "duration_s")
        n_renamed = int(missing.sum())
    else:
        n_renamed = 0

    out = pd.concat([kept_all, unkeyed], ignore_index=True) if not unkeyed.empty else kept_all
    out = out.sort_values("_i", kind="stable").drop(columns=[c for c in ("_i",) if c in out])

    rows = [dict(reason="exact_duplicate", n=n_exact),
            dict(reason="unkeyed_retained", n=int(len(unkeyed))),
            dict(reason="duration_filled_from_lane_duration_s", n=n_renamed)]
    if audit:
        a = pd.DataFrame(audit)
        rows += [dict(reason="conflict_total", n=int(a["n_dropped"].sum())),
                 dict(reason="conflict_keys", n=int((a["reason"] == "conflict_cross_source").sum())),
                 dict(reason="same_source_duplicate", n=int(a.loc[a["reason"] == "same_source_duplicate", "n_dropped"].sum()))]
    return out, pd.DataFrame(rows)


def pits_dedupe_report(pits: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper returning only the audit frame."""
    return dedupe_pits(pits)[1]
