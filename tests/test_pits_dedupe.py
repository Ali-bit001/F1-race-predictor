"""Pit-stop deduplication: policy, conflicts, missing fields, idempotency (plan-4 closure condition 3).

The real table's shapes are the test fixtures' subject: OpenF1 rows have `stop = NaN` and
`duration_s = NaN` but a `lane_duration_s`; Jolpica rows have `stop` and `duration_s`. That is why the key
excludes `stop` and why `duration_s` is filled from `lane_duration_s` as a rename, not an estimate.
"""
import numpy as np
import pandas as pd
import pytest

from pitlane.data.pits import dedupe_pits, pits_dedupe_report

COLS = ["season", "round", "driverId", "lap", "stop", "duration_s", "lane_duration_s", "source"]


def _pits(rows):
    return pd.DataFrame(rows, columns=COLS)


def test_exact_duplicates_collapse():
    df = _pits([
        [2024, 1, "ver", 12, 1, 22.5, np.nan, "jolpica"],
        [2024, 1, "ver", 12, 1, 22.5, np.nan, "jolpica"],
    ])
    out, rep = dedupe_pits(df)
    assert len(out) == 1
    assert rep.set_index("reason").loc["exact_duplicate", "n"] == 1


def test_cross_source_pair_collapses_when_openf1_has_no_stop():
    """The real 2023+ shape: OpenF1 has stop = NaN, so the key must not contain `stop`."""
    df = _pits([
        [2024, 1, "ver", 12, 1, 22.5, np.nan, "jolpica"],
        [2024, 1, "ver", 12, np.nan, np.nan, 22.9, "openf1"],
    ])
    out, rep = dedupe_pits(df)
    assert len(out) == 1
    assert out.iloc[0]["source"] == "openf1"
    assert out.iloc[0]["duration_s"] == 22.9                  # renamed from lane_duration_s
    assert out.iloc[0]["duration_source"] == "lane_duration_s"
    assert rep.set_index("reason").loc["conflict_total", "n"] == 1


def test_prefers_jolpica_before_2023():
    df = _pits([
        [2021, 5, "ham", 20, 2, 21.1, np.nan, "jolpica"],
        [2021, 5, "ham", 20, np.nan, np.nan, 21.4, "openf1"],
    ])
    out, _ = dedupe_pits(df)
    assert len(out) == 1 and out.iloc[0]["source"] == "jolpica" and out.iloc[0]["duration_s"] == 21.1


def test_conflicting_durations_are_logged_not_averaged():
    df = _pits([
        [2024, 3, "nor", 30, 1, 20.0, 20.2, "openf1"],
        [2024, 3, "nor", 30, 1, 25.0, np.nan, "jolpica"],
    ])
    out, _ = dedupe_pits(df)
    assert out.iloc[0]["duration_s"] == 20.0
    assert out.iloc[0]["duration_s"] != pytest.approx(22.5)


def test_preferred_source_missing_falls_back():
    df = _pits([[2024, 2, "ham", 10, 1, 23.3, np.nan, "jolpica"]])
    out, _ = dedupe_pits(df)
    assert len(out) == 1 and out.iloc[0]["source"] == "jolpica"


def test_unkeyable_rows_are_kept_and_flagged():
    df = _pits([
        [2024, 1, "ver", np.nan, 1, 22.5, np.nan, "openf1"],
        [2024, 1, "ver", 12, 1, 22.5, np.nan, "openf1"],
    ])
    out, rep = dedupe_pits(df)
    assert len(out) == 2                                      # missing lap is not a reason to drop
    assert rep.set_index("reason").loc["unkeyed_retained", "n"] == 1


def test_missing_stop_is_not_unkeyable():
    df = _pits([[2024, 1, "ver", 12, np.nan, np.nan, 22.0, "openf1"]])
    out, rep = dedupe_pits(df)
    assert len(out) == 1
    assert rep.set_index("reason").loc["unkeyed_retained", "n"] == 0


def test_idempotent_and_order_preserving():
    df = _pits([
        [2024, 1, "ver", 12, 1, 22.5, np.nan, "jolpica"],
        [2024, 1, "ver", 12, np.nan, np.nan, 22.9, "openf1"],
        [2024, 1, "ham", 14, np.nan, np.nan, 21.0, "openf1"],
        [2023, 2, "lec", 5, 1, 24.0, np.nan, "jolpica"],
    ])
    once, _ = dedupe_pits(df)
    twice, _ = dedupe_pits(once)
    assert once.reset_index(drop=True).equals(twice.reset_index(drop=True))
    assert list(once["driverId"]) == ["ver", "ham", "lec"]


def test_no_duplicate_keys_remain():
    df = _pits([
        [2024, 1, "ver", 12, 1, 22.5, np.nan, "jolpica"],
        [2024, 1, "ver", 12, np.nan, np.nan, 22.9, "openf1"],
        [2024, 1, "ver", 12, np.nan, np.nan, 22.7, "openf1"],
    ])
    out, _ = dedupe_pits(df)
    assert not out.duplicated(["season", "round", "driverId", "lap"]).any()


def test_empty_frame():
    out, rep = dedupe_pits(_pits([]))
    assert out.empty and "reason" in rep.columns


def test_report_shape():
    rep = pits_dedupe_report(_pits([[2024, 1, "ver", 12, 1, 22.5, np.nan, "openf1"]]))
    assert set(["reason", "n"]).issubset(rep.columns)
