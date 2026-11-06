"""Unit tests for scripts/oos_store_job.py's NWP-live-check (spec 7.4.1
section 5.2) -- compare_nwp_live_check_day and run_nwp_live_check.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from energy_price_forecast.data.capacity import ProductionType
from energy_price_forecast.ops.nwp_reconstruction_store import (
    NwpStoreRow,
    rows_to_frame,
)
from scripts.oos_store_job import compare_nwp_live_check_day, run_nwp_live_check

_TARGET_DAY = dt.date(2026, 7, 15)
_VINTAGE = dt.date(2026, 9, 1)
_RUN_INIT = pd.Timestamp("2026-07-14T00:00:00", tz="UTC")
_HOUR = pd.Timestamp("2026-07-15T05:00:00", tz="UTC")


def _store_frame(
    *, mw: float = 30.0, vintage: dt.date = _VINTAGE, day: dt.date = _TARGET_DAY
) -> pd.DataFrame:
    rows = [
        NwpStoreRow(
            timestamp_utc=_HOUR,
            production_type=target,
            target_day=day,
            cf_pred=0.3,
            capacity_mw=100.0,
            mw_pred=mw,
            capacity_vintage=vintage,
            weather_run_init_utc=_RUN_INIT,
            source="daily",
            created_at_utc=pd.Timestamp("2026-07-15T06:00:00", tz="UTC"),
        )
        for target in ProductionType
    ]
    return rows_to_frame(rows)


def _live_payload(*, mw: float = 30.0, vintage: str | None = "2026-09-01") -> dict[str, object]:
    return {
        "target_day": _TARGET_DAY.isoformat(),
        "ladder_row": "row1_row2",
        "weather_run_init_utc": _RUN_INIT.isoformat(),
        "capacity_vintage": vintage,
        "created_at_utc": "2026-07-15T06:00:00+00:00",
        "hours": {
            _HOUR.isoformat(): {
                "wind_onshore_mw": mw,
                "wind_offshore_mw": mw,
                "solar_mw": mw,
            }
        },
    }


def test_store_missing_when_no_store_rows_for_the_day() -> None:
    result = compare_nwp_live_check_day(_live_payload(), rows_to_frame([]), _TARGET_DAY)
    assert result.status == "store_missing"
    assert result.capacity_vintage_store is None


def test_equal_when_live_and_store_match_within_tolerance() -> None:
    result = compare_nwp_live_check_day(_live_payload(mw=30.0), _store_frame(mw=30.0), _TARGET_DAY)
    assert result.status == "equal"
    assert result.max_abs_diff_wind_onshore_mw == 0.0


def test_differs_when_values_diverge_beyond_tolerance() -> None:
    result = compare_nwp_live_check_day(_live_payload(mw=30.0), _store_frame(mw=35.0), _TARGET_DAY)
    assert result.status == "differs"
    assert result.max_abs_diff_wind_onshore_mw == 5.0


def test_vintage_mismatch_takes_priority_over_a_value_comparison() -> None:
    result = compare_nwp_live_check_day(
        _live_payload(mw=30.0, vintage="2026-09-02"),
        _store_frame(mw=30.0, vintage=dt.date(2026, 9, 1)),
        _TARGET_DAY,
    )
    assert result.status == "vintage_mismatch"


def test_unknown_live_vintage_does_not_force_a_mismatch() -> None:
    """The live side's vintage can be None (e.g. vintage_matching_file
    found no match) -- that is not itself evidence of a mismatch, just
    missing information; the value comparison still applies."""
    result = compare_nwp_live_check_day(
        _live_payload(mw=30.0, vintage=None), _store_frame(mw=30.0), _TARGET_DAY
    )
    assert result.status == "equal"


def test_run_nwp_live_check_skips_already_checked_days(tmp_path: Path) -> None:
    live_dir = tmp_path / "nwp"
    live_dir.mkdir()
    (live_dir / f"{_TARGET_DAY.isoformat()}.json").write_text(
        json.dumps(_live_payload()), encoding="utf-8"
    )
    output_path = tmp_path / "nwp_live_check.csv"
    output_path.write_text("target_day,status\n2026-07-15,equal\n", encoding="utf-8")

    results = run_nwp_live_check(
        nwp_store=_store_frame(), live_dir=live_dir, output_path=output_path
    )

    assert results == []


def test_run_nwp_live_check_appends_a_new_row_and_writes_the_header_once(tmp_path: Path) -> None:
    live_dir = tmp_path / "nwp"
    live_dir.mkdir()
    (live_dir / f"{_TARGET_DAY.isoformat()}.json").write_text(
        json.dumps(_live_payload(mw=30.0)), encoding="utf-8"
    )
    output_path = tmp_path / "nwp_live_check.csv"

    results = run_nwp_live_check(
        nwp_store=_store_frame(mw=30.0), live_dir=live_dir, output_path=output_path
    )

    assert len(results) == 1
    assert results[0].status == "equal"
    written = pd.read_csv(output_path)
    assert len(written) == 1
    assert written.iloc[0]["target_day"] == _TARGET_DAY.isoformat()

    # A second run with nothing new must not duplicate the row.
    results_again = run_nwp_live_check(
        nwp_store=_store_frame(mw=30.0), live_dir=live_dir, output_path=output_path
    )
    assert results_again == []
    assert len(pd.read_csv(output_path)) == 1


def test_run_nwp_live_check_returns_empty_list_when_live_dir_does_not_exist(tmp_path: Path) -> None:
    results = run_nwp_live_check(
        nwp_store=_store_frame(),
        live_dir=tmp_path / "does_not_exist",
        output_path=tmp_path / "nwp_live_check.csv",
    )
    assert results == []
