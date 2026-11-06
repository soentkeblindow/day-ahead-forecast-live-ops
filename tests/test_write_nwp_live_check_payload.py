"""Unit tests for scripts/run_daily_submission.py::write_nwp_live_check_payload
(spec 7.4.1 section 5.1).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from energy_price_forecast.data.capacity import ProductionType
from energy_price_forecast.ops.windows import local_day_bounds
from scripts.run_daily_submission import write_nwp_live_check_payload

_TARGET_DAY = dt.date(2026, 7, 15)
_RUN_INIT = pd.Timestamp("2026-07-14T00:00:00", tz="UTC")


def _predictions_for_day(day: dt.date) -> pd.DataFrame:
    """24 real Europe/Berlin-local hours for ``day`` (no DST edge in July),
    expressed as their own UTC timestamps -- not a naive UTC-midnight
    range, which would straddle the local day boundary."""
    start, end = local_day_bounds(day)
    valid_times = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
    hours = len(valid_times)
    idx = pd.MultiIndex.from_tuples(
        [(_RUN_INIT, vt) for vt in valid_times], names=["run_init_utc", "valid_time_utc"]
    )
    data = {}
    for target in ProductionType:
        data[f"{target.value}_mw_pred"] = [10.0] * hours
    return pd.DataFrame(data, index=idx)


def test_writes_one_file_with_the_expected_fields(tmp_path: Path) -> None:
    predictions = _predictions_for_day(_TARGET_DAY)

    with patch(
        "scripts.run_daily_submission.vintage_matching_file", return_value=dt.date(2026, 9, 1)
    ):
        path = write_nwp_live_check_payload(predictions, _TARGET_DAY, directory=tmp_path)

    assert path is not None
    assert path == tmp_path / f"{_TARGET_DAY.isoformat()}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["target_day"] == _TARGET_DAY.isoformat()
    assert payload["capacity_vintage"] == "2026-09-01"
    assert payload["weather_run_init_utc"] == _RUN_INIT.isoformat()
    assert len(payload["hours"]) == 24
    first_hour = next(iter(payload["hours"].values()))
    assert first_hour == {"wind_onshore_mw": 10.0, "wind_offshore_mw": 10.0, "solar_mw": 10.0}


def test_overwrites_an_earlier_same_day_file(tmp_path: Path) -> None:
    with patch("scripts.run_daily_submission.vintage_matching_file", return_value=None):
        write_nwp_live_check_payload(
            _predictions_for_day(_TARGET_DAY), _TARGET_DAY, directory=tmp_path
        )
        path = write_nwp_live_check_payload(
            _predictions_for_day(_TARGET_DAY), _TARGET_DAY, directory=tmp_path
        )

    assert path is not None
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_capacity_vintage_is_null_when_no_vintage_matches(tmp_path: Path) -> None:
    with patch("scripts.run_daily_submission.vintage_matching_file", return_value=None):
        path = write_nwp_live_check_payload(
            _predictions_for_day(_TARGET_DAY), _TARGET_DAY, directory=tmp_path
        )

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["capacity_vintage"] is None


def test_returns_none_when_target_day_has_no_rows(tmp_path: Path) -> None:
    predictions = _predictions_for_day(dt.date(2026, 7, 16))  # a different day entirely

    path = write_nwp_live_check_payload(predictions, _TARGET_DAY, directory=tmp_path)

    assert path is None
    assert list(tmp_path.glob("*.json")) == []


def test_never_raises_and_returns_none_on_a_malformed_predictions_frame(tmp_path: Path) -> None:
    broken = pd.DataFrame({"not_the_right_columns": [1, 2, 3]})

    path = write_nwp_live_check_payload(broken, _TARGET_DAY, directory=tmp_path)

    assert path is None
