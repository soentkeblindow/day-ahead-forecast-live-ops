"""Unit tests for scripts/run_daily_submission.py::run_renewables_step_from_store
(spec 7.4.1 section 4.7) -- the store-backed counterpart to
run_renewables_step, not yet wired into the real submission path (only the
probe path, spec section 6.1, calls it before the Umstellung). All failure
modes must fall back to the unmodified run_renewables_step, never raise
(spec section 4.7's own "Grundsatz").
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pandas as pd

from energy_price_forecast.data.capacity import ProductionType
from energy_price_forecast.ops.nwp_reconstruction_store import (
    NwpStoreRow,
    _hourly_utc_index_for_local_day,
    frame_for_price_features,
    rows_to_frame,
)
from scripts.run_daily_submission import PRICE_TRAIN_SPAN_DAYS, run_renewables_step_from_store

_TARGET_DAY = dt.date(2026, 7, 15)
_VINTAGE = dt.date(2026, 9, 1)
_RUN_INIT = pd.Timestamp("2026-07-14T00:00:00", tz="UTC")


def _day_rows(day: dt.date, *, source: Literal["backfill", "daily"] = "daily") -> list[NwpStoreRow]:
    return [
        NwpStoreRow(
            timestamp_utc=hour,
            production_type=target,
            target_day=day,
            cf_pred=0.3,
            capacity_mw=100.0,
            mw_pred=30.0,
            capacity_vintage=_VINTAGE,
            weather_run_init_utc=_RUN_INIT,
            source=source,
            created_at_utc=pd.Timestamp("2026-07-14T06:00:00", tz="UTC"),
        )
        for target in ProductionType
        for hour in _hourly_utc_index_for_local_day(day)
    ]


def _needed_days(target_day: dt.date) -> list[dt.date]:
    return list(
        pd.date_range(
            target_day - dt.timedelta(days=PRICE_TRAIN_SPAN_DAYS), target_day, freq="D"
        ).date
    )


def _fake_backtest_output(day: dt.date) -> pd.DataFrame:
    hours = list(_hourly_utc_index_for_local_day(day))
    idx = pd.MultiIndex.from_tuples(
        [(_RUN_INIT, h) for h in hours], names=["run_init_utc", "valid_time_utc"]
    )
    data = {}
    for target in ProductionType:
        data[f"{target.value}_cf_pred"] = [0.4] * len(hours)
        data[f"{target.value}_capacity_mw"] = [100.0] * len(hours)
        data[f"{target.value}_mw_pred"] = [40.0] * len(hours)
    return pd.DataFrame(data, index=idx)


def test_returns_composed_frame_directly_when_store_fully_covers_the_needed_window() -> None:
    all_rows = [row for day in _needed_days(_TARGET_DAY) for row in _day_rows(day)]
    store = rows_to_frame(all_rows)

    with (
        patch("scripts.run_daily_submission.load_nwp_store", return_value=store),
        patch("scripts.run_daily_submission.run_renewables_step") as mock_full,
        patch(
            "scripts.run_daily_submission._renewables_predictions_for_single_day"
        ) as mock_single_day,
    ):
        composed, runtime_seconds = run_renewables_step_from_store(
            pd.DataFrame(), pd.DataFrame(), _TARGET_DAY
        )

    mock_full.assert_not_called()
    mock_single_day.assert_not_called()
    assert runtime_seconds >= 0.0
    expected = frame_for_price_features(store)
    pd.testing.assert_frame_equal(composed.sort_index(), expected.sort_index())


def test_computes_only_the_missing_target_day_when_store_has_the_rest() -> None:
    training_days = _needed_days(_TARGET_DAY)[:-1]  # everything except target_day itself
    store = rows_to_frame([row for day in training_days for row in _day_rows(day)])
    fake_predictions = _fake_backtest_output(_TARGET_DAY)

    with (
        patch("scripts.run_daily_submission.load_nwp_store", return_value=store),
        patch("scripts.run_daily_submission.run_renewables_step") as mock_full,
        patch(
            "scripts.run_daily_submission.vintage_for_target_day",
            return_value=(_VINTAGE, Path("public_registry_2026-09-01.csv")),
        ),
        patch(
            "scripts.run_daily_submission._renewables_predictions_for_single_day",
            return_value=fake_predictions,
        ) as mock_single_day,
    ):
        composed, _ = run_renewables_step_from_store(pd.DataFrame(), pd.DataFrame(), _TARGET_DAY)

    mock_full.assert_not_called()
    mock_single_day.assert_called_once()
    assert mock_single_day.call_args.args[2] == _TARGET_DAY  # (df, weather, target_day, path)

    # The composed frame must include target_day's freshly-computed rows.
    target_hours = _hourly_utc_index_for_local_day(_TARGET_DAY)
    present_valid_times = composed.index.get_level_values("valid_time_utc")
    assert all(h in present_valid_times for h in target_hours)
    assert composed.loc[(_RUN_INIT, target_hours[0]), "solar_mw_pred"] == 40.0


def test_falls_back_to_full_computation_when_the_store_is_unreadable() -> None:
    df, weather = pd.DataFrame(), pd.DataFrame()
    fallback_result = (pd.DataFrame({"dummy": [1]}), 12.3)

    with (
        patch("scripts.run_daily_submission.load_nwp_store", side_effect=OSError("disk error")),
        patch(
            "scripts.run_daily_submission.run_renewables_step", return_value=fallback_result
        ) as mock_full,
    ):
        result = run_renewables_step_from_store(df, weather, _TARGET_DAY)

    mock_full.assert_called_once_with(df, weather, _TARGET_DAY)
    assert result is fallback_result


def test_falls_back_to_full_computation_on_a_schema_error_in_the_store() -> None:
    bad_store = pd.DataFrame({"not": ["the right columns"]})
    df, weather = pd.DataFrame(), pd.DataFrame()
    fallback_result = (pd.DataFrame({"dummy": [1]}), 1.0)

    with (
        patch("scripts.run_daily_submission.load_nwp_store", return_value=bad_store),
        patch(
            "scripts.run_daily_submission.run_renewables_step", return_value=fallback_result
        ) as mock_full,
    ):
        result = run_renewables_step_from_store(df, weather, _TARGET_DAY)

    mock_full.assert_called_once_with(df, weather, _TARGET_DAY)
    assert result is fallback_result


def test_falls_back_to_full_computation_when_computing_a_missing_day_raises() -> None:
    store = rows_to_frame([])  # every needed day missing
    df, weather = pd.DataFrame(), pd.DataFrame()
    fallback_result = (pd.DataFrame({"dummy": [1]}), 2.0)

    with (
        patch("scripts.run_daily_submission.load_nwp_store", return_value=store),
        patch(
            "scripts.run_daily_submission.vintage_for_target_day",
            side_effect=ValueError("no capacity-anchor vintage files found"),
        ),
        patch(
            "scripts.run_daily_submission.run_renewables_step", return_value=fallback_result
        ) as mock_full,
    ):
        result = run_renewables_step_from_store(df, weather, _TARGET_DAY)

    mock_full.assert_called_once_with(df, weather, _TARGET_DAY)
    assert result is fallback_result


def test_an_uncomputable_missing_day_returns_an_incomplete_frame_not_a_fallback() -> None:
    """A real weather-run gap (rows_from_backtest_output returns [] for
    that day) is a *data* problem, not a *store* problem -- spec section
    4.7's fallback-to-full-computation Grundsatz is about the store being
    unreadable/wrong-schema, never about a day the walk-forward itself
    could never produce (the same gap would make the unmodified
    run_renewables_step's own output incomplete for that day too). The
    existing downstream IncompleteReconstructionError check
    (features/nwp_fundamentals.py) already handles this -- excluding the
    day, falling to the next ladder row -- exactly as it does today, so
    this function must NOT fall back here; it returns the (incompletely
    covered) composed frame unchanged."""
    store = rows_to_frame([])
    df, weather = pd.DataFrame(), pd.DataFrame()
    fallback_result = (pd.DataFrame({"dummy": [1]}), 3.0)

    empty_run_init = pd.DatetimeIndex([], tz="UTC", name="run_init_utc")
    empty_valid_time = pd.DatetimeIndex([], tz="UTC", name="valid_time_utc")
    empty_predictions = pd.DataFrame(
        index=pd.MultiIndex.from_arrays([empty_run_init, empty_valid_time])
    )
    for target in ProductionType:
        empty_predictions[f"{target.value}_cf_pred"] = pd.Series(dtype="float64")
        empty_predictions[f"{target.value}_capacity_mw"] = pd.Series(dtype="float64")
        empty_predictions[f"{target.value}_mw_pred"] = pd.Series(dtype="float64")

    with (
        patch("scripts.run_daily_submission.load_nwp_store", return_value=store),
        patch(
            "scripts.run_daily_submission.vintage_for_target_day",
            return_value=(_VINTAGE, Path("public_registry_2026-09-01.csv")),
        ),
        patch(
            "scripts.run_daily_submission._renewables_predictions_for_single_day",
            return_value=empty_predictions,
        ),
        patch(
            "scripts.run_daily_submission.run_renewables_step", return_value=fallback_result
        ) as mock_full,
    ):
        composed, _ = run_renewables_step_from_store(df, weather, _TARGET_DAY)

    mock_full.assert_not_called()
    target_hours = _hourly_utc_index_for_local_day(_TARGET_DAY)
    present_valid_times = composed.index.get_level_values("valid_time_utc")
    assert not any(h in present_valid_times for h in target_hours)
