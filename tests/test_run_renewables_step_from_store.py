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
from scripts.run_daily_submission import (
    PRICE_TRAIN_SPAN_DAYS,
    RENEWABLES_TRAIN_SPAN_DAYS,
    TARGET_COLUMNS,
    _renewables_predictions_for_single_day,
    renewables_window,
    run_renewables_step_from_store,
    single_day_renewables_window,
)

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


def _wide_df_and_weather(target_day: dt.date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A df/weather pair wide enough to cover both ``renewables_window``
    and ``single_day_renewables_window`` for ``target_day`` -- lets a
    test tell which of the two ``_renewables_predictions_for_single_day``
    actually slices by."""
    full_start, full_end = renewables_window(target_day)
    hourly_index = pd.date_range(full_start - pd.Timedelta(days=1), full_end, freq="h")
    df = pd.DataFrame({col: 0.0 for col in TARGET_COLUMNS.values()}, index=hourly_index)
    run_inits = pd.date_range(full_start - pd.Timedelta(days=1), full_end, freq="D")
    weather_index = pd.MultiIndex.from_arrays(
        [run_inits, run_inits], names=["run_init_utc", "valid_time_utc"]
    )
    weather = pd.DataFrame({"dummy": 0.0}, index=weather_index)
    return df, weather


def test_single_day_window_is_narrower_than_the_full_renewables_window() -> None:
    """``single_day_renewables_window`` must drop exactly
    ``renewables_window``'s extra ``PRICE_TRAIN_SPAN_DAYS`` of history --
    that offset exists only so ``run_renewables_step`` can produce the
    price model's entire 90-day training window in one call; filling a
    single day missing from the NWP-reconstruction store never needs it."""
    full_start, full_end = renewables_window(_TARGET_DAY)
    single_start, single_end = single_day_renewables_window(_TARGET_DAY)

    assert single_end == full_end
    assert single_start - full_start == pd.Timedelta(days=PRICE_TRAIN_SPAN_DAYS)
    assert full_end - single_start == pd.Timedelta(days=RENEWABLES_TRAIN_SPAN_DAYS)


def test_renewables_predictions_for_single_day_slices_the_narrow_window_not_the_full_one() -> None:
    """Regression test for the 2026-11-07 bug: ``_renewables_predictions_
    for_single_day`` used to call ``renewables_window`` directly, so
    filling ONE missing store day silently re-ran the full ~90-fold
    walk-forward meant for ``run_renewables_step``'s own, different job --
    an As-of-Lauf measured this roughly doubling real submission runtime
    even with a fully caught-up store. This pins the actual
    ``run_renewables_backtest`` call to the narrow window."""
    df, weather = _wide_df_and_weather(_TARGET_DAY)
    expected_start, expected_end = single_day_renewables_window(_TARGET_DAY)
    full_start, _ = renewables_window(_TARGET_DAY)

    with patch(
        "scripts.run_daily_submission.run_renewables_backtest", return_value=pd.DataFrame()
    ) as mock_backtest:
        _renewables_predictions_for_single_day(
            df, weather, _TARGET_DAY, Path("public_registry_2026-09-01.csv")
        )

    mock_backtest.assert_called_once()
    target_hourly = mock_backtest.call_args.args[0]
    assert target_hourly.index.min() == expected_start
    assert target_hourly.index.max() == expected_end
    assert target_hourly.index.min() > full_start


def test_renewables_predictions_for_single_day_keeps_the_unlabeled_target_day() -> None:
    """Second regression test for the 2026-11-07 bug, found while verifying
    the fix above live: ``_renewables_predictions_for_single_day`` must
    pass ``keep_rows_for=target_day`` to ``run_renewables_backtest``, same
    as ``run_renewables_step``'s own call -- a genuine future delivery day
    has no real 14.1.D label yet, so without this the walk-forward's own
    availability filter drops target_day entirely. In the old, wide
    window that was one dropped fold among ~90 that still succeeded; in
    the new narrow (single-fold) window it is the ONLY fold, so omitting
    this argument left 0 usable folds -- which run_renewables_backtest
    treats as an error -- and silently fell back to the full, slow
    computation on every real run, defeating the point of the fix above.
    """
    df, weather = _wide_df_and_weather(_TARGET_DAY)

    with patch(
        "scripts.run_daily_submission.run_renewables_backtest", return_value=pd.DataFrame()
    ) as mock_backtest:
        _renewables_predictions_for_single_day(
            df, weather, _TARGET_DAY, Path("public_registry_2026-09-01.csv")
        )

    mock_backtest.assert_called_once()
    assert mock_backtest.call_args.kwargs["keep_rows_for"] == _TARGET_DAY
