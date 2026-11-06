"""Unit tests for scripts/oos_store_job.py (spec 7.1, sections 2.2/2.3;
capacity-vintage grouping and the NWP-reconstruction store per spec 7.4.1,
sections 4.3/4.4). compute_oos_rows_for_day itself is mocked throughout
(its own tests live in tests/test_run_daily_submission.py); these tests
verify which days/rows get attempted and how the result is merged/written,
not the model fit.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from energy_price_forecast.ops.nwp_reconstruction_store import NwpStoreRow
from energy_price_forecast.ops.nwp_reconstruction_store import rows_to_frame as nwp_rows_to_frame
from energy_price_forecast.ops.oos_store import OosStoreRow, rows_to_frame
from scripts.oos_store_job import (
    DAILY_TOPUP_LOOKBACK_DAYS,
    EARLIEST_BACKFILL_DAY,
    _group_days_by_vintage,
    run_backfill,
    run_daily_topup,
)

_WEATHER_RUN = pd.Timestamp("2026-07-14T00:00:00", tz="UTC")


def _synthetic_row(target_day: dt.date, ladder_row: str) -> OosStoreRow:
    return OosStoreRow(
        target_day=target_day,
        timestamp_utc=pd.Timestamp(target_day, tz="UTC"),
        ladder_row=ladder_row,
        forecast=42.0,
        model_version="price_v1",
        weather_run_init_utc=_WEATHER_RUN,
        source="backfill",
        created_at_utc=pd.Timestamp("2026-07-15T06:00:00", tz="UTC"),
    )


def _synthetic_nwp_rows(target_day: dt.date, *, full_day: bool = False) -> list[NwpStoreRow]:
    """``full_day=True`` builds every hour of ``target_day`` for all three
    series (a genuinely "fully stored" day, per ``missing_target_days``'
    own all-or-nothing check); the default builds a single placeholder
    hour, enough for ``rows_from_backtest_output``-mocking tests that
    don't themselves exercise completeness."""
    from energy_price_forecast.data.capacity import ProductionType
    from energy_price_forecast.ops.nwp_reconstruction_store import (
        _hourly_utc_index_for_local_day,
    )

    hours = (
        list(_hourly_utc_index_for_local_day(target_day))
        if full_day
        else [pd.Timestamp(target_day, tz="UTC")]
    )
    return [
        NwpStoreRow(
            timestamp_utc=hour,
            production_type=target,
            target_day=target_day,
            cf_pred=0.1,
            capacity_mw=100.0,
            mw_pred=10.0,
            capacity_vintage=dt.date(2026, 9, 1),
            weather_run_init_utc=_WEATHER_RUN,
            source="backfill",
            created_at_utc=pd.Timestamp("2026-07-15T06:00:00", tz="UTC"),
        )
        for target in ProductionType
        for hour in hours
    ]


def test_run_backfill_computes_only_missing_days_and_writes_the_merged_result() -> None:
    day1 = dt.date(2026, 7, 1)
    day2 = dt.date(2026, 7, 2)
    existing = rows_to_frame(
        [_synthetic_row(day, row_name) for day in (day1, day2) for row_name in ("core_gas",)]
    )

    def fake_compute(df, renewables_predictions, prices_qh, target_day, *, source, only_rows=None):
        assert source == "backfill"
        return [_synthetic_row(target_day, row_name) for row_name in only_rows]

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=existing),
        patch("scripts.oos_store_job.load_nwp_store", return_value=nwp_rows_to_frame([])),
        patch("scripts.oos_store_job.assemble_price_model_inputs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_quarterhourly_prices", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_weather_runs", return_value=pd.DataFrame()),
        patch(
            "scripts.oos_store_job._renewables_predictions_for_group",
            return_value=pd.DataFrame(),
        ),
        patch(
            "scripts.oos_store_job.compute_oos_rows_for_day", side_effect=fake_compute
        ) as mock_compute,
        patch("scripts.oos_store_job.write_oos_store") as mock_write,
        patch("scripts.oos_store_job.rows_from_backtest_output", return_value=[]),
        patch("scripts.oos_store_job.write_nwp_store") as mock_write_nwp,
    ):
        report = run_backfill(start=day1, end=day2)

    # core_gas already stored for both days -- only the other two rows are
    # ever requested, for both days (spec section 2.3's per-row re-attempt).
    requested_rows = {call.kwargs["only_rows"] for call in mock_compute.call_args_list}
    assert requested_rows == {frozenset({"core_gas_loadpatch", "base"})}
    assert report.days_attempted == 2
    assert report.rows_added == 4  # 2 days x 2 missing rows
    assert report.fully_skipped_days == []
    mock_write.assert_called_once()
    mock_write_nwp.assert_not_called()  # no NWP rows produced in this test


def test_run_backfill_does_nothing_when_every_day_is_already_fully_stored() -> None:
    day = dt.date(2026, 7, 1)
    existing = rows_to_frame(
        [_synthetic_row(day, row_name) for row_name in ("core_gas", "core_gas_loadpatch", "base")]
    )
    existing_nwp = nwp_rows_to_frame(_synthetic_nwp_rows(day, full_day=True))

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=existing),
        patch("scripts.oos_store_job.load_nwp_store", return_value=existing_nwp),
        patch("scripts.oos_store_job.assemble_price_model_inputs") as mock_assemble,
        patch("scripts.oos_store_job.compute_oos_rows_for_day") as mock_compute,
        patch("scripts.oos_store_job.write_oos_store") as mock_write,
        patch("scripts.oos_store_job.write_nwp_store") as mock_write_nwp,
    ):
        report = run_backfill(start=day, end=day)

    assert report.days_attempted == 0
    assert report.rows_added == 0
    assert report.nwp_rows_added == 0
    mock_assemble.assert_not_called()
    mock_compute.assert_not_called()
    mock_write.assert_not_called()
    mock_write_nwp.assert_not_called()


def test_run_backfill_records_a_fully_skipped_day_without_failing_the_run() -> None:
    day = dt.date(2026, 7, 1)
    empty_store = rows_to_frame([])

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=empty_store),
        patch("scripts.oos_store_job.load_nwp_store", return_value=nwp_rows_to_frame([])),
        patch("scripts.oos_store_job.assemble_price_model_inputs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_quarterhourly_prices", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_weather_runs", return_value=pd.DataFrame()),
        patch(
            "scripts.oos_store_job._renewables_predictions_for_group",
            return_value=pd.DataFrame(),
        ),
        patch("scripts.oos_store_job.compute_oos_rows_for_day", return_value=[]),
        patch("scripts.oos_store_job.write_oos_store") as mock_write,
        patch("scripts.oos_store_job.rows_from_backtest_output", return_value=[]),
        patch("scripts.oos_store_job.write_nwp_store"),
    ):
        report = run_backfill(start=day, end=day)

    assert report.days_attempted == 1
    assert report.rows_added == 0
    assert report.fully_skipped_days == [day]
    mock_write.assert_not_called()


def test_run_daily_topup_covers_the_lookback_window_ending_yesterday() -> None:
    as_of = pd.Timestamp("2026-07-15T10:00:00", tz="UTC")
    empty_store = rows_to_frame([])
    seen_days: set[dt.date] = set()

    def fake_compute(df, renewables_predictions, prices_qh, target_day, *, source, only_rows=None):
        assert source == "daily"
        seen_days.add(target_day)
        return [_synthetic_row(target_day, "base")]

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=empty_store),
        patch("scripts.oos_store_job.load_nwp_store", return_value=nwp_rows_to_frame([])),
        patch("scripts.oos_store_job.assemble_price_model_inputs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_quarterhourly_prices", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_weather_runs", return_value=pd.DataFrame()),
        patch(
            "scripts.oos_store_job._renewables_predictions_for_group",
            return_value=pd.DataFrame(),
        ),
        patch("scripts.oos_store_job.compute_oos_rows_for_day", side_effect=fake_compute),
        patch("scripts.oos_store_job.write_oos_store"),
        patch("scripts.oos_store_job.rows_from_backtest_output", return_value=[]),
        patch("scripts.oos_store_job.write_nwp_store"),
    ):
        report = run_daily_topup(as_of=as_of)

    yesterday = dt.date(2026, 7, 14)
    expected_start = yesterday - dt.timedelta(days=DAILY_TOPUP_LOOKBACK_DAYS - 1)
    assert seen_days == set(pd.date_range(expected_start, yesterday, freq="D").date)
    assert report.days_attempted == DAILY_TOPUP_LOOKBACK_DAYS


# ---------------------------------------------------------------------------
# Capacity-vintage grouping (spec 7.4.1 section 4.4)
# ---------------------------------------------------------------------------


def test_group_days_by_vintage_with_one_vintage_is_a_single_group() -> None:
    """Spec 7.4.1 section 7's own test requirement: with only one vintage in
    play, grouping must be indistinguishable from today's single call."""
    days = [dt.date(2026, 7, 1), dt.date(2026, 7, 2), dt.date(2026, 7, 3)]
    one_vintage = (dt.date(2026, 9, 1), Path("public_registry_2026-09-01.csv"))

    with patch("scripts.oos_store_job.vintage_for_target_day", return_value=one_vintage):
        groups = _group_days_by_vintage(days)

    assert groups == {one_vintage: days}


def test_group_days_by_vintage_splits_into_multiple_groups() -> None:
    days = [dt.date(2026, 7, 1), dt.date(2026, 7, 2), dt.date(2026, 7, 3)]
    vintage_a = (dt.date(2026, 9, 1), Path("public_registry_2026-09-01.csv"))
    vintage_b = (dt.date(2026, 10, 6), Path("public_registry_2026-10-06.csv"))

    def fake_vintage(day: dt.date) -> tuple[dt.date, Path]:
        return vintage_a if day < dt.date(2026, 7, 3) else vintage_b

    with patch("scripts.oos_store_job.vintage_for_target_day", side_effect=fake_vintage):
        groups = _group_days_by_vintage(days)

    assert groups == {
        vintage_a: [dt.date(2026, 7, 1), dt.date(2026, 7, 2)],
        vintage_b: [dt.date(2026, 7, 3)],
    }


def test_run_backfill_calls_renewables_once_per_vintage_group() -> None:
    day1, day2, day3 = dt.date(2026, 7, 1), dt.date(2026, 7, 2), dt.date(2026, 7, 3)
    vintage_a = (dt.date(2026, 9, 1), Path("a.csv"))
    vintage_b = (dt.date(2026, 10, 6), Path("b.csv"))

    def fake_vintage(day: dt.date) -> tuple[dt.date, Path]:
        return vintage_a if day < day3 else vintage_b

    def fake_compute(df, renewables_predictions, prices_qh, target_day, *, source, only_rows=None):
        return [_synthetic_row(target_day, row_name) for row_name in only_rows]

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=rows_to_frame([])),
        patch("scripts.oos_store_job.load_nwp_store", return_value=nwp_rows_to_frame([])),
        patch("scripts.oos_store_job.assemble_price_model_inputs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_quarterhourly_prices", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_weather_runs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.vintage_for_target_day", side_effect=fake_vintage),
        patch(
            "scripts.oos_store_job._renewables_predictions_for_group",
            return_value=pd.DataFrame(),
        ) as mock_predictions,
        patch("scripts.oos_store_job.compute_oos_rows_for_day", side_effect=fake_compute),
        patch("scripts.oos_store_job.write_oos_store"),
        patch("scripts.oos_store_job.rows_from_backtest_output", return_value=[]),
        patch("scripts.oos_store_job.write_nwp_store"),
    ):
        report = run_backfill(start=day1, end=day3)

    # One call per distinct vintage group, not one per day (spec 4.4).
    assert mock_predictions.call_count == 2
    group_day_args = {tuple(call.args[2]) for call in mock_predictions.call_args_list}
    assert group_day_args == {(day1, day2), (day3,)}
    assert report.days_attempted == 3


# ---------------------------------------------------------------------------
# NWP-reconstruction store persistence (spec 7.4.1 section 4.4)
# ---------------------------------------------------------------------------


def test_run_backfill_persists_nwp_store_rows_for_a_day_price_store_already_has() -> None:
    """A day already fully present in the price-OOS-store but still
    missing from the NWP store must still trigger a renewables
    computation and get its NWP rows persisted (the two stores' own
    missingness is checked independently, spec section 4.1)."""
    day = dt.date(2026, 7, 1)
    existing_price = rows_to_frame(
        [_synthetic_row(day, row_name) for row_name in ("core_gas", "core_gas_loadpatch", "base")]
    )

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=existing_price),
        patch("scripts.oos_store_job.load_nwp_store", return_value=nwp_rows_to_frame([])),
        patch("scripts.oos_store_job.assemble_price_model_inputs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_quarterhourly_prices", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_weather_runs", return_value=pd.DataFrame()),
        patch(
            "scripts.oos_store_job._renewables_predictions_for_group",
            return_value=pd.DataFrame(),
        ),
        patch("scripts.oos_store_job.compute_oos_rows_for_day") as mock_compute,
        patch("scripts.oos_store_job.write_oos_store") as mock_write_price,
        patch(
            "scripts.oos_store_job.rows_from_backtest_output",
            return_value=_synthetic_nwp_rows(day),
        ),
        patch("scripts.oos_store_job.write_nwp_store") as mock_write_nwp,
    ):
        report = run_backfill(start=day, end=day)

    mock_compute.assert_not_called()  # price store already fully has this day
    mock_write_price.assert_not_called()
    mock_write_nwp.assert_called_once()
    assert report.nwp_rows_added == 3  # one row per ProductionType
    assert report.days_attempted == 1


def test_run_backfill_never_attempts_the_price_store_before_earliest_backfill_day() -> None:
    """Real bug found live (spec 7.4.1 Schritt 5, 2026-11-06): passing an
    NWP-Erstbefüllung --start earlier than EARLIEST_BACKFILL_DAY must not
    also ask the price-OOS-store to cover those days -- it crashed for
    real with fit_shape_profile's own "need >= 3 observations" error,
    since quarter-hourly prices don't exist that far back. The NWP store
    is still asked for the full range; only the price side is clamped."""
    early_day = EARLIEST_BACKFILL_DAY - dt.timedelta(days=30)
    late_day = EARLIEST_BACKFILL_DAY + dt.timedelta(days=1)

    with (
        patch("scripts.oos_store_job.load_oos_store", return_value=rows_to_frame([])),
        patch("scripts.oos_store_job.load_nwp_store", return_value=nwp_rows_to_frame([])),
        patch("scripts.oos_store_job.assemble_price_model_inputs", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_quarterhourly_prices", return_value=pd.DataFrame()),
        patch("scripts.oos_store_job.read_weather_runs", return_value=pd.DataFrame()),
        patch(
            "scripts.oos_store_job._renewables_predictions_for_group",
            return_value=pd.DataFrame(),
        ),
        patch("scripts.oos_store_job.compute_oos_rows_for_day", return_value=[]) as mock_compute,
        patch("scripts.oos_store_job.write_oos_store"),
        patch("scripts.oos_store_job.rows_from_backtest_output", return_value=[]),
        patch("scripts.oos_store_job.write_nwp_store"),
    ):
        report = run_backfill(start=early_day, end=late_day)

    attempted_days = {call.args[3] for call in mock_compute.call_args_list}
    assert early_day not in attempted_days
    assert late_day in attempted_days
    assert report.days_attempted == (late_day - early_day).days + 1  # NWP side covers both
