"""Unit tests for ops/nwp_reconstruction_store.py -- the NWP-reconstruction
store's schema/merge/I-O layer and its two conversion helpers (spec 7.4.1,
section 4). All tests work against synthetic frames only.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from energy_price_forecast.data.capacity import ProductionType
from energy_price_forecast.ops.nwp_reconstruction_store import (
    NWP_STORE_COLUMNS,
    NwpStoreRow,
    _hourly_utc_index_for_local_day,
    frame_for_price_features,
    load_nwp_store,
    merge_rows,
    missing_target_days,
    rows_from_backtest_output,
    rows_to_frame,
    validate_nwp_store_frame,
    write_nwp_store,
)

_WEATHER_RUN = pd.Timestamp("2026-07-14T00:00:00", tz="UTC")
_CREATED_AT = pd.Timestamp("2026-07-15T06:00:00", tz="UTC")
_TS = pd.Timestamp("2026-07-15T05:00:00", tz="UTC")


def _row(
    *,
    timestamp_utc: pd.Timestamp = _TS,
    production_type: ProductionType = ProductionType.SOLAR,
    target_day: dt.date = dt.date(2026, 7, 15),
    cf_pred: float = 0.3,
    capacity_mw: float = 100.0,
    mw_pred: float = 30.0,
    capacity_vintage: dt.date = dt.date(2026, 9, 1),
) -> NwpStoreRow:
    return NwpStoreRow(
        timestamp_utc=timestamp_utc,
        production_type=production_type,
        target_day=target_day,
        cf_pred=cf_pred,
        capacity_mw=capacity_mw,
        mw_pred=mw_pred,
        capacity_vintage=capacity_vintage,
        weather_run_init_utc=_WEATHER_RUN,
        source="backfill",
        created_at_utc=_CREATED_AT,
    )


def _full_day_rows(
    target_day: dt.date, *, capacity_vintage: dt.date = dt.date(2026, 9, 1)
) -> list[NwpStoreRow]:
    return [
        _row(
            timestamp_utc=hour,
            production_type=target,
            target_day=target_day,
            capacity_vintage=capacity_vintage,
        )
        for target in ProductionType
        for hour in _hourly_utc_index_for_local_day(target_day)
    ]


# ---------------------------------------------------------------------------
# rows_to_frame / validate / load / write roundtrip
# ---------------------------------------------------------------------------


def test_rows_to_frame_has_expected_columns_and_types() -> None:
    frame = rows_to_frame([_row()])
    assert list(frame.columns) == list(NWP_STORE_COLUMNS)
    assert frame["timestamp_utc"].dt.tz is not None
    assert frame["weather_run_init_utc"].dt.tz is not None
    validate_nwp_store_frame(frame)  # must not raise


def test_rows_to_frame_empty_is_well_typed() -> None:
    frame = rows_to_frame([])
    assert frame.empty
    validate_nwp_store_frame(frame)


def test_validate_raises_on_missing_column() -> None:
    frame = rows_to_frame([_row()]).drop(columns=["cf_pred"])
    with pytest.raises(ValueError, match="missing required column"):
        validate_nwp_store_frame(frame)


def test_validate_raises_on_duplicate_key() -> None:
    frame = rows_to_frame([_row(), _row(cf_pred=0.9)])  # same (timestamp, production_type)
    with pytest.raises(ValueError, match="duplicate NWP-store key"):
        validate_nwp_store_frame(frame)


def test_validate_raises_on_unknown_production_type() -> None:
    frame = rows_to_frame([_row()])
    frame.loc[0, "production_type"] = "coal"
    with pytest.raises(ValueError, match="unknown production_type"):
        validate_nwp_store_frame(frame)


def test_validate_raises_on_nan_numeric_value() -> None:
    frame = rows_to_frame([_row()])
    frame.loc[0, "mw_pred"] = float("nan")
    with pytest.raises(ValueError, match="NaN mw_pred"):
        validate_nwp_store_frame(frame)


def test_write_then_load_roundtrips_exactly(tmp_path: Path) -> None:
    path = tmp_path / "nwp_reconstruction_store.csv"
    original = rows_to_frame(_full_day_rows(dt.date(2026, 7, 15)))
    write_nwp_store(original, path)

    loaded = load_nwp_store(path)

    pd.testing.assert_frame_equal(
        loaded.sort_values(["timestamp_utc", "production_type"]).reset_index(drop=True),
        original.sort_values(["timestamp_utc", "production_type"]).reset_index(drop=True),
    )


def test_load_nwp_store_returns_empty_frame_when_file_missing(tmp_path: Path) -> None:
    loaded = load_nwp_store(tmp_path / "does_not_exist.csv")
    assert loaded.empty
    validate_nwp_store_frame(loaded)


# ---------------------------------------------------------------------------
# merge_rows: append-only, idempotent, conflict detection (spec section 4.3)
# ---------------------------------------------------------------------------


def test_merge_rows_adds_genuinely_new_keys() -> None:
    existing = rows_to_frame([_row(timestamp_utc=pd.Timestamp("2026-07-15T05:00:00", tz="UTC"))])
    new = rows_to_frame([_row(timestamp_utc=pd.Timestamp("2026-07-15T06:00:00", tz="UTC"))])

    merged, n_added = merge_rows(existing, new)

    assert n_added == 1
    assert len(merged) == 2


def test_merge_rows_is_idempotent_for_an_identical_resubmission() -> None:
    existing = rows_to_frame([_row()])
    resubmitted = rows_to_frame([_row()])

    merged, n_added = merge_rows(existing, resubmitted)

    assert n_added == 0
    assert len(merged) == 1


def test_merge_rows_raises_on_a_genuine_conflict() -> None:
    existing = rows_to_frame([_row(cf_pred=0.3)])
    conflicting = rows_to_frame([_row(cf_pred=0.9)])

    with pytest.raises(ValueError, match="NWP-store conflict"):
        merge_rows(existing, conflicting)


def test_merge_rows_tolerates_float_precision_noise() -> None:
    existing = rows_to_frame([_row(cf_pred=0.3)])
    almost_identical = rows_to_frame([_row(cf_pred=0.3 + 1e-9)])

    merged, n_added = merge_rows(existing, almost_identical)

    assert n_added == 0
    assert len(merged) == 1


# ---------------------------------------------------------------------------
# missing_target_days: all-or-nothing per day (spec section 4.3)
# ---------------------------------------------------------------------------


def test_missing_target_days_reports_a_day_with_no_rows_at_all() -> None:
    existing = rows_to_frame([])
    assert missing_target_days(existing, [dt.date(2026, 7, 15)]) == [dt.date(2026, 7, 15)]


def test_missing_target_days_reports_a_partially_stored_day_as_missing() -> None:
    day = dt.date(2026, 7, 15)
    partial_rows = _full_day_rows(day)[:-1]  # one hour/series short of a full day
    existing = rows_to_frame(partial_rows)
    assert missing_target_days(existing, [day]) == [day]


def test_missing_target_days_does_not_report_a_fully_stored_day() -> None:
    day = dt.date(2026, 7, 15)
    existing = rows_to_frame(_full_day_rows(day))
    assert missing_target_days(existing, [day]) == []


def test_missing_target_days_handles_a_dst_25_hour_day() -> None:
    """2026-10-25 is the real Europe/Berlin DST fallback day (25 local
    hours) -- the all-or-nothing check must use that day's own real hour
    count, not a hardcoded 24."""
    day = dt.date(2026, 10, 25)
    assert len(_hourly_utc_index_for_local_day(day)) == 25
    existing = rows_to_frame(_full_day_rows(day))
    assert missing_target_days(existing, [day]) == []
    assert missing_target_days(rows_to_frame(_full_day_rows(day)[:-1]), [day]) == [day]


def test_missing_target_days_handles_a_dst_23_hour_day() -> None:
    """2026-03-29 is the real Europe/Berlin DST spring-forward day (23
    local hours)."""
    day = dt.date(2026, 3, 29)
    assert len(_hourly_utc_index_for_local_day(day)) == 23
    existing = rows_to_frame(_full_day_rows(day))
    assert missing_target_days(existing, [day]) == []


# ---------------------------------------------------------------------------
# rows_from_backtest_output: extraction, all-or-nothing per day
# ---------------------------------------------------------------------------


def _fake_backtest_output(day: dt.date, *, drop_last_hour: bool = False, nan_mw: bool = False):
    hours = list(_hourly_utc_index_for_local_day(day))
    if drop_last_hour:
        hours = hours[:-1]
    run_init = pd.Timestamp("2026-07-14T00:00:00", tz="UTC")
    idx = pd.MultiIndex.from_tuples(
        [(run_init, h) for h in hours], names=["run_init_utc", "valid_time_utc"]
    )
    data = {}
    for target in ProductionType:
        data[f"{target.value}_cf_pred"] = [0.3] * len(hours)
        data[f"{target.value}_capacity_mw"] = [100.0] * len(hours)
        mw_values = [30.0] * len(hours)
        if nan_mw and hours:
            mw_values[0] = float("nan")
        data[f"{target.value}_mw_pred"] = mw_values
    return pd.DataFrame(data, index=idx)


def test_rows_from_backtest_output_extracts_only_the_target_days_hours() -> None:
    day = dt.date(2026, 7, 15)
    other_day = dt.date(2026, 7, 16)
    combined_index_frames = pd.concat(
        [_fake_backtest_output(day), _fake_backtest_output(other_day)]
    )

    rows = rows_from_backtest_output(
        combined_index_frames,
        target_day=day,
        capacity_vintage=dt.date(2026, 9, 1),
        source="backfill",
        created_at_utc=_CREATED_AT,
    )

    assert len(rows) == len(_hourly_utc_index_for_local_day(day)) * len(ProductionType)
    assert all(row.target_day == day for row in rows)


def test_rows_from_backtest_output_returns_empty_for_an_incomplete_day() -> None:
    day = dt.date(2026, 7, 15)
    predictions = _fake_backtest_output(day, drop_last_hour=True)

    rows = rows_from_backtest_output(
        predictions,
        target_day=day,
        capacity_vintage=dt.date(2026, 9, 1),
        source="backfill",
        created_at_utc=_CREATED_AT,
    )

    assert rows == []


def test_rows_from_backtest_output_returns_empty_when_mw_pred_is_nan() -> None:
    day = dt.date(2026, 7, 15)
    predictions = _fake_backtest_output(day, nan_mw=True)

    rows = rows_from_backtest_output(
        predictions,
        target_day=day,
        capacity_vintage=dt.date(2026, 9, 1),
        source="backfill",
        created_at_utc=_CREATED_AT,
    )

    assert rows == []


def test_rows_from_backtest_output_carries_the_real_run_init_per_row() -> None:
    """The stored weather_run_init_utc must be each row's own recorded
    run_init -- the leakage proof downstream reads this real value, never
    a recomputed assumption (features/availability.py::
    nwp_reconstruction_for_target's own docstring)."""
    day = dt.date(2026, 7, 15)
    predictions = _fake_backtest_output(day)

    rows = rows_from_backtest_output(
        predictions,
        target_day=day,
        capacity_vintage=dt.date(2026, 9, 1),
        source="backfill",
        created_at_utc=_CREATED_AT,
    )

    assert all(
        row.weather_run_init_utc == pd.Timestamp("2026-07-14T00:00:00", tz="UTC") for row in rows
    )


# ---------------------------------------------------------------------------
# frame_for_price_features: format equivalence (spec section 4.2)
# ---------------------------------------------------------------------------


def test_frame_for_price_features_has_the_run_renewables_backtest_shape() -> None:
    day = dt.date(2026, 7, 15)
    store = rows_to_frame(_full_day_rows(day))

    composed = frame_for_price_features(store)

    assert composed.index.names == ["run_init_utc", "valid_time_utc"]
    expected_columns = {
        f"{target.value}_{suffix}"
        for target in ProductionType
        for suffix in ("cf_pred", "mw_pred", "capacity_mw")
    }
    assert set(composed.columns) == expected_columns
    assert len(composed) == len(_hourly_utc_index_for_local_day(day))


def test_frame_for_price_features_run_init_matches_the_stored_value() -> None:
    day = dt.date(2026, 7, 15)
    store = rows_to_frame(_full_day_rows(day))

    composed = frame_for_price_features(store)

    run_inits = composed.index.get_level_values("run_init_utc").unique()
    assert list(run_inits) == [_WEATHER_RUN]


def test_frame_for_price_features_empty_store_has_the_right_shape() -> None:
    composed = frame_for_price_features(rows_to_frame([]))
    assert composed.empty
    expected_columns = {
        f"{target.value}_{suffix}"
        for target in ProductionType
        for suffix in ("cf_pred", "mw_pred", "capacity_mw")
    }
    assert set(composed.columns) == expected_columns


def test_roundtrip_backtest_output_through_store_and_back_preserves_mw_pred() -> None:
    """End-to-end: native run_renewables_backtest output -> store rows ->
    composed frame must reproduce the exact mw_pred values the live/OOS
    price-feature path reads (spec section 4.2's own requirement)."""
    day = dt.date(2026, 7, 15)
    predictions = _fake_backtest_output(day)

    rows = rows_from_backtest_output(
        predictions,
        target_day=day,
        capacity_vintage=dt.date(2026, 9, 1),
        source="backfill",
        created_at_utc=_CREATED_AT,
    )
    composed = frame_for_price_features(rows_to_frame(rows))

    for target in ProductionType:
        original = predictions[f"{target.value}_mw_pred"].to_numpy()
        reconstructed = composed[f"{target.value}_mw_pred"].to_numpy()
        assert (original == reconstructed).all()
