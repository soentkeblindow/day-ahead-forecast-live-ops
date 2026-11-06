"""The NWP-reconstruction store: one row per UTC hour and renewables
series, holding the capacity-factor/MW reconstruction computed with the
information state a live run for that calendar day actually had (spec
7.4.1, section 4).

Mirrors ``ops/oos_store.py``'s own schema/merge/I-O pattern (append-only,
idempotent, a conflicting value raises rather than overwriting, atomic
write). ``scripts/oos_store_job.py`` is the only writer; the live path
(after spec section 6.3's Umstellung) only reads.

Each stored calendar day's rows are computed treating that day as if it
were itself the live target day on its own Lauftag (``capacity_vintages.
vintage_for_target_day``) -- not tied to whichever later target day's
90-day price-training window eventually consumes them as feature rows.
``target_day`` is carried for readability only; the real key is
``(timestamp_utc, production_type)``, since a UTC hour belongs to exactly
one calendar delivery day by construction.

Format equivalence (spec section 4.2): the live/OOS price-feature path
reads a ``run_renewables_backtest``-shaped frame (MultiIndex
``(run_init_utc, valid_time_utc)``, columns ``{series}_mw_pred`` etc.) via
exactly two consumers -- ``features/nwp_fundamentals.py::
build_nwp_forecast_fundamentals``/``_check_reconstruction_coverage`` --
and both touch only the three ``{series}_mw_pred`` columns (confirmed by
reading both functions, not assumed). ``frame_for_price_features`` below
reconstructs exactly that reduced shape, plus ``{series}_cf_pred``/
``{series}_capacity_mw`` (stored, cheap, unused downstream today but kept
for fidelity) -- deliberately omitting ``cf_actual``/``mw_actual``/
``is_daylight_hour``, which are backtest-only scoring columns no
live/OOS consumer reads and which the store schema was never asked to
carry (spec section 4.2's own escape hatch -- "fehlt eine Spalte, wird
sie ergänzt" -- was checked and found unnecessary, not skipped).
"""

from __future__ import annotations

import datetime as dt
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

import pandas as pd

from energy_price_forecast.config import PROJECT_ROOT
from energy_price_forecast.data.capacity import ProductionType
from energy_price_forecast.ops.windows import LOCAL_TZ, local_day_bounds

NWP_STORE_PATH: Final[Path] = PROJECT_ROOT / "logs" / "nwp_reconstruction_store.csv"

NWP_STORE_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp_utc",
    "production_type",
    "target_day",
    "cf_pred",
    "capacity_mw",
    "mw_pred",
    "capacity_vintage",
    "weather_run_init_utc",
    "source",
    "created_at_utc",
)

_KEY_COLUMNS: Final[tuple[str, ...]] = ("timestamp_utc", "production_type")

# Same role as ops/oos_store.py's _FORECAST_ATOL: a float-precision guard on
# a CSV round-trip, never a tolerance for a genuine second opinion -- an
# already-written key's value is never silently replaced (spec section 4.3).
_VALUE_ATOL: Final[float] = 1e-6

_PRODUCTION_TYPES_BY_VALUE: Final[dict[str, ProductionType]] = {
    pt.value: pt for pt in ProductionType
}


@dataclass(frozen=True)
class NwpStoreRow:
    """One (timestamp_utc, production_type) reconstruction (spec section
    4.2's field table)."""

    timestamp_utc: pd.Timestamp
    production_type: ProductionType
    target_day: dt.date
    cf_pred: float
    capacity_mw: float
    mw_pred: float
    capacity_vintage: dt.date
    weather_run_init_utc: pd.Timestamp
    source: Literal["backfill", "daily"]
    created_at_utc: pd.Timestamp

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "production_type": self.production_type.value,
            "target_day": self.target_day.isoformat(),
            "cf_pred": self.cf_pred,
            "capacity_mw": self.capacity_mw,
            "mw_pred": self.mw_pred,
            "capacity_vintage": self.capacity_vintage.isoformat(),
            "weather_run_init_utc": self.weather_run_init_utc.isoformat(),
            "source": self.source,
            "created_at_utc": self.created_at_utc.isoformat(),
        }


def rows_to_frame(rows: Iterable[NwpStoreRow]) -> pd.DataFrame:
    """The in-memory frame shape ``merge_rows``/``validate_nwp_store_frame``
    expect -- typed columns, not the CSV's string-only on-disk shape."""
    records = [
        {
            "timestamp_utc": row.timestamp_utc,
            "production_type": row.production_type.value,
            "target_day": row.target_day,
            "cf_pred": row.cf_pred,
            "capacity_mw": row.capacity_mw,
            "mw_pred": row.mw_pred,
            "capacity_vintage": row.capacity_vintage,
            "weather_run_init_utc": row.weather_run_init_utc,
            "source": row.source,
            "created_at_utc": row.created_at_utc,
        }
        for row in rows
    ]
    frame = pd.DataFrame.from_records(records, columns=list(NWP_STORE_COLUMNS))
    if frame.empty:
        return _empty_frame()
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    frame["weather_run_init_utc"] = pd.to_datetime(frame["weather_run_init_utc"], utc=True)
    frame["created_at_utc"] = pd.to_datetime(frame["created_at_utc"], utc=True)
    return frame


def _empty_frame() -> pd.DataFrame:
    frame = pd.DataFrame(columns=list(NWP_STORE_COLUMNS))
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    frame["target_day"] = frame["target_day"].astype(object)
    frame["cf_pred"] = frame["cf_pred"].astype(float)
    frame["capacity_mw"] = frame["capacity_mw"].astype(float)
    frame["mw_pred"] = frame["mw_pred"].astype(float)
    frame["capacity_vintage"] = frame["capacity_vintage"].astype(object)
    frame["weather_run_init_utc"] = pd.to_datetime(frame["weather_run_init_utc"], utc=True)
    frame["created_at_utc"] = pd.to_datetime(frame["created_at_utc"], utc=True)
    return frame


def load_nwp_store(path: Path = NWP_STORE_PATH) -> pd.DataFrame:
    """Read the on-disk store, typed. Returns an empty, correctly-typed
    frame if ``path`` does not exist yet."""
    if not path.exists():
        return _empty_frame()
    raw = pd.read_csv(path, dtype={"production_type": str, "source": str})
    raw["timestamp_utc"] = pd.to_datetime(raw["timestamp_utc"], utc=True)
    raw["target_day"] = pd.to_datetime(raw["target_day"]).dt.date
    raw["cf_pred"] = raw["cf_pred"].astype(float)
    raw["capacity_mw"] = raw["capacity_mw"].astype(float)
    raw["mw_pred"] = raw["mw_pred"].astype(float)
    raw["capacity_vintage"] = pd.to_datetime(raw["capacity_vintage"]).dt.date
    raw["weather_run_init_utc"] = pd.to_datetime(raw["weather_run_init_utc"], utc=True)
    raw["created_at_utc"] = pd.to_datetime(raw["created_at_utc"], utc=True)
    return raw[list(NWP_STORE_COLUMNS)]


def validate_nwp_store_frame(df: pd.DataFrame) -> None:
    """Raises ValueError, naming the first offending row, on: a missing
    required column, a duplicate (timestamp_utc, production_type) key, an
    unknown ``production_type``, a NaN numeric value, or a
    ``timestamp_utc``/``weather_run_init_utc`` that is not UTC-aware. Pure,
    never mutates ``df``."""
    missing_columns = [c for c in NWP_STORE_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(f"NWP-store frame is missing required column(s): {missing_columns}")

    duplicated = df.duplicated(subset=list(_KEY_COLUMNS), keep=False)
    if duplicated.any():
        first = df.loc[duplicated, list(_KEY_COLUMNS)].iloc[0]
        raise ValueError(f"duplicate NWP-store key: {dict(first)}")

    unknown_rows = df.loc[
        ~df["production_type"].isin(_PRODUCTION_TYPES_BY_VALUE), "production_type"
    ]
    if not unknown_rows.empty:
        raise ValueError(f"unknown production_type: {unknown_rows.iloc[0]!r}")

    for numeric_column in ("cf_pred", "capacity_mw", "mw_pred"):
        nan_rows = df.loc[df[numeric_column].isna(), list(_KEY_COLUMNS)]
        if not nan_rows.empty:
            raise ValueError(f"NaN {numeric_column} for key: {dict(nan_rows.iloc[0])}")

    if not df.empty:
        if pd.DatetimeIndex(df["timestamp_utc"]).tz is None:
            raise ValueError("timestamp_utc must be tz-aware (UTC)")
        if pd.DatetimeIndex(df["weather_run_init_utc"]).tz is None:
            raise ValueError("weather_run_init_utc must be tz-aware (UTC)")


def merge_rows(existing: pd.DataFrame, new_rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Idempotent merge, keyed on (timestamp_utc, production_type) (spec
    section 4.3: "es wird nur angehängt... was da ist, wird nie
    überschrieben"). A key already in ``existing`` is never overwritten;
    if ``new_rows`` disagrees with an already-stored key's own ``cf_pred``
    or ``mw_pred`` beyond float-precision noise, this raises rather than
    silently keeping either value -- the walk-forward is deterministic on
    identical inputs (same convention as ``ops/oos_store.py::merge_rows``),
    so a genuine disagreement means the inputs themselves changed and
    needs a human look, counted as a conflict (spec section 4.3), not a
    silent pick.

    Returns ``(merged, n_added)``.
    """
    validate_nwp_store_frame(new_rows)
    if existing.empty:
        return new_rows.reset_index(drop=True), len(new_rows)

    merged_keys = existing.set_index(list(_KEY_COLUMNS)).index
    new_keys = new_rows.set_index(list(_KEY_COLUMNS)).index
    overlap = new_keys.isin(merged_keys)

    if overlap.any():
        existing_by_key = existing.set_index(list(_KEY_COLUMNS))[["cf_pred", "mw_pred"]].astype(
            float
        )
        for key, (_, new_row) in zip(
            new_keys[overlap], new_rows.loc[overlap].iterrows(), strict=True
        ):
            stored = existing_by_key.loc[key]
            for column in ("cf_pred", "mw_pred"):
                if abs(float(stored[column]) - float(new_row[column])) > _VALUE_ATOL:
                    raise ValueError(
                        f"NWP-store conflict for key {key}, column {column!r}: stored "
                        f"{stored[column]!r} != new {new_row[column]!r} -- an "
                        "already-written row must never be silently overwritten"
                    )

    genuinely_new = new_rows.loc[~overlap]
    if genuinely_new.empty:
        return existing.reset_index(drop=True), 0

    merged = pd.concat([existing, genuinely_new], ignore_index=True)
    merged = merged.sort_values(list(_KEY_COLUMNS)).reset_index(drop=True)
    return merged, len(genuinely_new)


def write_nwp_store(df: pd.DataFrame, path: Path = NWP_STORE_PATH) -> None:
    """Write the full, already-merged frame to ``path`` as CSV (temp file +
    ``os.replace``, same atomicity pattern as ``ops/oos_store.py::
    write_oos_store``)."""
    validate_nwp_store_frame(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df[list(NWP_STORE_COLUMNS)].copy()
    out["timestamp_utc"] = out["timestamp_utc"].map(lambda ts: ts.isoformat())
    out["target_day"] = out["target_day"].astype(object).map(lambda d: d.isoformat())
    out["capacity_vintage"] = out["capacity_vintage"].astype(object).map(lambda d: d.isoformat())
    out["weather_run_init_utc"] = out["weather_run_init_utc"].map(lambda ts: ts.isoformat())
    out["created_at_utc"] = out["created_at_utc"].map(lambda ts: ts.isoformat())

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        out.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _hourly_utc_index_for_local_day(target_day: dt.date) -> pd.DatetimeIndex:
    """UTC hourly timestamps of one Europe/Berlin local delivery day --
    23/24/25 rows across DST (same construction as ``features/build.py::
    _hourly_utc_index_for_local_day``, reimplemented here rather than
    importing a private cross-module symbol -- both are a two-line
    derivation from ``local_day_bounds``, no logic to drift out of sync)."""
    start, end = local_day_bounds(target_day)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def missing_target_days(existing: pd.DataFrame, target_days: Iterable[dt.date]) -> list[dt.date]:
    """Which of ``target_days`` are not *fully* stored yet -- every hour of
    that local day, for all three series (spec section 4.3: one
    ``NwpStoreRow`` batch is written for a whole day at once, never
    per-series) -- so a day that only partially made it into the store on
    a prior, interrupted run is correctly re-attempted rather than treated
    as done."""
    if existing.empty:
        stored_counts: dict[dt.date, int] = {}
    else:
        stored_counts = cast("dict[dt.date, int]", existing.groupby("target_day").size().to_dict())

    out: list[dt.date] = []
    for day in target_days:
        expected = len(_hourly_utc_index_for_local_day(day)) * len(ProductionType)
        if stored_counts.get(day, 0) < expected:
            out.append(day)
    return out


def rows_from_backtest_output(
    predictions: pd.DataFrame,
    *,
    target_day: dt.date,
    capacity_vintage: dt.date,
    source: Literal["backfill", "daily"],
    created_at_utc: pd.Timestamp,
) -> list[NwpStoreRow]:
    """Extract ``target_day``'s own hours from ``run_renewables_backtest``'s
    native output (MultiIndex ``(run_init_utc, valid_time_utc)``, wide
    ``{series}_cf_pred``/``{series}_mw_pred``/``{series}_capacity_mw``
    columns) -- never the training-history hours the same call also
    produced for other days, which belong to their own day's own batch
    (spec section 4.1: the store holds one reconstruction per calendar
    day, not per walk-forward call).

    All-or-nothing per day (same convention as ``features/nwp_fundamentals.
    py::_check_reconstruction_coverage``): returns an empty list, never a
    partial one, if ``target_day`` is not fully covered (missing hour(s) or
    a NaN mw_pred) -- a day the walk-forward itself excluded (e.g. a known
    weather-run gap) must never leave a half-written, permanently
    "present-but-incomplete" row in the store (spec section 4.3: "Tage mit
    bekannt defektem Wetterlauf scheitern beim Rechnen und werden
    ausgeschlossen, wie heute")."""
    expected_hours = _hourly_utc_index_for_local_day(target_day)
    valid_time = pd.DatetimeIndex(predictions.index.get_level_values("valid_time_utc"))
    run_init = pd.DatetimeIndex(predictions.index.get_level_values("run_init_utc"))
    is_target_day = valid_time.tz_convert(LOCAL_TZ).date == target_day
    day_rows = predictions.loc[is_target_day]
    day_valid_time = valid_time[is_target_day]
    day_run_init = run_init[is_target_day]

    if sorted(day_valid_time) != sorted(expected_hours):
        return []
    mw_columns = [f"{target.value}_mw_pred" for target in ProductionType]
    if day_rows[mw_columns].isna().any().any():
        return []

    rows: list[NwpStoreRow] = []
    for target in ProductionType:
        cf_col, capacity_col, mw_col = (
            f"{target.value}_cf_pred",
            f"{target.value}_capacity_mw",
            f"{target.value}_mw_pred",
        )
        for ts, w_run_init, cf_pred, capacity_mw, mw_pred in zip(
            day_valid_time,
            day_run_init,
            day_rows[cf_col].to_numpy(),
            day_rows[capacity_col].to_numpy(),
            day_rows[mw_col].to_numpy(),
            strict=True,
        ):
            rows.append(
                NwpStoreRow(
                    timestamp_utc=ts,
                    production_type=target,
                    target_day=target_day,
                    cf_pred=float(cf_pred),
                    capacity_mw=float(capacity_mw),
                    mw_pred=float(mw_pred),
                    capacity_vintage=capacity_vintage,
                    weather_run_init_utc=w_run_init,
                    source=source,
                    created_at_utc=created_at_utc,
                )
            )
    return rows


def frame_for_price_features(store: pd.DataFrame) -> pd.DataFrame:
    """The ``run_renewables_backtest``-shaped frame
    ``build_nwp_forecast_fundamentals``/``_check_reconstruction_coverage``
    actually read (spec section 4.2): MultiIndex ``(run_init_utc,
    valid_time_utc)``, columns ``{series}_cf_pred``/``{series}_mw_pred``/
    ``{series}_capacity_mw`` per ``TARGET_COLUMNS`` series. See this
    module's own docstring for why ``cf_actual``/``mw_actual``/
    ``is_daylight_hour`` are not reconstructed -- no live/OOS consumer
    reads them."""
    if store.empty:
        empty = pd.DataFrame(
            index=pd.MultiIndex.from_arrays([[], []], names=["run_init_utc", "valid_time_utc"])
        )
        for target in ProductionType:
            empty[f"{target.value}_cf_pred"] = pd.Series(dtype="float64")
            empty[f"{target.value}_mw_pred"] = pd.Series(dtype="float64")
            empty[f"{target.value}_capacity_mw"] = pd.Series(dtype="float64")
        return empty

    frames = []
    for production_type_value, group in store.groupby("production_type"):
        target = _PRODUCTION_TYPES_BY_VALUE[cast(str, production_type_value)]
        wide = group.set_index(["weather_run_init_utc", "timestamp_utc"])[
            ["cf_pred", "mw_pred", "capacity_mw"]
        ]
        wide.index = wide.index.set_names(["run_init_utc", "valid_time_utc"])
        wide = wide.rename(
            columns={
                "cf_pred": f"{target.value}_cf_pred",
                "mw_pred": f"{target.value}_mw_pred",
                "capacity_mw": f"{target.value}_capacity_mw",
            }
        )
        frames.append(wide)

    combined = pd.concat(frames, axis=1)
    return combined.sort_index()


__all__ = [
    "NWP_STORE_COLUMNS",
    "NWP_STORE_PATH",
    "NwpStoreRow",
    "frame_for_price_features",
    "load_nwp_store",
    "merge_rows",
    "missing_target_days",
    "rows_from_backtest_output",
    "rows_to_frame",
    "validate_nwp_store_frame",
    "write_nwp_store",
]
