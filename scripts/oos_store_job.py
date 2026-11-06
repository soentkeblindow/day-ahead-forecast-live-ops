"""Backfill and daily top-up for the OOS-Store (spec 7.1, sections 2.2/2.3).

One job for both (spec section 2.3): ``--mode backfill`` runs once over a
date range, ``--mode daily`` re-attempts a short trailing window every day
so a day that failed its own viability check on a prior attempt (e.g. an
NWP outage) can still be filled in later. Both modes call the SAME
``scripts.run_daily_submission.compute_oos_rows_for_day`` per missing
(target_day, ladder_row) pair -- never a second walk-forward
implementation -- and merge the result into ``logs/oos_store.csv`` via
``energy_price_forecast.ops.oos_store``'s idempotent merge (a key already
stored is never overwritten, spec section 2.3's "ändert nichts").

This job is deliberately NOT part of ``maintain_store.yml``/``submit.yml``
and runs in its own GitHub Actions concurrency group (spec section 2.3:
"Ein Ausfall darf die Einreichung nicht verhindern") -- see
``.github/workflows/oos_store_job.yml``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import pandas as pd

from energy_price_forecast.arena.live_inputs import (
    assemble_price_model_inputs,
    read_quarterhourly_prices,
    read_weather_runs,
)
from energy_price_forecast.config import PROJECT_ROOT
from energy_price_forecast.data.capacity import CapacityExtrapolation, CapacitySource
from energy_price_forecast.data.capacity_vintages import vintage_for_target_day
from energy_price_forecast.evaluation.renewables_walkforward import (
    TARGET_COLUMNS,
    run_renewables_backtest,
)
from energy_price_forecast.ops import store
from energy_price_forecast.ops.nwp_reconstruction_store import (
    NwpStoreRow,
    load_nwp_store,
    rows_from_backtest_output,
    write_nwp_store,
)
from energy_price_forecast.ops.nwp_reconstruction_store import (
    merge_rows as nwp_merge_rows,
)
from energy_price_forecast.ops.nwp_reconstruction_store import (
    missing_target_days as nwp_missing_target_days,
)
from energy_price_forecast.ops.nwp_reconstruction_store import (
    rows_to_frame as nwp_rows_to_frame,
)
from energy_price_forecast.ops.oos_store import (
    load_oos_store,
    merge_rows,
    missing_target_days,
    rows_to_frame,
    write_oos_store,
)
from energy_price_forecast.ops.windows import LOCAL_TZ

# python scripts/oos_store_job.py puts scripts/ itself on sys.path, not the
# repo root, so `scripts` isn't importable as a package from here without
# this -- same fix run_daily_submission.py/freeze_golden_fixture.py already
# need (docs/feedback_dev_workflow.md, 2026-09-24: direct script-path
# invocation of a scripts/ module that imports another scripts/ module
# needs either this, or `python -m scripts.oos_store_job`; both are applied
# here -- this guard for direct invocation, -m in the workflow YAML for
# belt-and-braces).
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts.run_daily_submission import (  # noqa: E402
    NWP_LIVE_CHECK_DIR,
    RENEWABLES_TRAIN_SPAN_DAYS,
    compute_oos_rows_for_day,
    renewables_window,
)

logger = logging.getLogger(__name__)

# Earliest target day the backfill can actually produce a forecast for.
# Native quarter-hourly prices start 2025-09-30 22:00 UTC == 2025-10-01
# 00:00 Europe/Berlin, but models/bridge.py::fit_shape_profile's 28-day
# window (ending target_day - 1) additionally needs >= 3 real
# quarter-hourly days inside that window (min_observations=3 per cell) --
# found empirically on the first real local run: 2025-10-01 raised
# ValueError("... 0 observation(s) ... need >= 3") since its own window
# ends 2025-09-30, one day BEFORE the archive even starts. The first day
# whose 28-day window contains 3 real quarter-hourly days is 2025-10-04
# (window ending 2025-10-03 then contains exactly 2025-10-01/-02/-03).
EARLIEST_BACKFILL_DAY: Final[dt.date] = dt.date(2025, 10, 4)

# How many trailing days the daily top-up re-attempts, not just "yesterday"
# (spec section 2.3) -- a day that failed Check A/B on a prior attempt (a
# real NWP/renewables outage) may become computable once later maintenance
# fills the gap; missing_target_days() keeps re-attempting an already-filled
# day cheap (one dict lookup, no recompute).
DAILY_TOPUP_LOOKBACK_DAYS: Final[int] = 7


@dataclass
class BackfillReport:
    """What one run_backfill()/run_daily_topup() call actually did -- the
    numbers spec section 7 item 1 ("Backfill: Zeitraum, Anzahl Tage je
    Zeile, Laufzeit") and section 9's runtime Rückfrage trigger need."""

    days_attempted: int = 0
    rows_added: int = 0
    nwp_rows_added: int = 0
    fully_skipped_days: list[dt.date] = field(default_factory=list)
    runtime_seconds: float = 0.0


def _weather_for_range(start_day: dt.date, end_day: dt.date) -> pd.DataFrame:
    """Every weather run any target day in [start_day, end_day] could
    need -- read_weather_runs() called once for the whole requested
    range, not once per target day, since it is a pure disk read."""
    window_start, _ = renewables_window(start_day)
    _, window_end = renewables_window(end_day)
    local_days = pd.date_range(
        window_start.tz_convert(LOCAL_TZ).normalize(),
        window_end.tz_convert(LOCAL_TZ).normalize(),
        freq="D",
    )
    return read_weather_runs([d.date() for d in local_days])


def _group_days_by_vintage(days: list[dt.date]) -> dict[tuple[dt.date, Path], list[dt.date]]:
    """Group ``days`` by the capacity vintage each one's own Lauftag uses
    (spec 7.4.1 section 3.2/4.4) -- one ``run_renewables_backtest`` call
    per group, not per day. With only one vintage in play (the common
    case for a short daily top-up window), this degenerates to exactly
    today's single-call behavior."""
    groups: dict[tuple[dt.date, Path], list[dt.date]] = {}
    for day in days:
        key = vintage_for_target_day(day)
        groups.setdefault(key, []).append(day)
    return groups


def _renewables_predictions_for_group(
    df: pd.DataFrame, weather: pd.DataFrame, group_days: list[dt.date], anchors_path: Path
) -> pd.DataFrame:
    """One renewables walk-forward covering every day in ``group_days`` at
    once, with the one capacity vintage that group shares (spec 7.4.1
    section 4.4) -- the real optimization compute_oos_rows_for_day's own
    docstring describes: a first local backfill run measured ~1 minute per
    target day when the walk-forward was instead re-run independently per
    day (scripts.run_daily_submission.run_renewables_step's own single-day
    window), which multiplies into hours over the full backfill range for
    no benefit, since consecutive target days' 90+365-day lookback windows
    overlap almost completely. Calls run_renewables_backtest directly with
    the SAME parameters run_renewables_step itself uses (require_baseline=
    False, rolling/365-day/refit_every=1/l2/PUBLIC_REGISTRY/
    LAST_INCREMENT), plus the group's own ``anchors_path`` -- the
    identical walk-forward, just windowed over the group's own range
    instead of one day, never a second implementation.
    """
    window_start, _ = renewables_window(min(group_days))
    _, window_end = renewables_window(max(group_days))
    target_hourly = df.loc[window_start:window_end, list(TARGET_COLUMNS.values())]
    run_inits = pd.DatetimeIndex(weather.index.get_level_values("run_init_utc"))
    weather_window = weather.loc[(run_inits >= window_start) & (run_inits <= window_end)]

    return run_renewables_backtest(
        target_hourly,
        weather_window,
        window="rolling",
        train_span_days=RENEWABLES_TRAIN_SPAN_DAYS,
        refit_every=1,
        objective="l2",
        source=CapacitySource.PUBLIC_REGISTRY,
        method=CapacityExtrapolation.LAST_INCREMENT,
        anchors_path=anchors_path,
        require_baseline=False,
    )


def _run(*, target_days: list[dt.date], source: Literal["backfill", "daily"]) -> BackfillReport:
    report = BackfillReport()
    t0 = time.monotonic()

    # The price-OOS-store's own range starts no earlier than
    # EARLIEST_BACKFILL_DAY (quarter-hourly prices/fit_shape_profile's 28-day
    # window need real data that doesn't exist before it, see that constant's
    # own docstring) -- independent of how far back target_days reaches for
    # the NWP store's sake (spec 7.4.1 section 4.5's Erstbefüllung starts
    # long before EARLIEST_BACKFILL_DAY). A real crash (fit_shape_profile:
    # "0 observation(s), need >= 3") surfaced this the first time the NWP
    # Erstbefüllung's own --start was passed straight through to both stores.
    existing_price = load_oos_store()
    price_candidate_days = [d for d in target_days if d >= EARLIEST_BACKFILL_DAY]
    price_to_fill = missing_target_days(existing_price, price_candidate_days)

    existing_nwp = load_nwp_store()
    nwp_to_fill = set(nwp_missing_target_days(existing_nwp, target_days))

    renewables_needed_days = sorted(set(price_to_fill) | nwp_to_fill)
    if not renewables_needed_days:
        report.runtime_seconds = time.monotonic() - t0
        return report

    df = assemble_price_model_inputs()
    prices_qh = read_quarterhourly_prices()
    weather = _weather_for_range(min(renewables_needed_days), max(renewables_needed_days))
    created_at_utc = pd.Timestamp.now(tz="UTC")

    new_price_rows = []
    new_nwp_rows: list[NwpStoreRow] = []
    for (vintage_date, anchors_path), group_days in sorted(
        _group_days_by_vintage(renewables_needed_days).items()
    ):
        predictions = _renewables_predictions_for_group(df, weather, group_days, anchors_path)

        for target_day in sorted(group_days):
            report.days_attempted += 1

            if target_day in price_to_fill:
                rows = compute_oos_rows_for_day(
                    df,
                    predictions,
                    prices_qh,
                    target_day,
                    source=source,
                    only_rows=price_to_fill[target_day],
                )
                if rows:
                    new_price_rows.extend(rows)
                else:
                    report.fully_skipped_days.append(target_day)

            if target_day in nwp_to_fill:
                new_nwp_rows.extend(
                    rows_from_backtest_output(
                        predictions,
                        target_day=target_day,
                        capacity_vintage=vintage_date,
                        source=source,
                        created_at_utc=created_at_utc,
                    )
                )

    if new_price_rows:
        merged, n_added = merge_rows(existing_price, rows_to_frame(new_price_rows))
        write_oos_store(merged)
        report.rows_added = n_added

    if new_nwp_rows:
        nwp_merged, nwp_n_added = nwp_merge_rows(existing_nwp, nwp_rows_to_frame(new_nwp_rows))
        write_nwp_store(nwp_merged)
        report.nwp_rows_added = nwp_n_added

    report.runtime_seconds = time.monotonic() - t0
    return report


def run_backfill(*, start: dt.date = EARLIEST_BACKFILL_DAY, end: dt.date) -> BackfillReport:
    """One-time (re-runnable, idempotent) historical fill, spec section 2.3."""
    target_days = list(pd.date_range(start, end, freq="D").date)
    return _run(target_days=target_days, source="backfill")


def run_daily_topup(
    *, as_of: pd.Timestamp, lookback_days: int = DAILY_TOPUP_LOOKBACK_DAYS
) -> BackfillReport:
    """Daily maintenance pass, spec section 2.3 -- re-attempts the last
    ``lookback_days`` days, not just yesterday (see the module-level
    constant's own docstring for why)."""
    yesterday = (as_of.tz_convert(LOCAL_TZ) - pd.Timedelta(days=1)).date()
    start = yesterday - dt.timedelta(days=lookback_days - 1)
    target_days = list(pd.date_range(start, yesterday, freq="D").date)
    return _run(target_days=target_days, source="daily")


NWP_LIVE_CHECK_PATH: Final[Path] = PROJECT_ROOT / "logs" / "nwp_live_check.csv"

_NWP_LIVE_CHECK_COLUMNS: Final[tuple[str, ...]] = (
    "target_day",
    "capacity_vintage_live",
    "capacity_vintage_store",
    "max_abs_diff_wind_onshore_mw",
    "max_abs_diff_wind_offshore_mw",
    "max_abs_diff_solar_mw",
    "status",
)

# A float-precision guard on the comparison, same role as ops/oos_store.py's
# _FORECAST_ATOL -- not a tolerance for a genuine, expected divergence.
_NWP_LIVE_CHECK_ATOL_MW: Final[float] = 1e-3

_SERIES_JSON_KEYS: Final[dict[str, str]] = {
    "wind_onshore": "wind_onshore_mw",
    "wind_offshore": "wind_offshore_mw",
    "solar": "solar_mw",
}


@dataclass(frozen=True)
class NwpLiveCheckResult:
    """One target_day's comparison (spec 7.4.1 section 5.2)."""

    target_day: dt.date
    capacity_vintage_live: str | None
    capacity_vintage_store: str | None
    max_abs_diff_wind_onshore_mw: float | None
    max_abs_diff_wind_offshore_mw: float | None
    max_abs_diff_solar_mw: float | None
    status: Literal["equal", "differs", "vintage_mismatch", "store_missing"]

    def to_dict(self) -> dict[str, object]:
        return {
            "target_day": self.target_day.isoformat(),
            "capacity_vintage_live": self.capacity_vintage_live,
            "capacity_vintage_store": self.capacity_vintage_store,
            "max_abs_diff_wind_onshore_mw": self.max_abs_diff_wind_onshore_mw,
            "max_abs_diff_wind_offshore_mw": self.max_abs_diff_wind_offshore_mw,
            "max_abs_diff_solar_mw": self.max_abs_diff_solar_mw,
            "status": self.status,
        }


def compare_nwp_live_check_day(
    live_payload: dict[str, object], nwp_store: pd.DataFrame, target_day: dt.date
) -> NwpLiveCheckResult:
    """Compares one day's live-run NWP payload (``write_nwp_live_check_
    payload``'s own format) against the NWP-reconstruction store. Expected
    bitgleich after the Umstellung (spec section 6.3) -- both compute the
    same vintage the same way; a real divergence means the data changed
    between the two computations, or live/store genuinely disagree."""
    capacity_vintage_live = live_payload.get("capacity_vintage")
    store_day = nwp_store.loc[nwp_store["target_day"] == target_day]
    if store_day.empty:
        return NwpLiveCheckResult(
            target_day,
            capacity_vintage_live if isinstance(capacity_vintage_live, str) else None,
            None,
            None,
            None,
            None,
            "store_missing",
        )

    hours = live_payload.get("hours")
    hours_dict: dict[str, dict[str, float]] = hours if isinstance(hours, dict) else {}
    diffs: dict[str, float | None] = {}
    for production_type, json_key in _SERIES_JSON_KEYS.items():
        store_series = store_day.loc[store_day["production_type"] == production_type].set_index(
            "timestamp_utc"
        )["mw_pred"]
        live_series = pd.Series(
            {pd.Timestamp(ts): hour_values[json_key] for ts, hour_values in hours_dict.items()}
        )
        if len(live_series):
            live_series.index = pd.DatetimeIndex(live_series.index).tz_convert("UTC")
        common = store_series.index.intersection(live_series.index)
        diffs[production_type] = (
            float((store_series.loc[common] - live_series.loc[common]).abs().max())
            if len(common)
            else None
        )

    store_vintages = store_day["capacity_vintage"].unique()
    capacity_vintage_store = store_vintages[0].isoformat() if len(store_vintages) == 1 else None

    status: Literal["equal", "differs", "vintage_mismatch"]
    if (
        capacity_vintage_live is not None
        and capacity_vintage_store is not None
        and capacity_vintage_live != capacity_vintage_store
    ):
        status = "vintage_mismatch"
    else:
        known_diffs = [d for d in diffs.values() if d is not None]
        max_diff = max(known_diffs) if known_diffs else 0.0
        status = "equal" if max_diff <= _NWP_LIVE_CHECK_ATOL_MW else "differs"

    return NwpLiveCheckResult(
        target_day,
        capacity_vintage_live if isinstance(capacity_vintage_live, str) else None,
        capacity_vintage_store,
        diffs["wind_onshore"],
        diffs["wind_offshore"],
        diffs["solar"],
        status,
    )


def _already_checked_days(path: Path = NWP_LIVE_CHECK_PATH) -> set[dt.date]:
    if not path.exists():
        return set()
    existing = pd.read_csv(path, usecols=["target_day"])
    return set(pd.to_datetime(existing["target_day"]).dt.date)


def run_nwp_live_check(
    *,
    nwp_store: pd.DataFrame,
    live_dir: Path = NWP_LIVE_CHECK_DIR,
    output_path: Path = NWP_LIVE_CHECK_PATH,
) -> list[NwpLiveCheckResult]:
    """Spec 7.4.1 section 5.2: for every day with both a live NWP-check
    payload and NWP-store entries, but no comparison row yet, compares
    the two and appends the result -- never fails the job (spec's own
    "lässt den Job nie scheitern")."""
    if not live_dir.exists():
        return []

    already_checked = _already_checked_days(output_path)
    results: list[NwpLiveCheckResult] = []
    for path in sorted(live_dir.glob("*.json")):
        try:
            target_day = dt.date.fromisoformat(path.stem)
        except ValueError:
            continue
        if target_day in already_checked:
            continue
        live_payload = json.loads(path.read_text(encoding="utf-8"))
        results.append(compare_nwp_live_check_day(live_payload, nwp_store, target_day))

    if results:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        new_rows = pd.DataFrame([r.to_dict() for r in results])
        header = not output_path.exists()
        new_rows.to_csv(output_path, mode="a" if not header else "w", header=header, index=False)
    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["backfill", "daily"], required=True)
    parser.add_argument(
        "--start",
        type=lambda s: dt.date.fromisoformat(s),
        default=None,
        help="backfill only; defaults to EARLIEST_BACKFILL_DAY. Spec 7.4.1 section 4.5's "
        "one-off NWP-store Erstbefüllung passes an earlier date (2024-03-15) here to seed "
        "the NWP store further back than the price-OOS-store's own normal range.",
    )
    parser.add_argument(
        "--end",
        type=lambda s: dt.date.fromisoformat(s),
        default=None,
        help="backfill only; defaults to yesterday (Europe/Berlin)",
    )
    args = parser.parse_args()

    store.load_store(PROJECT_ROOT)

    if args.mode == "backfill":
        as_of = pd.Timestamp.now("UTC")
        end = args.end or (as_of.tz_convert(LOCAL_TZ) - pd.Timedelta(days=1)).date()
        report = run_backfill(start=args.start or EARLIEST_BACKFILL_DAY, end=end)
    else:
        report = run_daily_topup(as_of=pd.Timestamp.now("UTC"))

    logger.info(
        "OOS-store %s: %d day(s) attempted, %d row(s) added, %d NWP row(s) added, "
        "%d day(s) fully skipped (%s), %.1fs",
        args.mode,
        report.days_attempted,
        report.rows_added,
        report.nwp_rows_added,
        len(report.fully_skipped_days),
        ", ".join(d.isoformat() for d in report.fully_skipped_days[:10]),
        report.runtime_seconds,
    )

    # spec 7.4.1 section 5.2: pure observability, must never fail the job.
    try:
        live_check_results = run_nwp_live_check(nwp_store=load_nwp_store())
        logger.info("NWP live-check: %d new day(s) compared", len(live_check_results))
    except Exception as exc:
        logger.warning("NWP live-check failed (%s) -- skipped, not fatal", exc)

    return 0


if __name__ == "__main__":
    sys.exit(main())
