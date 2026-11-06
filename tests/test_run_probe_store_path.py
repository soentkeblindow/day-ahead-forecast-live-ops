"""Unit tests for scripts/run_daily_submission.py::run_probe_store_path
(spec 7.4.1 section 6.1, Probephase). Never raises, never writes anything
when the real submission's selected row has no NWP dependency, and never
affects the real submission on any failure.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from energy_price_forecast.arena.candidates import Candidate
from energy_price_forecast.evaluation.walkforward import Fold
from scripts.run_daily_submission import RowEvaluation, run_probe_store_path

_TARGET_DAY = dt.date(2026, 7, 15)

_CORE_GAS = Candidate(
    name="core_gas",
    rank=1,
    groups=(),
    requires_nwp=True,
    load_source="entsoe",
    measured_as="test fixture",
)
_BASE = Candidate(
    name="base", rank=3, groups=(), requires_nwp=False, load_source=None, measured_as="test fixture"
)


def _fake_fold() -> Fold:
    """A minimal real Fold -- only train_index (for last_train_day) is
    actually read by run_probe_store_path itself; the rest of the real
    walk-forward logic is mocked out in these tests."""
    train_index = pd.date_range("2026-04-17", periods=90, freq="D", tz="UTC")
    test_index = pd.date_range(_TARGET_DAY, periods=24, freq="h", tz="UTC")
    return Fold(
        delivery_day=pd.Timestamp(_TARGET_DAY, tz="Europe/Berlin"),
        train_index=train_index,
        test_index=test_index,
        gate_closure=pd.Timestamp("2026-07-14T12:00:00", tz="Europe/Berlin"),
    )


@pytest.fixture(autouse=True)
def _common_mocks():
    with (
        patch(
            "scripts.run_daily_submission.run_renewables_step_from_store",
            return_value=(pd.DataFrame(), 0.1),
        ) as mock_store_step,
        patch(
            "scripts.run_daily_submission.build_price_feature_matrix",
            return_value=(pd.DataFrame({"x": [1.0]}), set()),
        ) as mock_matrix,
    ):
        yield {"store_step": mock_store_step, "matrix": mock_matrix}


def test_skips_entirely_when_selected_has_no_nwp_dependency(tmp_path: Path) -> None:
    with patch("scripts.run_daily_submission.evaluate_ladder_row") as mock_evaluate:
        run_probe_store_path(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            _TARGET_DAY,
            _fake_fold(),
            _BASE,
            pd.Series([1.0]),
            directory=tmp_path,
        )

    mock_evaluate.assert_not_called()
    assert list(tmp_path.glob("*.json")) == []


def test_writes_the_probe_payload_and_logs_the_diff(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    probe_matrix = pd.DataFrame({"x": [1.0]})
    probe_forecast = pd.Series([10.0, 20.0])
    real_forecast = pd.Series([12.0, 19.0])

    with (
        patch(
            "scripts.run_daily_submission.evaluate_ladder_row",
            return_value=RowEvaluation(candidate=_CORE_GAS, ok=True, row_matrix=probe_matrix),
        ),
        patch(
            "scripts.run_daily_submission.fit_predict_expand",
            return_value=(probe_forecast, 10, 10),
        ),
        patch(
            "scripts.run_daily_submission.build_arena_payload",
            return_value=({"values": [10.0, 20.0]}, object()),
        ),
        caplog.at_level("INFO"),
    ):
        run_probe_store_path(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            _TARGET_DAY,
            _fake_fold(),
            _CORE_GAS,
            real_forecast,
            directory=tmp_path,
        )

    written = list(tmp_path.glob("*.json"))
    assert len(written) == 1
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload == {"values": [10.0, 20.0]}
    assert "max abs diff 2.0000" in caplog.text
    assert "mean abs diff 1.5000" in caplog.text


def test_skips_without_writing_when_target_day_is_excluded_from_the_probe_matrix(
    tmp_path: Path,
) -> None:
    with (
        patch(
            "scripts.run_daily_submission.build_price_feature_matrix",
            return_value=(pd.DataFrame({"x": [1.0]}), {_TARGET_DAY}),
        ),
        patch("scripts.run_daily_submission.evaluate_ladder_row") as mock_evaluate,
    ):
        run_probe_store_path(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            _TARGET_DAY,
            _fake_fold(),
            _CORE_GAS,
            pd.Series([1.0]),
            directory=tmp_path,
        )

    mock_evaluate.assert_not_called()
    assert list(tmp_path.glob("*.json")) == []


def test_skips_without_writing_when_the_candidate_is_not_viable_against_the_probe(
    tmp_path: Path,
) -> None:
    with patch(
        "scripts.run_daily_submission.evaluate_ladder_row",
        return_value=RowEvaluation(candidate=_CORE_GAS, ok=False, reasons=("missing column",)),
    ):
        run_probe_store_path(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            _TARGET_DAY,
            _fake_fold(),
            _CORE_GAS,
            pd.Series([1.0]),
            directory=tmp_path,
        )

    assert list(tmp_path.glob("*.json")) == []


def test_never_raises_when_something_fails_unexpectedly(tmp_path: Path) -> None:
    with patch(
        "scripts.run_daily_submission.evaluate_ladder_row", side_effect=RuntimeError("boom")
    ):
        run_probe_store_path(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            _TARGET_DAY,
            _fake_fold(),
            _CORE_GAS,
            pd.Series([1.0]),
            directory=tmp_path,
        )  # must not raise

    assert list(tmp_path.glob("*.json")) == []
