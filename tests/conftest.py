"""Session-wide test fixtures.

Spec 7.4.1 section 5.1/6.1 added two new side-effecting writes inside
``scripts.run_daily_submission.run_submission_for_day`` itself (the
NWP-live-check payload and, from section 6.1 on, the probe-store shadow
payload) -- unlike the final arena-payload write (``PAYLOADS_DIR``,
already overridden per-test across the existing suite via
``patch("scripts.run_daily_submission.PAYLOADS_DIR", tmp_path)``), these
fire much earlier in the function, on far more of the existing test
scenarios that exercise the NWP-usable path. Retrofitting every one of
those pre-existing tests individually would be a large, unrelated change;
this one autouse fixture redirects both locations to a throwaway
directory for every test by default, so a test suite run never writes
real files into the tracked ``logs/submission_payloads/`` tree. A test
that specifically cares about this write path still overrides it
explicitly (e.g. via its own ``patch(...)``), which takes effect for that
test same as always.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _redirect_nwp_payload_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import run_daily_submission

    monkeypatch.setattr(run_daily_submission, "NWP_LIVE_CHECK_DIR", tmp_path / "nwp_live_check")
    monkeypatch.setattr(run_daily_submission, "PROBE_STORE_PAYLOADS_DIR", tmp_path / "probe_store")
