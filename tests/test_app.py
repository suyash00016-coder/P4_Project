"""Tests for Phase 1 Streamlit application import, validation, and startup."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import app as p4_app

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_import_and_intake_validation() -> None:
    p4_app.ensure_seeded_database()

    valid, error = p4_app.validate_intake_submission(
        case_id="CASE-010",
        customer_message="I paid my instalment, but it still shows overdue.",
    )
    assert error is None
    assert valid is not None
    assert valid.case_id == "CASE-010"

    invalid, err_msg = p4_app.validate_intake_submission(
        case_id="CASE-999",
        customer_message="Valid complaint message for unknown case.",
    )
    assert invalid is None
    assert err_msg is not None and "Unknown synthetic case_id" in err_msg


def test_streamlit_app_startup_and_form_flow() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert any("Project 4" in title.value for title in at.title)
    assert any("Synthetic Data" in w.value or "Educational Prototype Disclaimer" in w.value for w in at.warning)
    assert any("NOT implemented" in info.value for info in at.info)

    # Submit invalid empty message first
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1

    # Submit valid complaint message
    at.text_area[0].input("I paid my instalment, but it still shows overdue.")
    at.button[0].click().run()
    assert not at.exception
    assert any("Intake validated" in s.value for s in at.success)
