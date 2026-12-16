"""Tests for SQLite initialization, idempotent seeding, and case retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from database.db import (
    DEFAULT_LOANS_PATH,
    get_loan_by_case_id,
    init_db,
    list_case_ids,
    list_tables,
    load_synthetic_loans,
    seed_synthetic_loans,
)


def test_sqlite_initialization_creates_expected_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test_init.db"
    init_db(db_path)

    tables = list_tables(db_path)
    assert tables == ["audit_events", "synthetic_loans", "workflow_runs"]


def test_seed_synthetic_loans_and_prevent_duplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "test_seed.db"

    first_run = seed_synthetic_loans(db_path=db_path, json_path=DEFAULT_LOANS_PATH)
    assert 20 <= first_run["loaded"] <= 40
    assert first_run["inserted"] == first_run["loaded"]
    assert first_run["total"] == first_run["loaded"]

    second_run = seed_synthetic_loans(db_path=db_path, json_path=DEFAULT_LOANS_PATH)
    assert second_run["loaded"] == first_run["loaded"]
    assert second_run["inserted"] == 0
    assert second_run["total"] == first_run["loaded"]


def test_load_synthetic_loans_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    source = json.loads(DEFAULT_LOANS_PATH.read_text(encoding="utf-8"))
    duplicated = [
        source[0],
        {
            **source[1],
            "case_id": source[0]["case_id"],
        },
    ]
    bad_json = tmp_path / "dup_loans.json"
    bad_json.write_text(json.dumps(duplicated), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_synthetic_loans(bad_json)


def test_case_specific_loan_retrieval(tmp_path: Path) -> None:
    db_path = tmp_path / "test_retrieval.db"
    seed_synthetic_loans(db_path=db_path, json_path=DEFAULT_LOANS_PATH)

    case_ids = list_case_ids(db_path=db_path)
    assert "CASE-010" in case_ids

    loan = get_loan_by_case_id(" case-010 ", db_path=db_path)
    assert loan is not None
    assert loan.case_id == "CASE-010"
    assert loan.synthetic_loan_id == "LOAN-SYN-010"
    assert loan.payment_status == "pending"


def test_invalid_case_handling(tmp_path: Path) -> None:
    db_path = tmp_path / "test_invalid.db"
    seed_synthetic_loans(db_path=db_path, json_path=DEFAULT_LOANS_PATH)

    assert get_loan_by_case_id("CASE-999", db_path=db_path) is None

    with pytest.raises(ValueError):
        get_loan_by_case_id("", db_path=db_path)

    with pytest.raises(ValueError):
        get_loan_by_case_id("CASE 010", db_path=db_path)
