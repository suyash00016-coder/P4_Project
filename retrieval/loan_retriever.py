"""Deterministic, case-scoped synthetic loan retriever.

Security boundary: retrieves only the single synthetic loan record matching the
explicitly selected case_id via parameterized SQLite queries. Never reads or
infers case IDs from untrusted customer message text.
"""

from __future__ import annotations

import re
from pathlib import Path

from database.db import DEFAULT_DB_PATH, get_loan_by_case_id
from schemas.workflow_schemas import LoanRetrievalResult

CASE_ID_PATTERN = re.compile(r"^CASE-\d{3,}$")


def validate_case_identifier(case_id: str) -> str:
    """Validate and normalize a synthetic case_id string.

    Raises ValueError for non-string, empty, whitespace-containing, or malformed IDs.
    """
    if not isinstance(case_id, str):
        raise ValueError("case_id must be a string.")
    normalized = case_id.strip().upper()
    if not normalized or any(ch.isspace() for ch in normalized):
        raise ValueError("case_id must be a non-empty identifier without whitespace.")
    if not CASE_ID_PATTERN.match(normalized):
        raise ValueError(
            f"Malformed case_id '{case_id}'. Expected format like 'CASE-001'."
        )
    return normalized


def retrieve_loan(
    case_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> LoanRetrievalResult:
    """Retrieve at most one synthetic loan record strictly scoped to case_id."""
    normalized_case_id = validate_case_identifier(case_id)
    record = get_loan_by_case_id(normalized_case_id, db_path=db_path)

    if record is None:
        return LoanRetrievalResult(
            case_id=normalized_case_id,
            found=False,
            record=None,
            source_id=None,
            message=f"No synthetic loan record found for {normalized_case_id}.",
        )

    return LoanRetrievalResult(
        case_id=normalized_case_id,
        found=True,
        record=record,
        source_id=f"LOAN-{record.case_id}",
        message=f"Synthetic loan record retrieved for {normalized_case_id}.",
    )
