"""SQLite initialization, idempotent seeding, case lookup, and workflow/audit persistence."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from database.models import (
    ALL_TABLE_STATEMENTS,
    AUDIT_EVENTS_TABLE_SQL,
    WORKFLOW_RUNS_TABLE_SQL,
)
from schemas.workflow_schemas import SyntheticLoanRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "p4_workflow.db"
DEFAULT_LOANS_PATH = PROJECT_ROOT / "data" / "synthetic_loans.json"


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row factory and foreign keys enabled, closing on exit."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def _migrate_workflow_runs_if_needed(conn: sqlite3.Connection) -> None:
    """Upgrade earlier workflow_runs tables if legacy FK or missing Phase 3/5 columns exist."""
    cols = {str(row["name"]) for row in conn.execute("PRAGMA table_info('workflow_runs');").fetchall()}
    fk_rows = conn.execute("PRAGMA foreign_key_list('workflow_runs');").fetchall()
    required_cols = {
        "approval_status",
        "approval_decision",
        "reviewer_id",
        "reviewer_comments",
        "original_draft_text",
        "edited_draft_text",
        "approved_draft_text",
        "approval_timestamp",
        "quality_gate_result_json",
        "approval_history_json",
        "error_message",
        "workflow_summary",
        "completed_at",
    }
    needs_migration = bool(fk_rows) or not required_cols.issubset(cols)
    if not needs_migration:
        return

    preserve_cols = [
        c
        for c in (
            "run_id",
            "case_id",
            "customer_message",
            "channel",
            "requested_language",
            "current_state",
            "model_version",
            "prompt_version",
            "error_message",
            "workflow_summary",
            "created_at",
            "updated_at",
            "completed_at",
        )
        if c in cols
    ]
    col_csv = ", ".join(preserve_cols)

    conn.execute("PRAGMA foreign_keys = OFF;")
    conn.execute("ALTER TABLE workflow_runs RENAME TO _workflow_runs_legacy;")
    conn.execute(WORKFLOW_RUNS_TABLE_SQL)
    conn.execute(
        f"INSERT INTO workflow_runs ({col_csv}) SELECT {col_csv} FROM _workflow_runs_legacy;"
    )
    conn.execute("DROP TABLE _workflow_runs_legacy;")
    audit_count = conn.execute("SELECT COUNT(*) AS cnt FROM audit_events;").fetchone()
    if audit_count and int(audit_count["cnt"]) == 0:
        conn.execute("DROP TABLE audit_events;")
        conn.execute(AUDIT_EVENTS_TABLE_SQL)
    conn.execute("PRAGMA foreign_keys = ON;")


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Initialize required SQLite tables if they do not already exist."""
    resolved = Path(db_path)
    with get_connection(resolved) as conn:
        for statement in ALL_TABLE_STATEMENTS:
            conn.execute(statement)
        _migrate_workflow_runs_if_needed(conn)
        conn.commit()
    return resolved


def list_tables(db_path: Path | str = DEFAULT_DB_PATH) -> list[str]:
    """Return sorted user table names present in the SQLite database."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        ).fetchall()
    return [str(row["name"]) for row in rows]


def load_synthetic_loans(json_path: Path | str = DEFAULT_LOANS_PATH) -> list[SyntheticLoanRecord]:
    """Load and validate synthetic loan records from JSON, enforcing unique case IDs."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Synthetic loans JSON must contain a list of records.")

    records: list[SyntheticLoanRecord] = []
    seen_case_ids: set[str] = set()
    for item in raw:
        record = SyntheticLoanRecord.model_validate(item)
        if record.case_id in seen_case_ids:
            raise ValueError(f"Duplicate case_id found in synthetic dataset: {record.case_id}")
        seen_case_ids.add(record.case_id)
        records.append(record)
    return records


def seed_synthetic_loans(
    db_path: Path | str = DEFAULT_DB_PATH,
    json_path: Path | str = DEFAULT_LOANS_PATH,
) -> dict[str, int]:
    """Initialize the database and idempotently insert synthetic loan records."""
    init_db(db_path)
    records = load_synthetic_loans(json_path)

    inserted = 0
    with get_connection(db_path) as conn:
        for rec in records:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO synthetic_loans (
                    case_id,
                    synthetic_customer_id,
                    synthetic_loan_id,
                    product_type,
                    principal_amount,
                    outstanding_balance,
                    emi_amount,
                    due_date,
                    payment_status,
                    last_payment_date,
                    masked_reference,
                    record_updated_at,
                    is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    rec.case_id,
                    rec.synthetic_customer_id,
                    rec.synthetic_loan_id,
                    rec.product_type,
                    rec.principal_amount,
                    rec.outstanding_balance,
                    rec.emi_amount,
                    rec.due_date.isoformat(),
                    rec.payment_status,
                    rec.last_payment_date.isoformat() if rec.last_payment_date else None,
                    rec.masked_reference,
                    rec.record_updated_at.isoformat(),
                    1 if rec.is_synthetic else 0,
                ),
            )
            if cursor.rowcount == 1:
                inserted += 1
        total_row = conn.execute("SELECT COUNT(*) AS cnt FROM synthetic_loans;").fetchone()
        conn.commit()

    return {
        "loaded": len(records),
        "inserted": inserted,
        "total": int(total_row["cnt"]) if total_row else 0,
    }


def list_case_ids(db_path: Path | str = DEFAULT_DB_PATH) -> list[str]:
    """Return all available synthetic case IDs in ascending order."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT case_id FROM synthetic_loans ORDER BY case_id;").fetchall()
    return [str(row["case_id"]) for row in rows]


def get_loan_by_case_id(
    case_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> SyntheticLoanRecord | None:
    """Retrieve a single synthetic loan record strictly scoped to the given case_id."""
    if not isinstance(case_id, str):
        raise ValueError("case_id must be a string.")
    normalized = case_id.strip().upper()
    if not normalized or any(ch.isspace() for ch in normalized):
        raise ValueError("case_id must be a non-empty identifier without whitespace.")

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                case_id,
                synthetic_customer_id,
                synthetic_loan_id,
                product_type,
                principal_amount,
                outstanding_balance,
                emi_amount,
                due_date,
                payment_status,
                last_payment_date,
                masked_reference,
                record_updated_at,
                is_synthetic
            FROM synthetic_loans
            WHERE case_id = ?;
            """,
            (normalized,),
        ).fetchone()

    if row is None:
        return None

    payload = dict(row)
    payload["is_synthetic"] = bool(payload["is_synthetic"])
    return SyntheticLoanRecord.model_validate(payload)


def create_workflow_run(
    run_id: str,
    case_id: str,
    customer_message: str,
    current_state: str,
    created_at: str,
    channel: str = "local_demo",
    requested_language: str = "en",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Insert a new workflow run record in SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workflow_runs (
                run_id, case_id, customer_message, channel, requested_language,
                current_state, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                run_id,
                case_id,
                customer_message,
                channel,
                requested_language,
                current_state,
                created_at,
                created_at,
            ),
        )
        conn.commit()


def update_workflow_run(
    run_id: str,
    current_state: str,
    updated_at: str,
    case_id: str | None = None,
    model_version: str | None = None,
    approval_status: str | None = None,
    approval_decision: str | None = None,
    reviewer_id: str | None = None,
    reviewer_comments: str | None = None,
    original_draft_text: str | None = None,
    edited_draft_text: str | None = None,
    approved_draft_text: str | None = None,
    approval_timestamp: str | None = None,
    quality_gate_result_json: str | None = None,
    approval_history_json: str | None = None,
    error_message: str | None = None,
    workflow_summary: str | None = None,
    completed_at: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Update status, approval metadata, and completion fields for an existing workflow run."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE workflow_runs
            SET
                case_id = COALESCE(?, case_id),
                model_version = COALESCE(?, model_version),
                current_state = ?,
                approval_status = COALESCE(?, approval_status),
                approval_decision = COALESCE(?, approval_decision),
                reviewer_id = COALESCE(?, reviewer_id),
                reviewer_comments = COALESCE(?, reviewer_comments),
                original_draft_text = COALESCE(?, original_draft_text),
                edited_draft_text = COALESCE(?, edited_draft_text),
                approved_draft_text = COALESCE(?, approved_draft_text),
                approval_timestamp = COALESCE(?, approval_timestamp),
                quality_gate_result_json = COALESCE(?, quality_gate_result_json),
                approval_history_json = COALESCE(?, approval_history_json),
                error_message = ?,
                workflow_summary = ?,
                updated_at = ?,
                completed_at = COALESCE(?, completed_at)
            WHERE run_id = ?;
            """,
            (
                case_id,
                model_version,
                current_state,
                approval_status,
                approval_decision,
                reviewer_id,
                reviewer_comments,
                original_draft_text,
                edited_draft_text,
                approved_draft_text,
                approval_timestamp,
                quality_gate_result_json,
                approval_history_json,
                error_message,
                workflow_summary,
                updated_at,
                completed_at,
                run_id,
            ),
        )
        conn.commit()


def list_workflow_runs(
    current_state: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """List workflow runs ordered most-recent-first, optionally filtered by state."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if current_state is not None:
            rows = conn.execute(
                "SELECT * FROM workflow_runs WHERE current_state = ? ORDER BY rowid DESC;",
                (current_state,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM workflow_runs ORDER BY rowid DESC;"
            ).fetchall()
    return [dict(row) for row in rows]


def record_audit_event(
    run_id: str,
    node_or_state: str,
    event_type: str,
    timestamp: str,
    source_ids: list[str] | None = None,
    decision: str | None = None,
    details: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Append a single parameterized audit event row linked to run_id."""
    event_id = f"evt_{uuid4().hex[:12]}"
    serialized_sources = json.dumps(source_ids or [])
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, run_id, timestamp, node_or_state,
                event_type, source_ids, decision, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                run_id,
                timestamp,
                node_or_state,
                event_type,
                serialized_sources,
                decision,
                details,
            ),
        )
        conn.commit()
    return event_id


def get_workflow_run(
    run_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a workflow run record by run_id."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM workflow_runs WHERE run_id = ?;",
            (run_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def list_audit_events(
    run_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return chronological audit events for a workflow run."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_events WHERE run_id = ? ORDER BY rowid ASC;",
            (run_id,),
        ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["source_ids"] = json.loads(item["source_ids"])
        events.append(item)
    return events
