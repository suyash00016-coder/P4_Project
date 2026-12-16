"""SQLite persistence and synthetic seed helpers for Project 4."""

from database.db import (
    DEFAULT_DB_PATH,
    DEFAULT_LOANS_PATH,
    create_workflow_run,
    get_connection,
    get_loan_by_case_id,
    get_workflow_run,
    init_db,
    list_audit_events,
    list_case_ids,
    list_tables,
    list_workflow_runs,
    load_synthetic_loans,
    record_audit_event,
    seed_synthetic_loans,
    update_workflow_run,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "DEFAULT_LOANS_PATH",
    "create_workflow_run",
    "get_connection",
    "get_loan_by_case_id",
    "get_workflow_run",
    "init_db",
    "list_audit_events",
    "list_case_ids",
    "list_tables",
    "list_workflow_runs",
    "load_synthetic_loans",
    "record_audit_event",
    "seed_synthetic_loans",
    "update_workflow_run",
]
