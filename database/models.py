"""SQLite table definitions for Project 4."""

SYNTHETIC_LOANS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS synthetic_loans (
    case_id TEXT PRIMARY KEY,
    synthetic_customer_id TEXT NOT NULL UNIQUE,
    synthetic_loan_id TEXT NOT NULL UNIQUE,
    product_type TEXT NOT NULL,
    principal_amount REAL NOT NULL,
    outstanding_balance REAL NOT NULL,
    emi_amount REAL NOT NULL,
    due_date TEXT NOT NULL,
    payment_status TEXT NOT NULL,
    last_payment_date TEXT,
    masked_reference TEXT,
    record_updated_at TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 1
);
"""

# case_id intentionally does not enforce a foreign key to synthetic_loans so
# failed validation / unknown-case runs can still be persisted and audited.
WORKFLOW_RUNS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    customer_message TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'local_demo',
    requested_language TEXT NOT NULL DEFAULT 'en',
    current_state TEXT NOT NULL,
    model_version TEXT,
    prompt_version TEXT,
    approval_status TEXT NOT NULL DEFAULT 'not_started',
    approval_decision TEXT,
    reviewer_id TEXT,
    reviewer_comments TEXT,
    original_draft_text TEXT,
    edited_draft_text TEXT,
    approved_draft_text TEXT,
    approval_timestamp TEXT,
    quality_gate_result_json TEXT,
    approval_history_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT,
    workflow_summary TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
"""

AUDIT_EVENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    node_or_state TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source_ids TEXT NOT NULL DEFAULT '[]',
    decision TEXT,
    details TEXT,
    FOREIGN KEY (run_id) REFERENCES workflow_runs (run_id)
);
"""

ALL_TABLE_STATEMENTS = (
    SYNTHETIC_LOANS_TABLE_SQL,
    WORKFLOW_RUNS_TABLE_SQL,
    AUDIT_EVENTS_TABLE_SQL,
)
