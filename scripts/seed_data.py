"""CLI helper to initialize SQLite tables and seed synthetic loan records."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.db import DEFAULT_DB_PATH, DEFAULT_LOANS_PATH, seed_synthetic_loans


def main() -> None:
    """Initialize SQLite and print idempotent seed summary."""
    summary = seed_synthetic_loans(db_path=DEFAULT_DB_PATH, json_path=DEFAULT_LOANS_PATH)
    print(
        f"Database ready at {DEFAULT_DB_PATH} | "
        f"loaded={summary['loaded']} inserted={summary['inserted']} total={summary['total']}"
    )


if __name__ == "__main__":
    main()
