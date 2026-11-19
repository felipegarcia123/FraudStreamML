#!/usr/bin/env python3
"""Apply pending versioned PostgreSQL migrations."""

from __future__ import annotations

import os

from fraudstream_ml.migrations import apply_migrations


def main() -> None:
    conninfo = os.environ.get("DATABASE_URL", "")
    if not conninfo:
        raise SystemExit("Set DATABASE_URL to the local PostgreSQL connection string")

    applied = apply_migrations(conninfo)
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database schema is already up to date")


if __name__ == "__main__":
    main()
