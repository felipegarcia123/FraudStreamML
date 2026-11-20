#!/usr/bin/env python3
"""Validate a complete snapshot and, optionally, its imported PostgreSQL prefix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from fraudstream_ml.validation import (
    DEFAULT_VALIDATION_CHUNK_SIZE,
    build_validation_report,
    write_validation_report,
)

DEFAULT_REPORT_PATH = Path("reports/end_to_end_validation.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", help="path to the materialized snapshot directory")
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="read-only PostgreSQL connection (defaults to DATABASE_URL)",
    )
    parser.add_argument(
        "--snapshot-only",
        action="store_true",
        help="scan and report the full snapshot without opening PostgreSQL",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_VALIDATION_CHUNK_SIZE,
        help=f"rows per validation block (default: {DEFAULT_VALIDATION_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"JSON report path (default: {DEFAULT_REPORT_PATH})",
    )
    args = parser.parse_args()
    if args.chunksize < 1:
        parser.error("--chunksize must be greater than zero")
    if not args.snapshot_only and not args.database_url:
        parser.error(
            "Set DATABASE_URL or pass --database-url; use --snapshot-only to skip PostgreSQL"
        )

    report = build_validation_report(
        args.snapshot,
        conninfo=args.database_url,
        snapshot_only=args.snapshot_only,
        chunksize=args.chunksize,
    )
    report_path = write_validation_report(report, args.output)
    print(json.dumps({"status": report["status"], "report": str(report_path)}, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
