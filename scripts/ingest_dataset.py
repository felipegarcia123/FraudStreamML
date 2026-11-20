#!/usr/bin/env python3
"""Ingest a verified snapshot into the local PostgreSQL warehouse."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

from fraudstream_ml.ingestion import DEFAULT_INGEST_CHUNK_SIZE, ingest_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", help="path to a verified snapshot directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--max-rows", type=int, help="ingest at most this many rows")
    mode.add_argument("--all", action="store_true", help="explicitly ingest the entire snapshot")
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_INGEST_CHUNK_SIZE,
        help=f"rows per transaction (default: {DEFAULT_INGEST_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="PostgreSQL connection string (defaults to DATABASE_URL)",
    )
    args = parser.parse_args()
    if not args.database_url:
        parser.error("Set DATABASE_URL or pass --database-url")
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be greater than zero")

    result = ingest_snapshot(
        args.snapshot,
        args.database_url,
        max_rows=None if args.all else args.max_rows,
        chunksize=args.chunksize,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
