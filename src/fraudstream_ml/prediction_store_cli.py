"""Safe local CLI for importing verified batches and auditing integration data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from psycopg.conninfo import conninfo_to_dict, make_conninfo

from fraudstream_ml.migrations import apply_migrations
from fraudstream_ml.prediction_store import (
    PredictionStoreError,
    audit_predictions,
    persist_verified_batch,
    validate_local_integration_conninfo,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Persist verified FraudStream batches in an explicitly configured integration DB"
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "migrate-integration",
        help="Apply pending project migrations only to the validated local integration database",
    )

    persist = commands.add_parser("persist", help="Import one already-published batch")
    persist.add_argument("batch_root", type=Path)
    persist.add_argument("batch_id")
    persist.add_argument("--chunksize", type=int, default=1_000)

    audit = commands.add_parser("audit", help="Read persisted predictions")
    selector = audit.add_mutually_exclusive_group(required=True)
    selector.add_argument("--transaction", help="<source_sha256>:<source_record_number>")
    selector.add_argument("--batch-id")
    selector.add_argument("--model-run-id")
    audit.add_argument("--selection-id")
    return parser


def _test_database_url() -> str:
    connection_string = os.environ.get("FRAUDSTREAM_TEST_DATABASE_URL", "")
    if not connection_string.strip():
        raise PredictionStoreError(
            "Set FRAUDSTREAM_TEST_DATABASE_URL to an isolated integration database"
        )
    docker_network = os.environ.get("FRAUDSTREAM_DOCKER_TEST_DATABASE") == "1"
    validate_local_integration_conninfo(connection_string)
    if docker_network:
        fields = conninfo_to_dict(connection_string)
        if fields.get("host") not in {"127.0.0.1", "localhost", "::1"}:
            raise PredictionStoreError("Docker database routing requires the configured local URL")
        if fields.get("port") != "54329":
            raise PredictionStoreError(
                "Docker database routing requires the configured local test port"
            )
        fields["host"] = "postgres"
        fields["port"] = "5432"
        connection_string = make_conninfo(**fields)
        validate_local_integration_conninfo(connection_string, allow_docker_network=True)
    return connection_string


def _safe_json(value: Any) -> None:
    print(json.dumps(value, sort_keys=True, indent=2, default=str))


def main() -> int:
    args = _parser().parse_args()
    try:
        import psycopg

        if args.command == "migrate-integration":
            applied = apply_migrations(_test_database_url())
            _safe_json({"applied_migrations": list(applied)})
            return 0

        with psycopg.connect(_test_database_url()) as connection:
            if args.command == "persist":
                result = persist_verified_batch(
                    connection,
                    args.batch_root,
                    args.batch_id,
                    chunksize=args.chunksize,
                )
                _safe_json(result.__dict__)
                return 0

            selectors: dict[str, Any]
            if args.transaction:
                from fraudstream_ml.prediction_store import parse_source_record_id

                source_sha256, source_record_number = parse_source_record_id(args.transaction)
                selectors = {
                    "source_sha256": source_sha256,
                    "source_record_number": source_record_number,
                }
            elif args.batch_id:
                selectors = {"batch_id": args.batch_id}
            elif args.model_run_id:
                if not args.selection_id:
                    raise PredictionStoreError("--model-run-id requires --selection-id")
                selectors = {"model_run_id": args.model_run_id, "selection_id": args.selection_id}
            else:
                raise PredictionStoreError("Choose a supported audit selector")
            _safe_json(audit_predictions(connection, **selectors))
            return 0
    except (PredictionStoreError, OSError, ValueError) as error:
        print(f"prediction store command failed: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        # Do not echo connection strings, SQL details, or transaction payloads to the terminal.
        print(f"prediction store command failed ({type(error).__name__})", file=sys.stderr)
        return 2
