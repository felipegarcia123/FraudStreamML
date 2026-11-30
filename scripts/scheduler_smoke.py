#!/usr/bin/env python3
"""Exercise one scheduled synthetic scoring/persistence/monitoring cycle."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from fraudstream_ml.contracts import SOURCE_COLUMNS
from fraudstream_ml.migrations import apply_migrations
from fraudstream_ml.monitoring import audit_monitor_reports, verify_monitor_report
from fraudstream_ml.prediction_store import validate_local_integration_conninfo
from fraudstream_ml.prediction_store_cli import _test_database_url
from fraudstream_ml.scheduler import SchedulerConfig, run_scheduler
from fraudstream_ml.snapshots import create_snapshot

ROWS = (
    (1, "PAYMENT", 120.0, "SYN-C1", 1000.0, 880.0, "SYN-M1", 0.0, 120.0, 0, 0),
    (2, "TRANSFER", 5000.0, "SYN-C2", 7000.0, 2000.0, "SYN-C3", 25.0, 5025.0, 0, 0),
    (3, "CASH_OUT", 275.5, "SYN-C4", 500.0, 224.5, "SYN-C5", 0.0, 275.5, 0, 0),
    (4, "CASH_IN", 8400.0, "SYN-C6", 0.0, 8400.0, "SYN-C7", 0.0, 8400.0, 0, 0),
    (5, "DEBIT", 19.99, "SYN-C8", 100.0, 80.01, "SYN-M2", 0.0, 19.99, 0, 0),
)


def _create_synthetic_source(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(ROWS)


def _create_scoring_input(path: Path, snapshot_id: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("record_id", "type", "amount"))
        for number, row in enumerate(ROWS, start=1):
            writer.writerow((f"{snapshot_id}:{number}", row[1], format(row[2], ".17g")))


def _seed_integration_schema(conninfo: str, snapshot_id: str) -> None:
    with psycopg.connect(conninfo) as connection:
        connection.execute(
            """INSERT INTO warehouse_snapshots
               (source_sha256, source_file_name, source_schema_version, source_record_count)
               VALUES (%s, 'scheduler-smoke-synthetic.csv', 'paysim_source_v1', %s)""",
            (snapshot_id, len(ROWS)),
        )
        for number, row in enumerate(ROWS, start=1):
            (
                step,
                transaction_type,
                amount,
                orig,
                old_orig,
                new_orig,
                dest,
                old_dest,
                new_dest,
                *_,
            ) = row
            connection.execute(
                """INSERT INTO transactions (
                    source_sha256, source_record_number, step, type, amount, name_orig,
                    oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    snapshot_id,
                    number,
                    step,
                    transaction_type,
                    amount,
                    orig,
                    old_orig,
                    new_orig,
                    dest,
                    old_dest,
                    new_dest,
                ),
            )


def _run_once(config: SchedulerConfig) -> dict:
    output = io.StringIO()
    with redirect_stdout(output):
        exit_code = run_scheduler(config, once=True)
    if exit_code != 0:
        raise RuntimeError("Synthetic scheduler cycle failed")
    lines = output.getvalue().splitlines()
    return json.loads(lines[-1])


def run_smoke() -> dict[str, object]:
    original_test_url = os.environ.get("FRAUDSTREAM_TEST_DATABASE_URL", "")
    validate_local_integration_conninfo(original_test_url)
    database_conninfo = _test_database_url()
    schema_name = f"scheduler_smoke_{uuid4().hex}"
    schema_created = False
    try:
        with tempfile.TemporaryDirectory(prefix="fraudstream-scheduler-smoke-") as directory:
            root = Path(directory)
            source_csv = root / "synthetic-source.csv"
            _create_synthetic_source(source_csv)
            snapshot = create_snapshot(source_csv, root / "snapshots", chunksize=2)

            reference_root = root / "references"
            from fraudstream_ml.scheduler import _run_cli

            reference = _run_cli(
                [
                    "scripts/monitor_drift.py",
                    "build-reference",
                    str(snapshot.path),
                    str(reference_root),
                    "--chunksize",
                    "2",
                    "--sample-size",
                    str(len(ROWS)),
                ]
            )

            with psycopg.connect(database_conninfo, autocommit=True) as admin:
                admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
                schema_created = True
            isolated_conninfo = make_conninfo(
                database_conninfo,
                options=f"-c search_path={schema_name}",
            )
            apply_migrations(isolated_conninfo)
            _seed_integration_schema(isolated_conninfo, snapshot.snapshot_id)

            raw_conninfo = make_conninfo(
                original_test_url,
                options=f"-c search_path={schema_name}",
            )
            os.environ["FRAUDSTREAM_TEST_DATABASE_URL"] = raw_conninfo
            inbox = root / "inbox"
            inbox.mkdir()
            _create_scoring_input(inbox / "scheduled.synthetic.csv", snapshot.snapshot_id)
            batch_root = root / "batches"
            report_root = root / "reports"
            config = SchedulerConfig(
                inbox=inbox,
                batch_root=batch_root,
                reference_root=reference_root,
                reference_id=str(reference["reference_id"]),
                report_root=report_root,
                state_path=root / "state" / "scheduler.json",
                events_path=root / "state" / "events.jsonl",
                monitor_interval_hours=24,
                chunksize=2,
            )
            first = _run_once(config)
            second = _run_once(config)
            state = json.loads(config.state_path.read_text(encoding="utf-8"))
            batch_id = state["inputs"]["scheduled.synthetic.csv"]["batch_id"]
            reports = audit_monitor_reports(report_root)
            if len(reports["published"]) != 1:
                raise RuntimeError(
                    "Synthetic scheduler did not publish one verified monitor report"
                )
            monitor_id = reports["published"][0]["monitor_id"]
            verify_monitor_report(report_root, monitor_id)

            with psycopg.connect(isolated_conninfo) as connection:
                counts = connection.execute(
                    """SELECT
                        (SELECT count(*) FROM transactions),
                        (SELECT count(*) FROM transaction_labels),
                        (SELECT count(*) FROM transaction_policy_signals),
                        (SELECT count(*) FROM transaction_predictions)"""
                ).fetchone()
                if counts != (len(ROWS), 0, 0, len(ROWS)):
                    raise RuntimeError("Scheduled synthetic prediction rows failed audit")

            if first["inputs_processed"] != 1 or first["monitoring"]["reports"] != 1:
                raise RuntimeError("First scheduled cycle did not run scoring and monitoring")
            if second["inputs_skipped"] != 1 or second["inputs_processed"] != 0:
                raise RuntimeError("Scheduler retry was not idempotent")
            return {
                "status": "passed",
                "synthetic_rows": len(ROWS),
                "snapshot_id": snapshot.snapshot_id,
                "batch_id": batch_id,
                "reference_id": reference["reference_id"],
                "monitor_id": monitor_id,
                "stored_predictions": len(ROWS),
                "repeat_skipped_input": True,
                "database_schema_dropped": True,
            }
    finally:
        os.environ["FRAUDSTREAM_TEST_DATABASE_URL"] = original_test_url
        if schema_created:
            with psycopg.connect(database_conninfo, autocommit=True) as admin:
                admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name)))


def main() -> int:
    try:
        print(json.dumps(run_smoke(), sort_keys=True, indent=2))
        return 0
    except Exception as error:
        print(f"Scheduler smoke failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
