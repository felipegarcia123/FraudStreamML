#!/usr/bin/env python3
"""Run a synthetic online, batch, drift, and PostgreSQL smoke flow."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from fraudstream_ml.batch_scoring import INPUT_COLUMNS, verify_batch
from fraudstream_ml.contracts import SOURCE_COLUMNS
from fraudstream_ml.migrations import apply_migrations
from fraudstream_ml.monitoring import verify_monitor_report
from fraudstream_ml.prediction_store import audit_predictions
from fraudstream_ml.prediction_store_cli import _test_database_url
from fraudstream_ml.snapshots import create_snapshot

SMOKE_ROWS = (
    (1, "PAYMENT", 120.0, "SYN-C1", 1000.0, 880.0, "SYN-M1", 0.0, 120.0, 0, 0),
    (2, "TRANSFER", 5000.0, "SYN-C2", 7000.0, 2000.0, "SYN-C3", 25.0, 5025.0, 0, 0),
    (3, "CASH_OUT", 275.5, "SYN-C4", 500.0, 224.5, "SYN-C5", 0.0, 275.5, 1, 0),
    (4, "CASH_IN", 8400.0, "SYN-C6", 0.0, 8400.0, "SYN-C7", 0.0, 8400.0, 0, 0),
    (5, "DEBIT", 19.99, "SYN-C8", 100.0, 80.01, "SYN-M2", 0.0, 19.99, 0, 0),
)


def _write_synthetic_source(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(SMOKE_ROWS)


def _write_batch_input(path: Path, snapshot_id: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(INPUT_COLUMNS)
        for number, row in enumerate(SMOKE_ROWS, start=1):
            writer.writerow((f"{snapshot_id}:{number}", row[1], format(row[2], ".17g")))


def _score_online(api_url: str, transaction_type: str, amount: float) -> dict[str, object]:
    base_url = api_url.rstrip("/")
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{base_url}/ready", timeout=2) as response:
                if response.status == 200:
                    break
        except (OSError, URLError):
            time.sleep(1)
    else:
        raise RuntimeError("API did not become ready within 90 seconds")

    body = json.dumps({"type": transaction_type, "amount": amount}).encode("utf-8")
    request = Request(
        f"{base_url}/v1/score",
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        if response.status != 200:
            raise RuntimeError("Online scoring returned an unexpected status")
        return json.loads(response.read())


def _run_cli(*arguments: str, env: dict[str, str] | None = None) -> dict[str, object]:
    result = subprocess.run(
        [sys.executable, *arguments],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{arguments[0]} failed ({result.returncode})")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{arguments[0]} returned invalid JSON") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{arguments[0]} returned an invalid response")
    return payload


def _seed_synthetic_warehouse(conninfo: str, snapshot_id: str) -> None:
    with psycopg.connect(conninfo) as connection:
        connection.execute(
            """INSERT INTO warehouse_snapshots
               (source_sha256, source_file_name, source_schema_version, source_record_count)
               VALUES (%s, 'docker-smoke-synthetic.csv', 'paysim_source_v1', %s)""",
            (snapshot_id, len(SMOKE_ROWS)),
        )
        for number, row in enumerate(SMOKE_ROWS, start=1):
            (
                step,
                transaction_type,
                amount,
                name_orig,
                oldbalance_org,
                newbalance_orig,
                name_dest,
                oldbalance_dest,
                newbalance_dest,
                _label,
                _policy_signal,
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
                    name_orig,
                    oldbalance_org,
                    newbalance_orig,
                    name_dest,
                    oldbalance_dest,
                    newbalance_dest,
                ),
            )


def _verify_test_database(conninfo: str) -> None:
    fields = conninfo_to_dict(conninfo)
    if (
        fields.get("dbname") != "fraudstreamml_integration_test"
        or fields.get("host") != "postgres"
        or fields.get("port") != "5432"
    ):
        raise RuntimeError("Docker smoke test is restricted to the configured integration database")


def run_smoke() -> dict[str, object]:
    api_url = os.environ.get("FRAUDSTREAM_SMOKE_API_URL", "http://api:8000")
    database_conninfo = _test_database_url()
    _verify_test_database(database_conninfo)

    with tempfile.TemporaryDirectory(prefix="fraudstream-docker-smoke-") as temporary:
        workspace = Path(temporary)
        source_csv = workspace / "synthetic-paysim.csv"
        _write_synthetic_source(source_csv)
        snapshot = create_snapshot(source_csv, workspace / "snapshots", chunksize=2)

        reference_root = workspace / "drift-reference"
        reference_result = _run_cli(
            "scripts/monitor_drift.py",
            "build-reference",
            str(snapshot.path),
            str(reference_root),
            "--chunksize",
            "2",
            "--sample-size",
            str(len(SMOKE_ROWS)),
        )
        batch_input = workspace / "batch-input.csv"
        _write_batch_input(batch_input, snapshot.snapshot_id)
        batch_root = workspace / "batches"
        batch_result = _run_cli(
            "scripts/run_batch_scoring.py",
            "run",
            str(batch_input),
            str(batch_root),
            "--chunksize",
            "2",
        )
        batch_id = str(batch_result["batch_id"])
        batch_manifest = verify_batch(batch_root, batch_id)
        with (batch_root / "batches" / batch_id / "predictions.csv").open(
            encoding="utf-8", newline=""
        ) as scored_file:
            first_batch_score = float(next(csv.DictReader(scored_file))["risk_score"])

        online_score = _score_online(api_url, SMOKE_ROWS[0][1], SMOKE_ROWS[0][2])
        if online_score.get("risk_score") != first_batch_score:
            raise RuntimeError("Online and batch risk scores differ for the same synthetic input")

        report_root = workspace / "drift-reports"
        monitor_result = _run_cli(
            "scripts/monitor_drift.py",
            "monitor",
            str(batch_root),
            batch_id,
            str(reference_root),
            str(reference_result["reference_id"]),
            str(report_root),
        )
        monitor_id = str(monitor_result["monitor_id"])
        monitor_report = verify_monitor_report(report_root, monitor_id)

        schema_name = f"docker_smoke_{uuid4().hex}"
        schema_created = False
        try:
            with psycopg.connect(database_conninfo, autocommit=True) as admin:
                admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
                schema_created = True
                isolated_conninfo = make_conninfo(
                    database_conninfo,
                    options=f"-c search_path={schema_name}",
                )
                apply_migrations(isolated_conninfo)
                _seed_synthetic_warehouse(isolated_conninfo, snapshot.snapshot_id)
                cli_env = os.environ.copy()
                cli_env["FRAUDSTREAM_TEST_DATABASE_URL"] = make_conninfo(
                    os.environ["FRAUDSTREAM_TEST_DATABASE_URL"],
                    options=f"-c search_path={schema_name}",
                )
                stored = _run_cli(
                    "scripts/store_predictions.py",
                    "persist",
                    str(batch_root),
                    batch_id,
                    "--chunksize",
                    "2",
                    env=cli_env,
                )
                with psycopg.connect(isolated_conninfo) as connection:
                    predictions = audit_predictions(connection, batch_id=batch_id)
                    counts = connection.execute(
                        """SELECT
                            (SELECT count(*) FROM transactions),
                            (SELECT count(*) FROM transaction_labels),
                            (SELECT count(*) FROM transaction_policy_signals),
                            (SELECT count(*) FROM transaction_predictions)"""
                    ).fetchone()
                    if counts != (len(SMOKE_ROWS), 0, 0, len(SMOKE_ROWS)):
                        raise RuntimeError("Synthetic Prediction Store row counts are inconsistent")
                    if stored.get("rows_inserted") != len(SMOKE_ROWS) or len(predictions) != len(
                        SMOKE_ROWS
                    ):
                        raise RuntimeError("Prediction Store did not persist every synthetic score")
        finally:
            if schema_created:
                with psycopg.connect(database_conninfo, autocommit=True) as admin:
                    admin.execute(
                        sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
                    )

        return {
            "status": "passed",
            "synthetic_rows": len(SMOKE_ROWS),
            "selection_id": batch_manifest["model"]["selection_id"],
            "model_run_id": batch_manifest["model"]["run_id"],
            "snapshot_id": snapshot.snapshot_id,
            "batch_id": batch_id,
            "reference_id": reference_result["reference_id"],
            "monitor_id": monitor_id,
            "monitor_status": monitor_report["assessment"]["status"],
            "online_equals_batch": True,
            "prediction_rows_stored_and_audited": len(predictions),
            "database_schema_dropped": True,
        }


def main() -> int:
    try:
        print(json.dumps(run_smoke(), sort_keys=True, indent=2))
        return 0
    except Exception as error:
        print(f"Docker smoke test failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
