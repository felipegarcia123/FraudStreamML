from __future__ import annotations

import csv
import os
from pathlib import Path
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg", reason="install project dependencies for PostgreSQL tests")
from psycopg import sql  # noqa: E402
from psycopg.conninfo import make_conninfo  # noqa: E402

from fraudstream_ml.contracts import SOURCE_COLUMNS  # noqa: E402
from fraudstream_ml.ingestion import ingest_snapshot  # noqa: E402
from fraudstream_ml.migrations import apply_migrations  # noqa: E402
from fraudstream_ml.snapshots import create_snapshot  # noqa: E402
from fraudstream_ml.validation import (  # noqa: E402
    build_validation_report,
    inference_view_check,
    inspect_snapshot,
)

SAMPLE_ROWS = [
    [1, "PAYMENT", 10.5, "C1", 100.0, 89.5, "M1", 0.0, 10.5, 0, 0],
    [520, "TRANSFER", 20.0, "C2", 80.0, 60.0, "C3", 2.0, 22.0, 1, 0],
    [521, "CASH_OUT", 5.0, "C4", 30.0, 25.0, "C5", 1.0, 6.0, 0, 1],
    [743, "DEBIT", 7.0, "C6", 20.0, 13.0, "M2", 0.0, 7.0, 0, 0],
]


def _sample_snapshot(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "sample.csv"
    with source.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(SAMPLE_ROWS)
    return create_snapshot(source, directory / "snapshots", chunksize=2).path


@pytest.fixture
def isolated_database_schema():
    base_conninfo = os.getenv("FRAUDSTREAM_TEST_DATABASE_URL")
    if not base_conninfo:
        pytest.skip("set FRAUDSTREAM_TEST_DATABASE_URL to a disposable local PostgreSQL database")

    schema_name = f"test_validation_{uuid4().hex}"
    with psycopg.connect(base_conninfo, autocommit=True) as admin_connection:
        admin_connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
        isolated_conninfo = make_conninfo(base_conninfo, options=f"-c search_path={schema_name}")
        try:
            yield isolated_conninfo
        finally:
            admin_connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
            )


def test_snapshot_streaming_counts_temporal_partitions(tmp_path: Path) -> None:
    snapshot_path = _sample_snapshot(tmp_path)

    result = inspect_snapshot(snapshot_path, chunksize=2)

    assert result["status"] == "passed"
    assert result["row_count_scanned"] == 4
    assert result["step"]["distinct_values"] == 4
    assert result["classes"] == {"non_fraud": 3, "fraud": 1, "fraud_rate": 0.25}
    assert result["partitions"]["train"]["rows"] == 2
    assert result["partitions"]["train"]["fraud"] == 1
    assert result["partitions"]["train"]["transaction_types"]["PAYMENT"] == 1
    assert result["partitions"]["validation"]["rows"] == 1
    assert result["partitions"]["test"]["rows"] == 1
    assert result["temporal_partition_config"]["ranges"] == [
        {"name": "train", "step_min": 1, "step_max": 520},
        {"name": "validation", "step_min": 521, "step_max": 631},
        {"name": "test", "step_min": 632, "step_max": 743},
    ]
    assert all(
        check["passed"]
        for check in result["checks"]
        if check["name"]
        in {
            "all_steps_belong_to_declared_partitions",
            "each_step_belongs_to_exactly_one_partition",
            "partition_counts_cover_snapshot",
        }
    )
    assert result["step"]["meaning"] == "PaySim simulated ordinal hour; not a calendar timestamp"
    assert result["record_identity"]["distinct_ordinals"] == 4


def test_inference_view_check_rejects_leaked_columns() -> None:
    assert inference_view_check(("step", "type", "amount"))["passed"] is True
    result = inference_view_check(("step", "type", "amount", "is_fraud"))
    assert result["passed"] is False
    assert result["forbidden_columns_found"] == ["is_fraud"]


@pytest.mark.integration
def test_partial_postgres_prefix_matches_snapshot_without_writes(
    isolated_database_schema: str,
    tmp_path: Path,
) -> None:
    apply_migrations(isolated_database_schema)
    snapshot_path = _sample_snapshot(tmp_path)
    ingest_snapshot(snapshot_path, isolated_database_schema, max_rows=2, chunksize=1)
    with psycopg.connect(isolated_database_schema) as connection:
        before = connection.execute(
            "SELECT (SELECT count(*) FROM transactions), "
            "(SELECT count(*) FROM transaction_labels), "
            "(SELECT count(*) FROM transaction_policy_signals), "
            "(SELECT count(*) FROM snapshot_ingestion_runs)"
        ).fetchone()

    report = build_validation_report(
        snapshot_path,
        conninfo=isolated_database_schema,
        chunksize=1,
    )

    assert report["status"] == "passed"
    assert report["snapshot"]["row_count_scanned"] == 4
    assert report["postgres"]["read_only"] is True
    assert report["postgres"]["snapshot_rows"] == 4
    assert report["postgres"]["imported_rows"] == 2
    assert report["postgres"]["coverage_fraction"] == 0.5
    assert report["postgres"]["table_rows"] == {
        "transactions": 2,
        "transaction_labels": 2,
        "transaction_policy_signals": 2,
    }
    assert all(check["passed"] for check in report["postgres"]["checks"])
    with psycopg.connect(isolated_database_schema) as connection:
        after = connection.execute(
            "SELECT (SELECT count(*) FROM transactions), "
            "(SELECT count(*) FROM transaction_labels), "
            "(SELECT count(*) FROM transaction_policy_signals), "
            "(SELECT count(*) FROM snapshot_ingestion_runs)"
        ).fetchone()
    assert after == before


@pytest.mark.integration
def test_validation_detects_missing_child_rows_and_attribute_drift(
    isolated_database_schema: str,
    tmp_path: Path,
) -> None:
    apply_migrations(isolated_database_schema)
    snapshot_path = _sample_snapshot(tmp_path)
    ingest_snapshot(snapshot_path, isolated_database_schema, max_rows=2, chunksize=2)

    with psycopg.connect(isolated_database_schema) as connection:
        connection.execute("DELETE FROM transaction_policy_signals WHERE source_record_number = 2")
    missing_policy_report = build_validation_report(
        snapshot_path,
        conninfo=isolated_database_schema,
        chunksize=2,
    )
    policy_check = next(
        check
        for check in missing_policy_report["postgres"]["checks"]
        if check["name"] == "transaction_policy_signals_matches_transactions"
    )
    assert policy_check["passed"] is False

    with psycopg.connect(isolated_database_schema) as connection:
        connection.execute(
            "INSERT INTO transaction_policy_signals "
            "(source_sha256, source_record_number, is_flagged_fraud) "
            "SELECT source_sha256, 2, FALSE FROM transactions LIMIT 1"
        )
        connection.execute(
            "UPDATE transactions SET amount = amount + 1 WHERE source_record_number = 2"
        )
    drift_report = build_validation_report(
        snapshot_path,
        conninfo=isolated_database_schema,
        chunksize=2,
    )
    attributes_check = next(
        check
        for check in drift_report["postgres"]["checks"]
        if check["name"] == "stored_attributes_labels_and_policy_match_snapshot_prefix"
    )
    assert attributes_check["passed"] is False
