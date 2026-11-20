from __future__ import annotations

import csv
import os
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg", reason="install project dependencies for PostgreSQL tests")
from psycopg import sql  # noqa: E402
from psycopg.conninfo import make_conninfo  # noqa: E402

from fraudstream_ml.contracts import SOURCE_COLUMNS  # noqa: E402
from fraudstream_ml.ingestion import IngestionConflictError, _to_stage_row, ingest_snapshot  # noqa: E402
from fraudstream_ml.migrations import apply_migrations  # noqa: E402
from fraudstream_ml.snapshots import create_snapshot  # noqa: E402

SAMPLE_ROWS = [
    [1, "PAYMENT", 10.5, "C1", 100.0, 89.5, "M1", 0.0, 10.5, 0, 0],
    [2, "TRANSFER", 20.0, "C2", 80.0, 60.0, "C3", 2.0, 22.0, 1, 0],
    [3, "CASH_OUT", 5.0, "C4", 30.0, 25.0, "C5", 1.0, 6.0, 0, 1],
]


@pytest.fixture
def isolated_database_schema():
    base_conninfo = os.getenv("FRAUDSTREAM_TEST_DATABASE_URL")
    if not base_conninfo:
        pytest.skip("set FRAUDSTREAM_TEST_DATABASE_URL to a disposable local PostgreSQL database")

    schema_name = f"test_ingest_{uuid4().hex}"
    with psycopg.connect(base_conninfo, autocommit=True) as admin_connection:
        admin_connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
        isolated_conninfo = make_conninfo(base_conninfo, options=f"-c search_path={schema_name}")
        try:
            yield isolated_conninfo
        finally:
            admin_connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
            )


def _create_sample_snapshot(
    directory: Path,
    row_count: int = 3,
    rows: list[list[object]] = SAMPLE_ROWS,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source_path = directory / "source.csv"
    with source_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(rows[:row_count])
    return create_snapshot(source_path, directory / "snapshots", chunksize=1).path


def _table_counts(conninfo: str, snapshot_id: str) -> tuple[int, int, int]:
    with psycopg.connect(conninfo) as connection:
        return tuple(
            connection.execute(
                f"SELECT count(*) FROM {table} WHERE source_sha256 = %s", (snapshot_id,)
            ).fetchone()[0]
            for table in ("transactions", "transaction_labels", "transaction_policy_signals")
        )


def test_stage_row_preserves_source_identity_and_separate_boolean_fields() -> None:
    source_row = tuple(SAMPLE_ROWS[1])

    staged = _to_stage_row("a" * 64, 2, source_row)

    assert staged[:4] == ("a" * 64, 2, 2, "TRANSFER")
    assert staged[4] == Decimal("20.0")
    assert staged[-2:] == (True, False)


@pytest.mark.integration
def test_small_ingestion_is_idempotent_and_keeps_labels_separate(
    isolated_database_schema: str,
    tmp_path: Path,
) -> None:
    apply_migrations(isolated_database_schema)
    snapshot_path = _create_sample_snapshot(tmp_path)

    first = ingest_snapshot(snapshot_path, isolated_database_schema, max_rows=None, chunksize=1)
    replay = ingest_snapshot(snapshot_path, isolated_database_schema, max_rows=None, chunksize=2)

    assert first.status == replay.status == "completed"
    assert first.rows_read == replay.rows_read == 3
    assert first.transaction_rows_inserted == 3
    replay_inserted = (
        replay.transaction_rows_inserted,
        replay.label_rows_inserted,
        replay.policy_rows_inserted,
    )
    assert replay_inserted == (0, 0, 0)
    assert _table_counts(isolated_database_schema, first.snapshot_id) == (3, 3, 3)
    with psycopg.connect(isolated_database_schema) as connection:
        assert connection.execute(
            "SELECT is_fraud FROM transaction_labels "
            "WHERE source_sha256 = %s ORDER BY source_record_number",
            (first.snapshot_id,),
        ).fetchall() == [(False,), (True,), (False,)]
        assert connection.execute(
            "SELECT is_flagged_fraud, signal_observed_at IS NULL "
            "FROM transaction_policy_signals WHERE source_sha256 = %s "
            "ORDER BY source_record_number",
            (first.snapshot_id,),
        ).fetchall() == [(False, True), (False, True), (True, True)]
        assert connection.execute(
            "SELECT status, rows_read FROM snapshot_ingestion_runs ORDER BY run_id"
        ).fetchall() == [("completed", 3), ("completed", 3)]


@pytest.mark.integration
def test_partial_ingestion_can_resume_and_conflicts_roll_back_a_chunk(
    isolated_database_schema: str,
    tmp_path: Path,
) -> None:
    apply_migrations(isolated_database_schema)
    snapshot_path = _create_sample_snapshot(tmp_path)

    partial = ingest_snapshot(snapshot_path, isolated_database_schema, max_rows=1, chunksize=1)
    complete = ingest_snapshot(snapshot_path, isolated_database_schema, max_rows=None, chunksize=2)

    assert partial.status == "partial"
    assert complete.status == "completed"
    assert _table_counts(isolated_database_schema, complete.snapshot_id) == (3, 3, 3)

    conflicting_source_row = SAMPLE_ROWS[0].copy()
    conflicting_source_row[2] = 11.5
    conflict_path = _create_sample_snapshot(
        tmp_path / "conflict", row_count=1, rows=[conflicting_source_row]
    )
    # Register the snapshot, then create a same-identity row with altered source values.
    from fraudstream_ml.snapshots import verify_snapshot

    manifest = verify_snapshot(conflict_path)
    with psycopg.connect(isolated_database_schema) as connection:
        connection.execute(
            "INSERT INTO warehouse_snapshots "
            "(source_sha256, source_file_name, source_schema_version, source_record_count) "
            "VALUES (%s, %s, %s, %s)",
            (
                manifest["snapshot_id"],
                "source.csv",
                manifest["dataset"]["schema_version"],
                manifest["dataset"]["row_count"],
            ),
        )
        connection.execute(
            "INSERT INTO transactions "
            "(source_sha256, source_record_number, step, type, amount, name_orig, "
            "oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest) "
            "VALUES (%s, 1, 1, 'PAYMENT', 999, 'C1', 100, 89.5, 'M1', 0, 10.5)",
            (manifest["snapshot_id"],),
        )

    with pytest.raises(IngestionConflictError, match="different transaction"):
        ingest_snapshot(conflict_path, isolated_database_schema, max_rows=1, chunksize=1)

    with psycopg.connect(isolated_database_schema) as connection:
        assert (
            connection.execute(
                "SELECT count(*) FROM transactions WHERE source_sha256 = %s",
                (manifest["snapshot_id"],),
            ).fetchone()[0]
            == 1
        )
        assert (
            connection.execute(
                "SELECT count(*) FROM transaction_labels WHERE source_sha256 = %s",
                (manifest["snapshot_id"],),
            ).fetchone()[0]
            == 0
        )
        assert connection.execute(
            "SELECT status FROM snapshot_ingestion_runs "
            "WHERE source_sha256 = %s ORDER BY run_id DESC LIMIT 1",
            (manifest["snapshot_id"],),
        ).fetchone() == ("failed",)
