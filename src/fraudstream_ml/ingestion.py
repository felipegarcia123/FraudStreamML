"""Resumable, chunked ingestion of verified snapshots into PostgreSQL."""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg

from fraudstream_ml.contracts import SOURCE_DATASET_SCHEMA, SOURCE_SCHEMA_VERSION
from fraudstream_ml.profiling import CSV_DTYPES
from fraudstream_ml.snapshots import verify_snapshot

DEFAULT_INGEST_CHUNK_SIZE = 10_000
STAGING_TABLE = "fraudstream_ingestion_stage"
STAGING_COLUMNS = (
    "source_sha256",
    "source_record_number",
    "step",
    "type",
    "amount",
    "name_orig",
    "oldbalance_org",
    "newbalance_orig",
    "name_dest",
    "oldbalance_dest",
    "newbalance_dest",
    "is_fraud",
    "is_flagged_fraud",
)
COPY_STAGE_SQL = f"COPY pg_temp.{STAGING_TABLE} ({', '.join(STAGING_COLUMNS)}) FROM STDIN"


class IngestionConflictError(RuntimeError):
    """Raised when an existing source identity has different stored values."""


class IngestionConsistencyError(RuntimeError):
    """Raised when persisted row counts do not match the verified snapshot."""


@dataclass(frozen=True)
class IngestionResult:
    run_id: int
    snapshot_id: str
    status: str
    rows_read: int
    transaction_rows_inserted: int
    label_rows_inserted: int
    policy_rows_inserted: int
    duration_seconds: float


CREATE_STAGING_TABLE_SQL = f"""
CREATE TEMP TABLE {STAGING_TABLE} (
    source_sha256 CHAR(64) NOT NULL,
    source_record_number BIGINT NOT NULL,
    step INTEGER NOT NULL,
    type TEXT NOT NULL,
    amount NUMERIC(20, 2) NOT NULL,
    name_orig TEXT NOT NULL,
    oldbalance_org NUMERIC(20, 2) NOT NULL,
    newbalance_orig NUMERIC(20, 2) NOT NULL,
    name_dest TEXT NOT NULL,
    oldbalance_dest NUMERIC(20, 2) NOT NULL,
    newbalance_dest NUMERIC(20, 2) NOT NULL,
    is_fraud BOOLEAN NOT NULL,
    is_flagged_fraud BOOLEAN NOT NULL
) ON COMMIT DELETE ROWS
"""

INSERT_TRANSACTIONS_SQL = f"""
INSERT INTO transactions (
    source_sha256, source_record_number, step, type, amount, name_orig,
    oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest
)
SELECT source_sha256, source_record_number, step, type, amount, name_orig,
       oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest
FROM pg_temp.{STAGING_TABLE}
ON CONFLICT (source_sha256, source_record_number) DO NOTHING
"""

INSERT_LABELS_SQL = f"""
INSERT INTO transaction_labels (source_sha256, source_record_number, is_fraud)
SELECT source_sha256, source_record_number, is_fraud
FROM pg_temp.{STAGING_TABLE}
ON CONFLICT (source_sha256, source_record_number) DO NOTHING
"""

INSERT_POLICY_SQL = f"""
INSERT INTO transaction_policy_signals
    (source_sha256, source_record_number, is_flagged_fraud)
SELECT source_sha256, source_record_number, is_flagged_fraud
FROM pg_temp.{STAGING_TABLE}
ON CONFLICT (source_sha256, source_record_number) DO NOTHING
"""


def _to_stage_row(
    snapshot_id: str, record_number: int, source_row: tuple[Any, ...]
) -> tuple[Any, ...]:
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
        is_fraud,
        is_flagged_fraud,
    ) = source_row
    return (
        snapshot_id,
        record_number,
        int(step),
        str(transaction_type),
        Decimal(str(amount)),
        str(name_orig),
        Decimal(str(oldbalance_org)),
        Decimal(str(newbalance_orig)),
        str(name_dest),
        Decimal(str(oldbalance_dest)),
        Decimal(str(newbalance_dest)),
        bool(int(is_fraud)),
        bool(int(is_flagged_fraud)),
    )


def _snapshot_lock_id(snapshot_id: str) -> int:
    return int.from_bytes(bytes.fromhex(snapshot_id[:16]), byteorder="big", signed=True)


def _register_snapshot_and_run(
    connection: psycopg.Connection,
    manifest: dict[str, Any],
) -> int:
    snapshot_id = manifest["snapshot_id"]
    dataset = manifest["dataset"]
    source_file_name = Path(manifest["source"]["file_name"]).name
    expected_rows = dataset["row_count"]

    with connection.transaction():
        connection.execute(CREATE_STAGING_TABLE_SQL)
        connection.execute(
            """
            INSERT INTO warehouse_snapshots
                (source_sha256, source_file_name, source_schema_version, source_record_count)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (source_sha256) DO NOTHING
            """,
            (snapshot_id, source_file_name, SOURCE_SCHEMA_VERSION, expected_rows),
        )
        registered = connection.execute(
            """
            SELECT source_schema_version, source_record_count
            FROM warehouse_snapshots
            WHERE source_sha256 = %s
            """,
            (snapshot_id,),
        ).fetchone()
        if registered != (SOURCE_SCHEMA_VERSION, expected_rows):
            raise IngestionConflictError(
                "The database has conflicting metadata for this snapshot SHA-256"
            )

        connection.execute(
            """
            UPDATE snapshot_ingestion_runs
            SET status = 'interrupted', finished_at = clock_timestamp(),
                failure_class = 'PreviousAttemptDidNotFinish'
            WHERE source_sha256 = %s AND status = 'running'
            """,
            (snapshot_id,),
        )
        run_id = connection.execute(
            """
            INSERT INTO snapshot_ingestion_runs (source_sha256, status, expected_row_count)
            VALUES (%s, 'running', %s)
            RETURNING run_id
            """,
            (snapshot_id, expected_rows),
        ).fetchone()[0]
    return run_id


def _raise_on_conflicting_rows(connection: psycopg.Connection) -> None:
    transaction_mismatches = connection.execute(
        f"""
        SELECT count(*)
        FROM pg_temp.{STAGING_TABLE} AS stage
        JOIN transactions AS stored USING (source_sha256, source_record_number)
        WHERE ROW(
            stored.step, stored.type, stored.amount, stored.name_orig,
            stored.oldbalance_org, stored.newbalance_orig, stored.name_dest,
            stored.oldbalance_dest, stored.newbalance_dest
        ) IS DISTINCT FROM ROW(
            stage.step, stage.type, stage.amount, stage.name_orig,
            stage.oldbalance_org, stage.newbalance_orig, stage.name_dest,
            stage.oldbalance_dest, stage.newbalance_dest
        )
        """
    ).fetchone()[0]
    label_mismatches = connection.execute(
        f"""
        SELECT count(*)
        FROM pg_temp.{STAGING_TABLE} AS stage
        JOIN transaction_labels AS stored USING (source_sha256, source_record_number)
        WHERE stored.is_fraud IS DISTINCT FROM stage.is_fraud
        """
    ).fetchone()[0]
    policy_mismatches = connection.execute(
        f"""
        SELECT count(*)
        FROM pg_temp.{STAGING_TABLE} AS stage
        JOIN transaction_policy_signals AS stored USING (source_sha256, source_record_number)
        WHERE stored.is_flagged_fraud IS DISTINCT FROM stage.is_flagged_fraud
        """
    ).fetchone()[0]
    if transaction_mismatches or label_mismatches or policy_mismatches:
        raise IngestionConflictError(
            "Existing rows share a source identity but contain different transaction, label, "
            "or policy values"
        )


def _verify_persisted_counts(
    connection: psycopg.Connection,
    snapshot_id: str,
    expected_rows: int,
) -> None:
    for table in ("transactions", "transaction_labels", "transaction_policy_signals"):
        count, min_record, max_record = connection.execute(
            f"""
            SELECT count(*), min(source_record_number), max(source_record_number)
            FROM {table}
            WHERE source_sha256 = %s
            """,
            (snapshot_id,),
        ).fetchone()
        if count != expected_rows or min_record != 1 or max_record != expected_rows:
            raise IngestionConsistencyError(
                f"{table} has {count} rows for snapshot {snapshot_id}; expected "
                f"a contiguous range of {expected_rows} records"
            )


def ingest_snapshot(
    snapshot_path: str | Path,
    conninfo: str,
    *,
    max_rows: int | None,
    chunksize: int = DEFAULT_INGEST_CHUNK_SIZE,
) -> IngestionResult:
    """Ingest a verified snapshot in committed, resumable chunks.

    ``max_rows`` must be supplied explicitly. Use a positive value for a bounded
    run or ``None`` only for an explicitly authorized full import.
    """
    if not conninfo.strip():
        raise ValueError("A PostgreSQL connection string is required")
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be greater than zero, or None for a full import")
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")

    snapshot_directory = Path(snapshot_path)
    manifest = verify_snapshot(snapshot_directory)
    if manifest["dataset"]["schema_version"] != SOURCE_SCHEMA_VERSION:
        raise ValueError("Snapshot schema version does not match the source Pandera contract")

    snapshot_id = manifest["snapshot_id"]
    expected_rows = manifest["dataset"]["row_count"]
    requested_rows = expected_rows if max_rows is None else min(max_rows, expected_rows)
    artifact_path = snapshot_directory / manifest["artifact"]["file_name"]
    started = time.perf_counter()
    rows_read = 0
    inserted_transactions = 0
    inserted_labels = 0
    inserted_policy = 0
    run_id: int | None = None
    lock_id = _snapshot_lock_id(snapshot_id)

    with psycopg.connect(conninfo, autocommit=True) as connection:
        connection.execute("SELECT pg_advisory_lock(%s)", (lock_id,))
        try:
            run_id = _register_snapshot_and_run(connection, manifest)
            with pd.read_csv(
                artifact_path,
                compression="gzip",
                chunksize=chunksize,
                dtype=CSV_DTYPES,
            ) as chunks:
                for chunk in chunks:
                    remaining = requested_rows - rows_read
                    if remaining <= 0:
                        break
                    if len(chunk) > remaining:
                        chunk = chunk.iloc[:remaining]
                    validated = SOURCE_DATASET_SCHEMA.validate(chunk, lazy=True)
                    batch_rows = len(validated)
                    first_record_number = rows_read + 1

                    with connection.transaction():
                        connection.execute(f"TRUNCATE pg_temp.{STAGING_TABLE}")
                        with connection.cursor().copy(COPY_STAGE_SQL) as copy:
                            for offset, row in enumerate(
                                validated.itertuples(index=False, name=None)
                            ):
                                copy.write_row(
                                    _to_stage_row(
                                        snapshot_id,
                                        first_record_number + offset,
                                        row,
                                    )
                                )

                        _raise_on_conflicting_rows(connection)
                        transaction_rows = connection.execute(INSERT_TRANSACTIONS_SQL).rowcount
                        label_rows = connection.execute(INSERT_LABELS_SQL).rowcount
                        policy_rows = connection.execute(INSERT_POLICY_SQL).rowcount
                        connection.execute(
                            """
                            UPDATE snapshot_ingestion_runs
                            SET rows_read = rows_read + %s,
                                transaction_rows_inserted = transaction_rows_inserted + %s,
                                label_rows_inserted = label_rows_inserted + %s,
                                policy_rows_inserted = policy_rows_inserted + %s
                            WHERE run_id = %s
                            """,
                            (batch_rows, transaction_rows, label_rows, policy_rows, run_id),
                        )

                    rows_read += batch_rows
                    inserted_transactions += transaction_rows
                    inserted_labels += label_rows
                    inserted_policy += policy_rows

            if rows_read != requested_rows:
                raise IngestionConsistencyError(
                    f"Read {rows_read} rows, but the requested ingestion expected {requested_rows}"
                )

            status = "completed" if rows_read == expected_rows else "partial"
            with connection.transaction():
                if status == "completed":
                    _verify_persisted_counts(connection, snapshot_id, expected_rows)
                connection.execute(
                    """
                    UPDATE snapshot_ingestion_runs
                    SET status = %s, finished_at = clock_timestamp()
                    WHERE run_id = %s
                    """,
                    (status, run_id),
                )

            return IngestionResult(
                run_id=run_id,
                snapshot_id=snapshot_id,
                status=status,
                rows_read=rows_read,
                transaction_rows_inserted=inserted_transactions,
                label_rows_inserted=inserted_labels,
                policy_rows_inserted=inserted_policy,
                duration_seconds=time.perf_counter() - started,
            )
        except Exception as error:
            if run_id is not None:
                try:
                    with connection.transaction():
                        connection.execute(
                            """
                            UPDATE snapshot_ingestion_runs
                            SET status = 'failed', finished_at = clock_timestamp(),
                                failure_class = %s
                            WHERE run_id = %s AND status = 'running'
                            """,
                            (type(error).__name__, run_id),
                        )
                except psycopg.Error:
                    pass
            raise
        finally:
            try:
                connection.execute("SELECT pg_advisory_unlock(%s)", (lock_id,))
            except psycopg.Error:
                # A lost connection releases its session-level advisory lock server-side.
                pass
