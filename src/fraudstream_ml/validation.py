"""Streaming end-to-end checks for PaySim snapshots and PostgreSQL imports."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg

from fraudstream_ml.contracts import (
    BALANCE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    INFERENCE_FEATURE_COLUMNS,
    POLICY_SIGNAL_COLUMN,
    SOURCE_COLUMNS,
    SOURCE_DATASET_SCHEMA,
    SOURCE_SCHEMA_VERSION,
    TARGET_COLUMN,
)
from fraudstream_ml.features import load_feature_config, split_for_step
from fraudstream_ml.profiling import CSV_DTYPES
from fraudstream_ml.snapshots import verify_snapshot

DEFAULT_VALIDATION_CHUNK_SIZE = 50_000
FEATURE_CONFIG = load_feature_config()
PARTITIONS = FEATURE_CONFIG.temporal_partitions
DB_FEATURE_COLUMNS = tuple(INFERENCE_FEATURE_COLUMNS)
DB_FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "is_fraud",
        "is_flagged_fraud",
        "name_orig",
        "name_dest",
        "oldbalance_org",
        "newbalance_orig",
        "oldbalance_dest",
        "newbalance_dest",
        *FORBIDDEN_FEATURE_COLUMNS,
        *BALANCE_COLUMNS,
        TARGET_COLUMN,
        POLICY_SIGNAL_COLUMN,
    }
)


def _partition_for_step(step: int) -> str | None:
    return split_for_step(step, PARTITIONS)


def inference_view_check(columns: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Check the versioned inference view against its exact allowlist."""
    actual = tuple(columns)
    leaked = sorted(DB_FORBIDDEN_FEATURE_COLUMNS.intersection(actual))
    return {
        "name": "inference_view_allowlist",
        "passed": actual == DB_FEATURE_COLUMNS and not leaked,
        "actual_columns": list(actual),
        "expected_columns": list(DB_FEATURE_COLUMNS),
        "forbidden_columns_found": leaked,
    }


def _partition_summary(
    row_counts: Counter[str],
    fraud_counts: Counter[str],
    type_counts: dict[str, Counter[str]],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for name, minimum, maximum in PARTITIONS:
        rows = row_counts[name]
        fraud = fraud_counts[name]
        output[name] = {
            "step_min": minimum,
            "step_max": maximum,
            "rows": rows,
            "fraud": fraud,
            "non_fraud": rows - fraud,
            "fraud_rate": fraud / rows if rows else None,
            "transaction_types": dict(sorted(type_counts[name].items())),
        }
    return output


def inspect_snapshot(
    snapshot_path: str | Path,
    *,
    chunksize: int = DEFAULT_VALIDATION_CHUNK_SIZE,
) -> dict[str, Any]:
    """Verify and profile a complete snapshot with bounded memory."""
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")

    manifest = verify_snapshot(snapshot_path)
    return _inspect_verified_snapshot(snapshot_path, manifest, chunksize=chunksize)


def _inspect_verified_snapshot(
    snapshot_path: str | Path,
    manifest: dict[str, Any],
    *,
    chunksize: int,
) -> dict[str, Any]:
    artifact_path = Path(snapshot_path) / manifest["artifact"]["file_name"]
    row_count = 0
    class_counts: Counter[int] = Counter()
    type_counts: Counter[str] = Counter()
    step_counts: Counter[int] = Counter()
    partition_rows: Counter[str] = Counter()
    partition_fraud: Counter[str] = Counter()
    partition_types: dict[str, Counter[str]] = {name: Counter() for name, _, _ in PARTITIONS}
    unassigned_steps = 0
    step_assignments: dict[int, str] = {}
    conflicting_step_assignments = 0
    minimum_step: int | None = None
    maximum_step: int | None = None

    chunks = pd.read_csv(artifact_path, compression="gzip", chunksize=chunksize, dtype=CSV_DTYPES)
    for chunk in chunks:
        validated = SOURCE_DATASET_SCHEMA.validate(chunk, lazy=True)
        row_count += len(validated)
        for step, transaction_type, fraud in validated[["step", "type", TARGET_COLUMN]].itertuples(
            index=False, name=None
        ):
            simulated_step = int(step)
            transaction_kind = str(transaction_type)
            label = int(fraud)
            class_counts[label] += 1
            type_counts[transaction_kind] += 1
            step_counts[simulated_step] += 1
            minimum_step = (
                simulated_step if minimum_step is None else min(minimum_step, simulated_step)
            )
            maximum_step = (
                simulated_step if maximum_step is None else max(maximum_step, simulated_step)
            )
            partition = _partition_for_step(simulated_step)
            if partition is None:
                unassigned_steps += 1
                continue
            previous_partition = step_assignments.setdefault(simulated_step, partition)
            if previous_partition != partition:
                conflicting_step_assignments += 1
            partition_rows[partition] += 1
            partition_fraud[partition] += label
            partition_types[partition][transaction_kind] += 1

    expected_rows = manifest["dataset"]["row_count"]
    checks = [
        {
            "name": "manifest_row_count_matches_csv",
            "passed": row_count == expected_rows,
            "actual": row_count,
            "expected": expected_rows,
        },
        {
            "name": "snapshot_source_record_ordinals_are_contiguous",
            "passed": row_count > 0,
            "identity_definition": "(snapshot_sha256, 1-based CSV record ordinal after header)",
            "actual_minimum": 1 if row_count else None,
            "actual_maximum": row_count if row_count else None,
            "distinct_ordinals": row_count,
            "rows_scanned": row_count,
        },
        {
            "name": "manifest_step_range_matches_csv",
            "passed": minimum_step == manifest["dataset"]["step_min"]
            and maximum_step == manifest["dataset"]["step_max"],
            "actual": {"min": minimum_step, "max": maximum_step},
            "expected": {
                "min": manifest["dataset"]["step_min"],
                "max": manifest["dataset"]["step_max"],
            },
        },
        {
            "name": "manifest_distinct_steps_match_csv",
            "passed": len(step_counts) == manifest["dataset"]["distinct_steps"],
            "actual": len(step_counts),
            "expected": manifest["dataset"]["distinct_steps"],
        },
        {
            "name": "all_steps_belong_to_declared_partitions",
            "passed": unassigned_steps == 0,
            "actual_unassigned_rows": unassigned_steps,
            "expected_unassigned_rows": 0,
        },
        {
            "name": "each_step_belongs_to_exactly_one_partition",
            "passed": conflicting_step_assignments == 0,
            "actual_conflicting_step_assignments": conflicting_step_assignments,
            "expected_conflicting_step_assignments": 0,
        },
        {
            "name": "partition_counts_cover_snapshot",
            "passed": sum(partition_rows.values()) == row_count,
            "actual_partition_rows": sum(partition_rows.values()),
            "expected_rows": row_count,
        },
        {
            "name": "class_and_type_distributions_cover_snapshot",
            "passed": sum(class_counts.values()) == row_count
            and sum(type_counts.values()) == row_count,
            "actual_class_rows": sum(class_counts.values()),
            "actual_type_rows": sum(type_counts.values()),
            "expected_rows": row_count,
        },
    ]
    return {
        "status": "passed" if all(check["passed"] for check in checks) else "failed",
        "snapshot_id": manifest["snapshot_id"],
        "source_sha256": manifest["source"]["sha256"],
        "artifact_sha256": manifest["artifact"]["sha256"],
        "schema_version": manifest["dataset"]["schema_version"],
        "row_count_manifest": expected_rows,
        "row_count_scanned": row_count,
        "record_identity": {
            "definition": "(snapshot_sha256, 1-based CSV record ordinal after header)",
            "minimum_ordinal": 1 if row_count else None,
            "maximum_ordinal": row_count if row_count else None,
            "distinct_ordinals": row_count,
        },
        "columns": list(SOURCE_COLUMNS),
        "step": {
            "meaning": "PaySim simulated ordinal hour; not a calendar timestamp",
            "minimum": minimum_step,
            "maximum": maximum_step,
            "distinct_values": len(step_counts),
        },
        "classes": {
            "non_fraud": class_counts[0],
            "fraud": class_counts[1],
            "fraud_rate": class_counts[1] / row_count if row_count else None,
        },
        "transaction_types": dict(sorted(type_counts.items())),
        "partitions": _partition_summary(partition_rows, partition_fraud, partition_types),
        "temporal_partition_config": {
            "feature_version": FEATURE_CONFIG.feature_version,
            "feature_config_sha256": FEATURE_CONFIG.sha256,
            "ranges": [
                {"name": name, "step_min": low, "step_max": high} for name, low, high in PARTITIONS
            ],
        },
        "unassigned_step_rows": unassigned_steps,
        "checks": checks,
    }


def _expected_database_row(record_number: int, row: tuple[Any, ...]) -> tuple[Any, ...]:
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
    ) = row
    return (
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


def _check(name: str, actual: Any, expected: Any) -> dict[str, Any]:
    return {"name": name, "passed": actual == expected, "actual": actual, "expected": expected}


def validate_postgres_snapshot(
    snapshot_path: str | Path,
    conninfo: str,
    manifest: dict[str, Any],
    *,
    chunksize: int = DEFAULT_VALIDATION_CHUNK_SIZE,
) -> dict[str, Any]:
    """Compare imported snapshot rows and inference schema in a read-only transaction."""
    if not conninfo.strip():
        raise ValueError("A PostgreSQL connection string is required")
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")

    snapshot_id = manifest["snapshot_id"]
    expected_total = manifest["dataset"]["row_count"]
    checks: list[dict[str, Any]] = []
    mismatch_examples: list[dict[str, Any]] = []
    transaction_count = 0
    label_count = 0
    policy_count = 0
    verified_attribute_rows = 0

    with psycopg.connect(conninfo) as connection:
        with connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")

            migration_rows = connection.execute(
                "SELECT version FROM schema_migrations "
                "WHERE version IN ('V001__warehouse_core', 'V002__snapshot_ingestion_runs') "
                "ORDER BY version"
            ).fetchall()
            applied_versions = [row[0] for row in migration_rows]
            checks.append(
                _check(
                    "required_migrations_applied",
                    applied_versions,
                    ["V001__warehouse_core", "V002__snapshot_ingestion_runs"],
                )
            )

            registered = connection.execute(
                "SELECT source_schema_version, source_record_count "
                "FROM warehouse_snapshots WHERE source_sha256 = %s",
                (snapshot_id,),
            ).fetchone()
            checks.append(
                _check(
                    "snapshot_registered_with_manifest_metadata",
                    registered,
                    (SOURCE_SCHEMA_VERSION, expected_total),
                )
            )
            ingestion_runs = connection.execute(
                """
                SELECT run_id, status, expected_row_count, rows_read,
                       transaction_rows_inserted, label_rows_inserted,
                       policy_rows_inserted, started_at, finished_at
                FROM snapshot_ingestion_runs
                WHERE source_sha256 = %s
                ORDER BY run_id
                """,
                (snapshot_id,),
            ).fetchall()
            checks.append(
                {
                    "name": "snapshot_has_consistent_ingestion_history",
                    "passed": bool(ingestion_runs)
                    and all(run[2] == expected_total for run in ingestion_runs)
                    and all(
                        run[1] in {"running", "completed", "partial", "failed", "interrupted"}
                        for run in ingestion_runs
                    ),
                    "run_count": len(ingestion_runs),
                    "statuses": [run[1] for run in ingestion_runs],
                    "expected_row_counts": sorted({run[2] for run in ingestion_runs}),
                    "manifest_row_count": expected_total,
                }
            )

            table_stats: dict[str, tuple[int, int, int | None, int | None]] = {}
            for table in ("transactions", "transaction_labels", "transaction_policy_signals"):
                count, unique_count, minimum, maximum = connection.execute(
                    f"""
                    SELECT count(*), count(DISTINCT source_record_number),
                           min(source_record_number), max(source_record_number)
                    FROM {table}
                    WHERE source_sha256 = %s
                    """,
                    (snapshot_id,),
                ).fetchone()
                table_stats[table] = (count, unique_count, minimum, maximum)
                checks.append(
                    {
                        "name": f"{table}_unique_contiguous_prefix",
                        "passed": unique_count == count
                        and (count == 0 or (minimum == 1 and maximum == count)),
                        "actual": {
                            "rows": count,
                            "distinct_record_numbers": unique_count,
                            "minimum_record_number": minimum,
                            "maximum_record_number": maximum,
                        },
                    }
                )

            transaction_count = table_stats["transactions"][0]
            label_count = table_stats["transaction_labels"][0]
            policy_count = table_stats["transaction_policy_signals"][0]
            has_completed_run = any(run[1] == "completed" for run in ingestion_runs)
            checks.append(
                {
                    "name": "completed_run_matches_complete_snapshot_rows",
                    "passed": not has_completed_run or transaction_count == expected_total,
                    "completed_run_exists": has_completed_run,
                    "imported_rows": transaction_count,
                    "snapshot_rows": expected_total,
                }
            )
            checks.append(
                {
                    "name": "imported_rows_do_not_exceed_snapshot",
                    "passed": transaction_count <= expected_total,
                    "actual": transaction_count,
                    "expected_maximum": expected_total,
                }
            )
            for table, count in (
                ("transaction_labels", label_count),
                ("transaction_policy_signals", policy_count),
            ):
                missing = connection.execute(
                    f"""
                    SELECT count(*)
                    FROM transactions AS t
                    LEFT JOIN {table} AS child USING (source_sha256, source_record_number)
                    WHERE t.source_sha256 = %s AND child.source_sha256 IS NULL
                    """,
                    (snapshot_id,),
                ).fetchone()[0]
                orphaned = connection.execute(
                    f"""
                    SELECT count(*)
                    FROM {table} AS child
                    LEFT JOIN transactions AS t USING (source_sha256, source_record_number)
                    WHERE child.source_sha256 = %s AND t.source_sha256 IS NULL
                    """,
                    (snapshot_id,),
                ).fetchone()[0]
                checks.append(
                    {
                        "name": f"{table}_matches_transactions",
                        "passed": count == transaction_count and missing == 0 and orphaned == 0,
                        "actual": {
                            "rows": count,
                            "missing_for_transaction": missing,
                            "orphaned": orphaned,
                        },
                        "expected_transaction_rows": transaction_count,
                    }
                )

            feature_cursor = connection.execute("SELECT * FROM inference_features_v1 LIMIT 0")
            feature_columns = tuple(column.name for column in feature_cursor.description)
            checks.append(inference_view_check(feature_columns))

            non_null_label_times, non_null_policy_times = connection.execute(
                """
                SELECT
                    (SELECT count(*) FROM transaction_labels
                     WHERE source_sha256 = %s AND label_available_at IS NOT NULL),
                    (SELECT count(*) FROM transaction_policy_signals
                     WHERE source_sha256 = %s AND signal_observed_at IS NOT NULL)
                """,
                (snapshot_id, snapshot_id),
            ).fetchone()

            tx_prefix_is_contiguous = table_stats["transactions"][1] == transaction_count and (
                transaction_count == 0 or table_stats["transactions"][2:] == (1, transaction_count)
            )
            if tx_prefix_is_contiguous and transaction_count <= expected_total:
                artifact_path = Path(snapshot_path) / manifest["artifact"]["file_name"]
                chunks = pd.read_csv(
                    artifact_path,
                    compression="gzip",
                    chunksize=chunksize,
                    dtype=CSV_DTYPES,
                )
                scanned = 0
                for chunk in chunks:
                    remaining = transaction_count - scanned
                    if remaining <= 0:
                        break
                    source_chunk = SOURCE_DATASET_SCHEMA.validate(chunk.iloc[:remaining], lazy=True)
                    start = scanned + 1
                    end = scanned + len(source_chunk)
                    stored_rows = connection.execute(
                        """
                        SELECT t.source_record_number, t.step, t.type, t.amount, t.name_orig,
                               t.oldbalance_org, t.newbalance_orig, t.name_dest,
                               t.oldbalance_dest, t.newbalance_dest,
                               l.is_fraud, p.is_flagged_fraud
                        FROM transactions AS t
                        LEFT JOIN transaction_labels AS l
                          USING (source_sha256, source_record_number)
                        LEFT JOIN transaction_policy_signals AS p
                          USING (source_sha256, source_record_number)
                        WHERE t.source_sha256 = %s
                          AND t.source_record_number BETWEEN %s AND %s
                        ORDER BY t.source_record_number
                        """,
                        (snapshot_id, start, end),
                    ).fetchall()
                    expected_rows = [
                        _expected_database_row(start + offset, row)
                        for offset, row in enumerate(
                            source_chunk.itertuples(index=False, name=None)
                        )
                    ]
                    if len(stored_rows) != len(expected_rows):
                        mismatch_examples.append(
                            {
                                "record_range": [start, end],
                                "snapshot_rows": len(expected_rows),
                                "joined_postgres_rows": len(stored_rows),
                            }
                        )
                    for expected, actual in zip(expected_rows, stored_rows, strict=False):
                        if expected != actual and len(mismatch_examples) < 10:
                            mismatch_examples.append(
                                {
                                    "source_record_number": expected[0],
                                    "snapshot_row": [str(value) for value in expected],
                                    "postgres_row": [str(value) for value in actual],
                                }
                            )
                    scanned += len(source_chunk)
                    verified_attribute_rows += min(len(stored_rows), len(expected_rows))
                attributes_match = (
                    not mismatch_examples and verified_attribute_rows == transaction_count
                )
            else:
                attributes_match = False

            checks.append(
                {
                    "name": "stored_attributes_labels_and_policy_match_snapshot_prefix",
                    "passed": attributes_match,
                    "verified_rows": verified_attribute_rows,
                    "expected_rows": transaction_count,
                    "mismatch_examples": mismatch_examples,
                }
            )

    passed = all(check["passed"] for check in checks)
    return {
        "status": "passed" if passed else "failed",
        "read_only": True,
        "snapshot_id": snapshot_id,
        "snapshot_rows": expected_total,
        "imported_rows": transaction_count,
        "coverage_fraction": transaction_count / expected_total if expected_total else None,
        "ingestion_runs": [
            {
                "run_id": run[0],
                "status": run[1],
                "expected_row_count": run[2],
                "rows_read": run[3],
                "transaction_rows_inserted": run[4],
                "label_rows_inserted": run[5],
                "policy_rows_inserted": run[6],
                "started_at": run[7].isoformat() if run[7] else None,
                "finished_at": run[8].isoformat() if run[8] else None,
            }
            for run in ingestion_runs
        ],
        "table_rows": {
            "transactions": transaction_count,
            "transaction_labels": label_count,
            "transaction_policy_signals": policy_count,
        },
        "non_null_label_available_at_rows": non_null_label_times,
        "non_null_signal_observed_at_rows": non_null_policy_times,
        "step_semantics": "PaySim simulated ordinal hour; not a calendar timestamp",
        "checks": checks,
    }


def build_validation_report(
    snapshot_path: str | Path,
    *,
    conninfo: str | None = None,
    snapshot_only: bool = False,
    chunksize: int = DEFAULT_VALIDATION_CHUNK_SIZE,
) -> dict[str, Any]:
    """Build a reproducible report for snapshot-only or complete end-to-end checks."""
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")
    manifest = verify_snapshot(snapshot_path)
    snapshot_result = _inspect_verified_snapshot(
        snapshot_path,
        manifest,
        chunksize=chunksize,
    )
    report: dict[str, Any] = {
        "report_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "python_version": sys.version.split()[0],
        "chunksize": chunksize,
        "coverage_note": (
            "Snapshot statistics cover every row. PostgreSQL checks cover only rows already "
            "imported for this snapshot."
        ),
        "temporal_split": {
            "step_semantics": "ordinal simulated hour in PaySim; not real calendar time",
            "strategy": [
                {"name": name, "step_min": low, "step_max": high} for name, low, high in PARTITIONS
            ],
            "risks": [
                "PaySim is a simulator; step boundaries do not represent calendar dates.",
                "Fraud prevalence and transaction types may vary across simulated steps.",
                "Validation may guide model selection; the final test interval must remain "
                "reserved.",
                "The source has no label-availability time, so temporal label leakage cannot be "
                "simulated from step alone.",
            ],
        },
        "snapshot": snapshot_result,
    }

    if snapshot_only:
        report["postgres"] = {
            "status": "not_run",
            "reason": "Explicit snapshot-only run; no PostgreSQL connection was opened.",
        }
        report["status"] = "partial" if snapshot_result["status"] == "passed" else "failed"
    elif conninfo:
        try:
            report["postgres"] = validate_postgres_snapshot(
                snapshot_path,
                conninfo,
                manifest,
                chunksize=chunksize,
            )
            report["status"] = (
                "passed"
                if snapshot_result["status"] == "passed"
                and report["postgres"]["status"] == "passed"
                else "failed"
            )
        except Exception as error:
            report["postgres"] = {
                "status": "error",
                "error_class": type(error).__name__,
                "message": str(error),
            }
            report["status"] = "failed"
    else:
        raise ValueError("Provide a PostgreSQL connection string or set snapshot_only=True")
    return report


def write_validation_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write sorted, indented JSON and return the report path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(payload, encoding="utf-8")
    return path
