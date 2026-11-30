from __future__ import annotations

import os
import shutil
from pathlib import Path
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg", reason="install project dependencies for PostgreSQL tests")
from psycopg import sql  # noqa: E402
from psycopg.conninfo import make_conninfo  # noqa: E402

from fraudstream_ml.migrations import DEFAULT_MIGRATIONS_DIR, apply_migrations  # noqa: E402
from fraudstream_ml.prediction_store import validate_local_integration_conninfo  # noqa: E402


@pytest.fixture
def isolated_database_schema():
    base_conninfo = os.getenv("FRAUDSTREAM_TEST_DATABASE_URL")
    if not base_conninfo:
        pytest.skip("set FRAUDSTREAM_TEST_DATABASE_URL to a disposable local PostgreSQL database")
    validate_local_integration_conninfo(base_conninfo)

    schema_name = f"test_{uuid4().hex}"
    with psycopg.connect(base_conninfo, autocommit=True) as admin_connection:
        admin_connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
        isolated_conninfo = make_conninfo(
            base_conninfo,
            options=f"-c search_path={schema_name}",
        )
        try:
            yield isolated_conninfo
        finally:
            admin_connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
            )


def insert_snapshot(connection, source_sha256: str, record_count: int) -> None:
    connection.execute(
        """
        INSERT INTO warehouse_snapshots
            (source_sha256, source_file_name, source_schema_version, source_record_count)
        VALUES (%s, %s, %s, %s)
        """,
        (source_sha256, "sample.csv", "paysim_source_v1", record_count),
    )


def insert_transaction(connection, source_sha256: str, record_number: int) -> None:
    connection.execute(
        """
        INSERT INTO transactions (
            source_sha256, source_record_number, step, type, amount, name_orig,
            oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest
        ) VALUES (%s, %s, 1, 'PAYMENT', 10.50, 'C1', 20.00, 9.50, 'M1', 0.00, 10.50)
        """,
        (source_sha256, record_number),
    )


@pytest.mark.integration
def test_migrations_are_repeatable_and_detect_edits(
    isolated_database_schema: str,
    tmp_path: Path,
) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    migration = DEFAULT_MIGRATIONS_DIR / "V001__warehouse_core.sql"
    shutil.copyfile(migration, migrations_dir / migration.name)

    assert apply_migrations(isolated_database_schema, migrations_dir) == ("V001__warehouse_core",)
    assert apply_migrations(isolated_database_schema, migrations_dir) == ()

    with psycopg.connect(isolated_database_schema) as connection:
        assert connection.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == 1

    changed_migration = migrations_dir / migration.name
    changed_migration.write_text(
        changed_migration.read_text(encoding="utf-8") + "\n-- drift\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="has changed"):
        apply_migrations(isolated_database_schema, migrations_dir)


@pytest.mark.integration
def test_transaction_identity_and_data_are_separated(
    isolated_database_schema: str,
) -> None:
    apply_migrations(isolated_database_schema)
    first_snapshot = "a" * 64
    second_snapshot = "b" * 64

    with psycopg.connect(isolated_database_schema) as connection:
        insert_snapshot(connection, first_snapshot, 2)
        insert_snapshot(connection, second_snapshot, 1)
        insert_transaction(connection, first_snapshot, 1)
        insert_transaction(connection, first_snapshot, 2)
        insert_transaction(connection, second_snapshot, 1)

        connection.execute(
            "INSERT INTO transaction_labels (source_sha256, source_record_number, is_fraud) "
            "VALUES (%s, %s, TRUE)",
            (first_snapshot, 1),
        )
        connection.execute(
            "INSERT INTO transaction_policy_signals "
            "(source_sha256, source_record_number, is_flagged_fraud) VALUES (%s, %s, FALSE)",
            (first_snapshot, 1),
        )
        with pytest.raises(psycopg.errors.UniqueViolation):
            with connection.transaction():
                insert_transaction(connection, first_snapshot, 1)

        feature_columns = [
            column.name
            for column in connection.execute(
                "SELECT * FROM inference_features_v1 LIMIT 0"
            ).description
        ]
        assert feature_columns == ["step", "type", "amount"]
        assert connection.execute(
            "SELECT label_available_at IS NULL, label_recorded_at IS NOT NULL "
            "FROM transaction_labels"
        ).fetchone() == (True, True)
        assert connection.execute(
            "SELECT signal_observed_at IS NULL, signal_recorded_at IS NOT NULL "
            "FROM transaction_policy_signals"
        ).fetchone() == (True, True)
        assert connection.execute("SELECT count(*) FROM transactions").fetchone()[0] == 3


@pytest.mark.integration
def test_database_rejects_invalid_rows_and_orphan_labels(
    isolated_database_schema: str,
) -> None:
    apply_migrations(isolated_database_schema)
    source_sha256 = "c" * 64

    with psycopg.connect(isolated_database_schema) as connection:
        insert_snapshot(connection, source_sha256, 1)
        with pytest.raises(psycopg.errors.CheckViolation):
            with connection.transaction():
                connection.execute(
                    """
                    INSERT INTO transactions (
                        source_sha256, source_record_number, step, type, amount, name_orig,
                        oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest
                    ) VALUES (%s, 1, 0, 'PAYMENT', 10.50, 'C1', 20.00, 9.50, 'M1', 0.00, 10.50)
                    """,
                    (source_sha256,),
                )

        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            with connection.transaction():
                connection.execute(
                    "INSERT INTO transaction_labels "
                    "(source_sha256, source_record_number, is_fraud) VALUES (%s, 1, TRUE)",
                    (source_sha256,),
                )

        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            with connection.transaction():
                insert_transaction(connection, "d" * 64, 1)
