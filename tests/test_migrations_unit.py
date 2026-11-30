from pathlib import Path

from fraudstream_ml.migrations import (
    discover_migrations,
    migration_checksum,
)


def test_discover_migrations_returns_version_order(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "V002__second.sql").write_text("SELECT 2;", encoding="utf-8")
    (migrations_dir / "V001__first.sql").write_text("SELECT 1;", encoding="utf-8")

    assert [path.name for path in discover_migrations(migrations_dir)] == [
        "V001__first.sql",
        "V002__second.sql",
    ]


def test_migration_checksum_hashes_exact_file_bytes(tmp_path: Path) -> None:
    migration = tmp_path / "V001__first.sql"
    migration.write_bytes(b"SELECT 1;\n")

    assert migration_checksum(migration) == (
        "b4e0497804e46e0a0b0b8c31975b062152d551bac49c3c2e80932567b4085dcd"
    )


def test_prediction_store_migration_is_additive_and_references_transactions() -> None:
    migrations = discover_migrations()
    migration = next(path for path in migrations if path.name == "V003__prediction_store.sql")
    sql = migration.read_text(encoding="utf-8").upper()

    assert "CREATE TABLE PREDICTION_BATCHES" in sql
    assert "CREATE TABLE TRANSACTION_PREDICTIONS" in sql
    assert "REFERENCES TRANSACTIONS (SOURCE_SHA256, SOURCE_RECORD_NUMBER)" in sql
    assert "REFERENCES PREDICTION_BATCHES" in sql
    assert not any(statement in sql for statement in ("DROP TABLE", "TRUNCATE", "DELETE FROM"))
