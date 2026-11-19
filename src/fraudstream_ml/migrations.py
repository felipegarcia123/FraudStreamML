"""Small PostgreSQL SQL migration runner with checksum drift detection."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

MIGRATION_LOCK_ID = 730_421_001
MIGRATION_NAME = re.compile(r"^V[0-9]{3}__[a-z0-9_]+\.sql$")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIGRATIONS_DIR = PROJECT_ROOT / "sql" / "migrations"

CREATE_MIGRATION_TABLE = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    checksum CHAR(64) NOT NULL CHECK (checksum ~ '^[0-9a-f]{64}$'),
    applied_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
)
"""


def discover_migrations(migrations_dir: str | Path = DEFAULT_MIGRATIONS_DIR) -> list[Path]:
    """Return versioned SQL migrations in lexical (version) order."""
    directory = Path(migrations_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Migration directory does not exist: {directory}")

    migrations = sorted(directory.glob("V*.sql"))
    invalid = [path.name for path in migrations if not MIGRATION_NAME.fullmatch(path.name)]
    if invalid:
        raise ValueError(f"Invalid migration filename(s): {invalid}")
    if not migrations:
        raise ValueError(f"No versioned SQL migrations found in {directory}")

    versions = [path.stem.split("__", maxsplit=1)[0] for path in migrations]
    if len(versions) != len(set(versions)):
        raise ValueError(f"Duplicate migration version(s): {versions}")
    return migrations


def migration_checksum(path: str | Path) -> str:
    """Return the SHA-256 checksum of a migration file's exact bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_migrations(
    conninfo: str,
    migrations_dir: str | Path = DEFAULT_MIGRATIONS_DIR,
) -> tuple[str, ...]:
    """Apply pending migrations atomically and reject edits to applied versions."""
    if not conninfo.strip():
        raise ValueError("A PostgreSQL connection string is required")

    import psycopg

    migrations = discover_migrations(migrations_dir)
    applied_now: list[str] = []

    with psycopg.connect(conninfo) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK_ID,))
        connection.execute(CREATE_MIGRATION_TABLE)
        applied = dict(
            connection.execute("SELECT version, checksum FROM schema_migrations").fetchall()
        )

        for path in migrations:
            version = path.stem
            checksum = migration_checksum(path)
            previous_checksum = applied.get(version)
            if previous_checksum is not None:
                if previous_checksum.strip() != checksum:
                    raise RuntimeError(
                        f"Applied migration {version} has changed; add a new migration instead"
                    )
                continue

            with connection.transaction():
                # Migration files contain static SQL and no parameter placeholders.
                connection.execute(path.read_text(encoding="utf-8"))
                connection.execute(
                    "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                    (version, checksum),
                )
            applied_now.append(version)

    return tuple(applied_now)
