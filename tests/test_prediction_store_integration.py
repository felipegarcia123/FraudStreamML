from __future__ import annotations

import csv
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

import fraudstream_ml.batch_scoring as batch_scoring
import fraudstream_ml.prediction_store as prediction_store
import fraudstream_ml.serving as serving
from fraudstream_ml.features import load_feature_config
from fraudstream_ml.migrations import apply_migrations
from fraudstream_ml.prediction_store import (
    PredictionConflictError,
    audit_predictions,
    persist_verified_batch,
    validate_local_integration_conninfo,
)

psycopg = pytest.importorskip("psycopg")


class _Scaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values / 100


class _Estimator:
    classes_ = np.asarray([0, 1], dtype=np.int8)

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        score = np.clip(0.25 + values[:, 0] * 0.2, 0, 1)
        return np.column_stack((1 - score, score))


@pytest.fixture
def integration_schema():
    base_conninfo = os.getenv("FRAUDSTREAM_TEST_DATABASE_URL")
    if not base_conninfo:
        pytest.skip("set FRAUDSTREAM_TEST_DATABASE_URL to an isolated local PostgreSQL database")
    validate_local_integration_conninfo(base_conninfo)
    schema_name = f"test_prediction_store_{uuid4().hex}"
    with psycopg.connect(base_conninfo, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
        conninfo = make_conninfo(base_conninfo, options=f"-c search_path={schema_name}")
        try:
            apply_migrations(conninfo)
            yield conninfo
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name)))


@pytest.fixture
def synthetic_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source_sha256 = "a" * 64
    settings = serving.ServingSettings(
        selection_id=serving.EXPECTED_SELECTION_ID,
        artifact_root=tmp_path / "artifacts",
        selection_root=tmp_path / "selections",
    )
    selection_dir = settings.selection_root / settings.selection_id
    selection_dir.mkdir(parents=True)
    (selection_dir / "selection.json").write_text('{"synthetic":true}\n', encoding="utf-8")
    model = serving.FrozenModel(
        estimator=_Estimator(),
        scaler=_Scaler(),
        feature_config=load_feature_config(variant="without_step"),
        threshold=serving.EXPECTED_THRESHOLD,
        selection_id=serving.EXPECTED_SELECTION_ID,
        run_id=serving.EXPECTED_RUN_ID,
        experiment_id="integration-synthetic",
        model_sha256="b" * 64,
    )
    monkeypatch.setattr(batch_scoring, "load_verified_model", lambda _: model)
    monkeypatch.setattr(
        prediction_store,
        "verify_frozen_selection",
        lambda *_args, **_kwargs: {
            "selected": {"run_id": model.run_id, "model_sha256": model.model_sha256}
        },
    )
    input_path = tmp_path / "source.csv"
    with input_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(batch_scoring.INPUT_COLUMNS)
        writer.writerow((f"{source_sha256}:1", "TRANSFER", "500"))
    result = batch_scoring.run_batch(
        input_path,
        tmp_path / "batches",
        settings=settings,
        chunksize=1,
    )
    return {
        "root": tmp_path / "batches",
        "batch_id": result.batch_id,
        "source_sha256": source_sha256,
        "model": model,
    }


def _seed_warehouse(conninfo: str, source_sha256: str, rows: int = 1) -> None:
    with psycopg.connect(conninfo) as connection:
        connection.execute(
            """INSERT INTO warehouse_snapshots
               (source_sha256, source_file_name, source_schema_version, source_record_count)
               VALUES (%s, 'synthetic.csv', 'synthetic_v1', %s)""",
            (source_sha256, rows),
        )
        for number in range(1, rows + 1):
            connection.execute(
                """INSERT INTO transactions (
                    source_sha256, source_record_number, step, type, amount, name_orig,
                    oldbalance_org, newbalance_orig, name_dest, oldbalance_dest, newbalance_dest
                ) VALUES (%s, %s, 1, 'TRANSFER', 500, 'origin', 500, 0, 'dest', 0, 500)""",
                (source_sha256, number),
            )


@pytest.mark.integration
def test_migration_and_idempotent_import_with_audit(
    integration_schema: str, synthetic_batch: dict, tmp_path: Path
) -> None:
    _seed_warehouse(integration_schema, synthetic_batch["source_sha256"])
    with psycopg.connect(integration_schema) as connection:
        first = persist_verified_batch(
            connection, synthetic_batch["root"], synthetic_batch["batch_id"], chunksize=1
        )
        second = persist_verified_batch(
            connection, synthetic_batch["root"], synthetic_batch["batch_id"], chunksize=7
        )
        assert (first.rows_inserted, first.rows_reused) == (1, 0)
        assert (second.rows_inserted, second.rows_reused) == (0, 1)
        by_transaction = audit_predictions(
            connection, source_sha256=synthetic_batch["source_sha256"], source_record_number=1
        )
        by_batch = audit_predictions(connection, batch_id=synthetic_batch["batch_id"])
        by_model = audit_predictions(
            connection,
            model_run_id=serving.EXPECTED_RUN_ID,
            selection_id=serving.EXPECTED_SELECTION_ID,
        )
        assert len(by_transaction) == len(by_batch) == len(by_model) == 1
        assert by_transaction[0]["batch_id"] == synthetic_batch["batch_id"]
        assert connection.execute("SELECT count(*) FROM transactions").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM transaction_labels").fetchone()[0] == 0
        assert (
            connection.execute("SELECT count(*) FROM transaction_policy_signals").fetchone()[0] == 0
        )
        tables = {
            row[0]
            for row in connection.execute(
                """SELECT table_name FROM information_schema.tables
                   WHERE table_schema = current_schema()"""
            )
        }
        assert {"transactions", "transaction_labels", "transaction_policy_signals"} <= tables


@pytest.mark.integration
def test_conflict_and_foreign_key_failure_roll_back_batch(
    integration_schema: str, synthetic_batch: dict
) -> None:
    _seed_warehouse(integration_schema, synthetic_batch["source_sha256"])
    with psycopg.connect(integration_schema) as connection:
        persist_verified_batch(connection, synthetic_batch["root"], synthetic_batch["batch_id"])
        with connection.transaction():
            connection.execute(
                "UPDATE transaction_predictions SET risk_score = 0.5, is_flagged = FALSE "
                "WHERE batch_id = %s",
                (synthetic_batch["batch_id"],),
            )
        with pytest.raises(PredictionConflictError):
            persist_verified_batch(connection, synthetic_batch["root"], synthetic_batch["batch_id"])

    # A new valid batch with an unknown warehouse identity must fail its FK and leave no parent.
    source_hash = "c" * 64
    input_path = synthetic_batch["root"].parent / "orphan.csv"
    with input_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(batch_scoring.INPUT_COLUMNS)
        writer.writerow((f"{source_hash}:1", "TRANSFER", "500"))
    settings = serving.ServingSettings(
        selection_id=serving.EXPECTED_SELECTION_ID,
        artifact_root=synthetic_batch["root"].parent / "artifacts",
        selection_root=synthetic_batch["root"].parent / "selections",
    )
    # Reuse the synthetic selection/model loader installed by the fixture.
    orphan = batch_scoring.run_batch(input_path, synthetic_batch["root"], settings=settings)
    with psycopg.connect(integration_schema) as connection:
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            persist_verified_batch(connection, synthetic_batch["root"], orphan.batch_id)
        assert (
            connection.execute(
                "SELECT count(*) FROM prediction_batches WHERE batch_id = %s", (orphan.batch_id,)
            ).fetchone()[0]
            == 0
        )
