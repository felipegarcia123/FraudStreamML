from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import fraudstream_ml.batch_scoring as batch_scoring
import fraudstream_ml.prediction_store as store
import fraudstream_ml.prediction_store_cli as store_cli
import fraudstream_ml.serving as serving
from fraudstream_ml.batch_scoring import OUTPUT_COLUMNS
from fraudstream_ml.experiment_store import ArtifactIntegrityError
from fraudstream_ml.features import load_feature_config
from fraudstream_ml.serving import EXPECTED_RUN_ID, EXPECTED_SELECTION_ID, EXPECTED_THRESHOLD


class _Scaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values


class _Estimator:
    classes_ = np.asarray([0, 1], dtype=np.int8)

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        scores = np.full(len(values), 0.5)
        return np.column_stack((1 - scores, scores))


def _manifest() -> dict:
    return {
        "batch_id": "c" * 64,
        "rows_scored": 1,
        "identity": {
            "selection_id": EXPECTED_SELECTION_ID,
            "run_id": EXPECTED_RUN_ID,
            "threshold": EXPECTED_THRESHOLD,
            "model_sha256": "a" * 64,
            "feature_variant": "without_step",
            "feature_config_sha256": "b" * 64,
            "input_sha256": "d" * 64,
            "experiment_id": "experiment-synthetic",
            "protocol_version": "fraudstream_batch_scoring_v1",
            "output_columns": list(OUTPUT_COLUMNS),
        },
        "model": {
            "selection_id": EXPECTED_SELECTION_ID,
            "run_id": EXPECTED_RUN_ID,
            "experiment_id": "experiment-synthetic",
            "sha256": "a" * 64,
            "threshold": EXPECTED_THRESHOLD,
            "calibrated_probability": False,
        },
        "features": {
            "variant": "without_step",
            "config_sha256": "b" * 64,
            "columns": [
                "amount",
                "type__cash_in",
                "type__cash_out",
                "type__debit",
                "type__payment",
                "type__transfer",
            ],
        },
        "files": {"predictions.csv": {"sha256": "e" * 64}},
        "input": {"sha256": "d" * 64, "columns": ["record_id", "type", "amount"]},
        "execution": {"chunksize": 1},
    }


def test_parse_source_record_identity() -> None:
    assert store.parse_source_record_id("a" * 64 + ":17") == ("a" * 64, 17)
    for invalid in ("synthetic-0001", "a" * 64 + ":0", "A" * 64 + ":1", "a" * 64 + ":1x"):
        with pytest.raises(store.PredictionStoreError):
            store.parse_source_record_id(invalid)


def test_validate_pinned_batch_provenance() -> None:
    metadata = store._validate_batch_manifest(_manifest(), "c" * 64)
    assert metadata["selection_id"] == EXPECTED_SELECTION_ID
    assert metadata["expected_rows"] == 1
    assert metadata["feature_variant"] == "without_step"

    altered = _manifest()
    altered["model"]["selection_id"] = "f" * 64
    with pytest.raises(store.PredictionStoreError, match="pinned"):
        store._validate_batch_manifest(altered, "c" * 64)


def test_prediction_rows_are_read_in_chunks_and_validate_threshold(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(
            {
                "row_number": 1,
                "record_id": "a" * 64 + ":1",
                "type": "TRANSFER",
                "amount": "10",
                "risk_score": "0.5",
                "threshold": str(EXPECTED_THRESHOLD),
                "is_flagged": str(0.5 >= EXPECTED_THRESHOLD).lower(),
                "model_run_id": EXPECTED_RUN_ID,
                "selection_id": EXPECTED_SELECTION_ID,
            }
        )
        writer.writerow(
            {
                "row_number": 2,
                "record_id": "a" * 64 + ":2",
                "type": "PAYMENT",
                "amount": "10",
                "risk_score": "1.0",
                "threshold": str(EXPECTED_THRESHOLD),
                "is_flagged": "true",
                "model_run_id": EXPECTED_RUN_ID,
                "selection_id": EXPECTED_SELECTION_ID,
            }
        )

    chunks = list(
        store._prediction_rows(
            path,
            batch_id="c" * 64,
            model_run_id=EXPECTED_RUN_ID,
            selection_id=EXPECTED_SELECTION_ID,
            threshold=EXPECTED_THRESHOLD,
            chunksize=1,
        )
    )
    assert [len(chunk) for chunk in chunks] == [1, 1]
    assert chunks[0][0][1:3] == ("a" * 64, 1)

    content = path.read_text(encoding="utf-8").replace("0.9693944359657961", "0.8", 1)
    path.write_text(content, encoding="utf-8")
    with pytest.raises(store.PredictionStoreError):
        list(
            store._prediction_rows(
                path,
                batch_id="c" * 64,
                model_run_id=EXPECTED_RUN_ID,
                selection_id=EXPECTED_SELECTION_ID,
                threshold=EXPECTED_THRESHOLD,
                chunksize=10,
            )
        )


def test_audit_requires_exactly_one_selector() -> None:
    with pytest.raises(ValueError, match="Choose exactly"):
        store.audit_predictions(object())  # type: ignore[arg-type]


def test_integration_connection_must_be_local_and_explicitly_test_named() -> None:
    store.validate_local_integration_conninfo("dbname=fraudstream_test host=localhost")
    with pytest.raises(store.PredictionStoreError, match="database name"):
        store.validate_local_integration_conninfo("dbname=fraudstream host=localhost")
    with pytest.raises(store.PredictionStoreError, match="must be local"):
        store.validate_local_integration_conninfo("dbname=fraudstream_test host=db.example.com")
    with pytest.raises(store.PredictionStoreError, match="explicit network guard"):
        store.validate_local_integration_conninfo("dbname=fraudstream_test host=postgres port=5432")
    store.validate_local_integration_conninfo(
        "dbname=fraudstream_test host=postgres port=5432",
        allow_docker_network=True,
    )


def test_cli_routes_only_the_isolated_test_database_to_compose_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from psycopg.conninfo import conninfo_to_dict

    monkeypatch.setenv(
        "FRAUDSTREAM_TEST_DATABASE_URL",
        "postgresql://fraudstream:synthetic-pass@127.0.0.1:54329/fraudstreamml_integration_test",
    )
    monkeypatch.setenv("FRAUDSTREAM_DOCKER_TEST_DATABASE", "1")
    routed = conninfo_to_dict(store_cli._test_database_url())
    assert routed["host"] == "postgres"
    assert routed["port"] == "5432"
    assert routed["dbname"] == "fraudstreamml_integration_test"
    assert routed["user"] == "fraudstream"


def test_batch_root_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ArtifactIntegrityError, match="non-symlink"):
        store.persist_verified_batch(object(), link, "c" * 64)  # type: ignore[arg-type]


def test_altered_published_batch_is_rejected_before_database_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = serving.ServingSettings(
        selection_id=EXPECTED_SELECTION_ID,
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
        threshold=EXPECTED_THRESHOLD,
        selection_id=EXPECTED_SELECTION_ID,
        run_id=EXPECTED_RUN_ID,
        experiment_id="synthetic-experiment",
        model_sha256="a" * 64,
    )
    monkeypatch.setattr(batch_scoring, "load_verified_model", lambda _: model)
    input_path = tmp_path / "input.csv"
    input_path.write_text("record_id,type,amount\nsynthetic,TRANSFER,1\n", encoding="utf-8")
    result = batch_scoring.run_batch(
        input_path,
        tmp_path / "batches",
        settings=settings,
    )
    result.output_path.write_text(result.output_path.read_text(encoding="utf-8") + "tampered\n")

    with pytest.raises(ArtifactIntegrityError, match="failed integrity"):
        store.persist_verified_batch(
            object(),
            tmp_path / "batches",
            result.batch_id,  # type: ignore[arg-type]
        )
