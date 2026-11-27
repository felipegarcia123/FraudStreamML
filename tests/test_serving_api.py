from __future__ import annotations

import hashlib
import importlib.metadata
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier

import fraudstream_ml.serving as serving
from fraudstream_ml.api import create_app
from fraudstream_ml.experiment_store import (
    REPRODUCIBILITY_FILES,
    ArtifactIntegrityError,
    canonical_json,
    file_sha256,
    publish_bundle,
)
from fraudstream_ml.experiments import _to_matrix
from fraudstream_ml.features import FeatureBatch, load_feature_config, transform_features
from fraudstream_ml.model_selection import freeze_model_selection


class FrozenTestScaler:
    fit_calls = 0

    def fit(self, values: np.ndarray) -> FrozenTestScaler:
        type(self).fit_calls += 1
        raise AssertionError("Serving must never fit the frozen scaler")

    def transform(self, values: np.ndarray) -> np.ndarray:
        return values / 100.0


class SyntheticHistGradientBoosting(HistGradientBoostingClassifier):
    fit_calls = 0
    classes_ = np.asarray([0, 1], dtype=np.int8)

    def fit(self, *args: Any, **kwargs: Any) -> SyntheticHistGradientBoosting:
        type(self).fit_calls += 1
        raise AssertionError("Serving must never fit the frozen estimator")

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        score = np.clip(0.2 + matrix[:, 0] * 0.1 + matrix[:, 1] * 0.05, 0.0, 1.0)
        return np.column_stack((1.0 - score, score))


def _synthetic_bundle(tmp_path: Path) -> dict[str, Any]:
    artifact_root = tmp_path / "artifacts"
    selection_root = tmp_path / "selections"
    config = load_feature_config(variant="without_step")
    run_id = serving.EXPECTED_RUN_ID
    other_run_id = "9fa595bf50fc49cb88c52640b1de9054"
    snapshot_id = "f" * 64
    current_versions = {
        package: importlib.metadata.version(package)
        for package in ("numpy", "pandas", "scikit-learn", "scipy")
    }
    environment = {
        "python_version": serving.platform.python_version(),
        "system": serving.platform.system(),
        "machine": serving.platform.machine(),
        "numpy_version": np.__version__,
        "pandas_version": current_versions["pandas"],
        "scikit_learn_version": serving.sklearn.__version__,
        "candidate_package_version": serving.sklearn.__version__,
        "locked_dependency_versions": current_versions,
    }
    runtime_sources = {name: file_sha256(name) for name in REPRODUCIBILITY_FILES}
    source_hashes = runtime_sources
    git = {
        "available": True,
        "commit": "synthetic-test-commit",
        "dirty": False,
        "dirty_sha256": None,
        "status": "clean",
        "reproducible_clean": True,
    }
    feature_values = {"variant": "without_step", "config_sha256": config.sha256}
    snapshot_values = {"snapshot_id": snapshot_id}
    fingerprint = {
        "identity_schema": "synthetic-serving-test",
        "source_sha256": source_hashes,
        "git": git,
        "inputs": {"snapshot": snapshot_values, "features": feature_values},
        "runtime": {"system": "synthetic", "machine": "synthetic"},
    }

    def add_candidate(
        candidate_id: str,
        candidate_run_id: str,
        average_precision: float,
        model_payload: bytes,
    ) -> None:
        experiment_id = hashlib.sha256(
            canonical_json(fingerprint | {"candidate": candidate_id})
        ).hexdigest()
        candidate_fingerprint = fingerprint | {"candidate": candidate_id}
        reproduction = {
            "experiment_id": experiment_id,
            "run_id": candidate_run_id,
            "fingerprint": candidate_fingerprint,
            "reproducible_clean": True,
        }
        report = {
            "report_version": 2,
            "run_id": candidate_run_id,
            "experiment_id": experiment_id,
            "candidate": {
                "id": candidate_id,
                "version": f"{candidate_id}_v1",
                "parameters": {"random_state": 42},
            },
            "snapshot": {
                "snapshot_id": snapshot_id,
                "source_sha256": snapshot_id,
                "artifact_sha256": "a" * 64,
                "row_count": 10,
            },
            "selection": {
                "mode": "full_train",
                "official_comparison_eligible": True,
                "feature_variant": "without_step",
                "selection_metric": "average_precision",
                "threshold_source": "validation_only",
            },
            "training": {
                "split": "train",
                "rows_used": 8,
                "rows_available": 8,
                "class_counts_used": {"0": 6, "1": 2},
            },
            "validation": {"split": "validation", "complete": True, "rows": 2},
            "configuration": {
                "variant": "without_step",
                "feature_version": config.feature_version,
                "feature_config_sha256": config.sha256,
                "recall_at_k": 1000,
                "class_balance": "inverse_frequency_from_training_rows",
                "seed": 42,
                "chunksize": 50000,
                "catalog_version": "experiments_v1",
                "catalog_sha256": "synthetic-catalog-hash",
            },
            "metrics": {
                "average_precision": average_precision,
                "recall_at_k": {
                    "requested_k": 1000,
                    "k_used": 2,
                    "recall": 1.0,
                    "tie_order": "stable_source_order",
                },
                "f1": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "threshold": serving.EXPECTED_THRESHOLD,
                "threshold_objective": "maximum_validation_f1",
            },
            "resources": {},
            "environment": environment,
            "reproducibility": {"git": git, "reproducible_clean": True},
            "artifacts": {},
        }
        publish_bundle(
            artifact_root,
            run_id=candidate_run_id,
            experiment_id=experiment_id,
            model_payload=model_payload,
            report=report,
            reproduction=reproduction,
        )

    serialized_model = {
        "estimator": SyntheticHistGradientBoosting(),
        "scaler": FrozenTestScaler(),
        "feature_variant": "without_step",
        "feature_version": config.feature_version,
        "feature_config_sha256": config.sha256,
        "feature_columns": list(config.output_columns),
        "snapshot_id": snapshot_id,
        "candidate_id": serving.EXPECTED_CANDIDATE_ID,
    }
    selected_payload = pickle.dumps(serialized_model, protocol=5)
    add_candidate(
        serving.EXPECTED_CANDIDATE_ID,
        run_id,
        0.8,
        selected_payload,
    )
    add_candidate("random_forest", other_run_id, 0.6, b"alternative-model")
    selection = freeze_model_selection(
        artifact_root,
        [run_id, other_run_id],
        selection_root=selection_root,
    )
    return {
        "artifact_root": artifact_root,
        "selection_root": selection_root,
        "selection": selection,
        "settings": serving.ServingSettings(
            selection_id=selection["selection_id"],
            artifact_root=artifact_root,
            selection_root=selection_root,
        ),
        "selected_model_path": artifact_root / "runs" / run_id / "model.pkl",
    }


@pytest.fixture
def serving_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    fixture = _synthetic_bundle(tmp_path)
    monkeypatch.setattr(serving, "EXPECTED_SELECTION_ID", fixture["selection"]["selection_id"])
    return fixture


def test_verified_loader_checks_selection_hashes_and_feature_order(
    serving_fixture: dict[str, Any],
) -> None:
    model = serving.load_verified_model(serving_fixture["settings"])

    assert model.selection_id == serving_fixture["selection"]["selection_id"]
    assert model.run_id == serving.EXPECTED_RUN_ID
    assert model.threshold == serving.EXPECTED_THRESHOLD
    assert model.feature_config.output_columns == serving.EXPECTED_FEATURE_COLUMNS
    assert model.model_sha256 == file_sha256(serving_fixture["selected_model_path"])


@pytest.mark.parametrize("target", ["selection", "model"])
def test_integrity_failure_prevents_model_deserialization(
    serving_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    if target == "selection":
        path = (
            serving_fixture["selection_root"]
            / serving_fixture["selection"]["selection_id"]
            / "selection.json"
        )
        path.write_bytes(
            path.read_bytes().replace(b"hist_gradient_boosting", b"hist_gradient_boostinX")
        )
    else:
        serving_fixture["selected_model_path"].write_bytes(b"tampered-model")

    def unexpected_deserialize(payload: bytes) -> Any:
        raise AssertionError("Integrity checks must precede pickle.loads")

    monkeypatch.setattr(serving.pickle, "loads", unexpected_deserialize)
    with pytest.raises(ArtifactIntegrityError):
        serving.load_verified_model(serving_fixture["settings"])


def test_environment_selection_id_cannot_select_an_arbitrary_model(
    serving_fixture: dict[str, Any],
) -> None:
    settings = serving.ServingSettings(
        selection_id="0" * 64,
        artifact_root=serving_fixture["artifact_root"],
        selection_root=serving_fixture["selection_root"],
    )
    with pytest.raises(ArtifactIntegrityError, match="not the pinned"):
        serving.load_verified_model(settings)


def test_direct_features_match_original_training_matrix_and_score(
    serving_fixture: dict[str, Any],
) -> None:
    model = serving.load_verified_model(serving_fixture["settings"])
    source = pd.DataFrame(
        [{"step": 1, "type": "TRANSFER", "amount": 150000.0}],
        columns=["step", "type", "amount"],
    )
    features = transform_features(source, model.feature_config)
    batch = FeatureBatch(
        X=features,
        y=pd.Series([0], dtype="int8"),
        source_record_numbers=pd.Series([1], dtype="int64"),
        steps=pd.Series([1], dtype="int64"),
        snapshot_id="synthetic",
        source_schema_version="paysim_source_v1",
        feature_version=model.feature_config.feature_version,
        feature_config_sha256=model.feature_config.sha256,
        variant="without_step",
        split=None,
    )
    training_matrix = _to_matrix(batch, model.feature_config, model.scaler)
    serving_matrix = serving._inference_matrix("TRANSFER", 150000.0, model)
    assert np.array_equal(serving_matrix, training_matrix)

    expected_score = float(model.estimator.predict_proba(training_matrix)[0, 1])
    result = serving.score_transaction("TRANSFER", 150000.0, model)
    assert result.risk_score == expected_score
    assert result.threshold == serving.EXPECTED_THRESHOLD
    assert result.calibrated_probability is False


def test_health_readiness_and_model_load_once(serving_fixture: dict[str, Any]) -> None:
    calls = 0
    model = serving.load_verified_model(serving_fixture["settings"])

    def load_once(settings: serving.ServingSettings) -> serving.FrozenModel:
        nonlocal calls
        calls += 1
        return model

    app = create_app(settings=serving_fixture["settings"], model_loader=load_once)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "alive"}
        assert client.get("/ready").json() == {"status": "ready"}
        assert client.get("/ready").json() == {"status": "ready"}
        assert calls == 1
    assert app.state.scorer is None


def test_health_and_safe_readiness_when_model_load_fails(
    serving_fixture: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail_load(settings: serving.ServingSettings) -> serving.FrozenModel:
        raise RuntimeError("private /Users/person/model.pkl path")

    app = create_app(settings=serving_fixture["settings"], model_loader=fail_load)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/v1/score", json={"type": "TRANSFER", "amount": 2.0}).status_code == 503
    assert "/Users/person" not in caplog.text


@pytest.mark.parametrize(
    "transaction_type",
    ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
)
def test_all_transaction_types_are_supported(
    serving_fixture: dict[str, Any],
    transaction_type: str,
) -> None:
    model = serving.load_verified_model(serving_fixture["settings"])
    result = serving.score_transaction(transaction_type, 150000.0, model)
    assert np.isfinite(result.risk_score)


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "UNKNOWN", "amount": 1.0},
        {"type": "TRANSFER", "amount": -1.0},
        {"type": "TRANSFER", "amount": 1.0, "step": 632},
        {"type": "TRANSFER", "amount": 1},
        {"type": "TRANSFER"},
    ],
)
def test_invalid_or_extra_request_data_is_rejected(
    serving_fixture: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    model = serving.load_verified_model(serving_fixture["settings"])
    app = create_app(
        settings=serving_fixture["settings"],
        model_loader=lambda _: model,
    )
    with TestClient(app) as client:
        response = client.post("/v1/score", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid score request"}


@pytest.mark.parametrize("special", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_amount_is_rejected(
    serving_fixture: dict[str, Any],
    special: str,
) -> None:
    model = serving.load_verified_model(serving_fixture["settings"])
    app = create_app(settings=serving_fixture["settings"], model_loader=lambda _: model)
    with TestClient(app) as client:
        response = client.post(
            "/v1/score",
            content=f'{{"type":"TRANSFER","amount":{special}}}',
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid score request"}


def test_http_response_matches_direct_score_and_fixed_threshold(
    serving_fixture: dict[str, Any],
) -> None:
    model = serving.load_verified_model(serving_fixture["settings"])
    direct = serving.score_transaction("TRANSFER", 150000.0, model)
    app = create_app(settings=serving_fixture["settings"], model_loader=lambda _: model)
    with TestClient(app) as client:
        response = client.post("/v1/score", json={"type": "TRANSFER", "amount": 150000.0})
    assert response.status_code == 200
    assert response.json() == {
        "risk_score": direct.risk_score,
        "threshold": serving.EXPECTED_THRESHOLD,
        "is_flagged": direct.is_flagged,
        "model_run_id": serving.EXPECTED_RUN_ID,
        "calibrated_probability": False,
    }


def test_http_scoring_never_fits_model_or_scaler(serving_fixture: dict[str, Any]) -> None:
    SyntheticHistGradientBoosting.fit_calls = 0
    FrozenTestScaler.fit_calls = 0
    model = serving.load_verified_model(serving_fixture["settings"])
    app = create_app(settings=serving_fixture["settings"], model_loader=lambda _: model)
    with TestClient(app) as client:
        response = client.post("/v1/score", json={"type": "PAYMENT", "amount": 7.0})
    assert response.status_code == 200
    assert SyntheticHistGradientBoosting.fit_calls == 0
    assert FrozenTestScaler.fit_calls == 0
