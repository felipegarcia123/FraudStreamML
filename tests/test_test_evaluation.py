from __future__ import annotations

import csv
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fraudstream_ml.test_evaluation as evaluation
from fraudstream_ml.contracts import SOURCE_COLUMNS
from fraudstream_ml.experiment_store import ArtifactIntegrityError, canonical_json, publish_bundle
from fraudstream_ml.features import load_feature_config
from fraudstream_ml.model_selection import freeze_model_selection
from fraudstream_ml.snapshots import create_snapshot


class FrozenIdentityScaler:
    def fit(self, values: np.ndarray) -> FrozenIdentityScaler:
        raise AssertionError("The test evaluator must not fit a scaler")

    def transform(self, values: np.ndarray) -> np.ndarray:
        return values


class NeverFitEstimator:
    fit_calls = 0
    classes_ = np.asarray([0, 1], dtype=np.int8)

    def fit(self, *args: Any, **kwargs: Any) -> NeverFitEstimator:
        type(self).fit_calls += 1
        raise AssertionError("The test evaluator must not train")

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        scores = np.clip(matrix[:, 0] / 100.0, 0.0, 1.0)
        return np.column_stack((1.0 - scores, scores))


def _synthetic_snapshot(directory: Path) -> tuple[Path, dict[str, Any]]:
    source = directory / "synthetic_test.csv"
    rows = [
        [632, "PAYMENT", 10.0, "C1", 100.0, 90.0, "M1", 0.0, 10.0, 0, 0],
        [632, "TRANSFER", 20.0, "C2", 80.0, 60.0, "C3", 0.0, 20.0, 1, 0],
        [633, "CASH_OUT", 30.0, "C4", 90.0, 60.0, "C5", 0.0, 30.0, 0, 0],
        [634, "CASH_IN", 40.0, "C6", 100.0, 60.0, "M2", 0.0, 40.0, 1, 0],
    ]
    with source.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(rows)
    result = create_snapshot(source, directory / "snapshots", chunksize=2)
    return result.path, result.manifest


def _publish_candidate(
    artifact_root: Path,
    snapshot_manifest: dict[str, Any],
    *,
    run_id: str,
    candidate_id: str,
    average_precision: float,
    model_feature_hash: str,
) -> Path:
    feature_config = load_feature_config(variant="without_step")
    git = {
        "available": True,
        "commit": "synthetic-commit",
        "dirty": False,
        "dirty_sha256": None,
        "status": "clean",
        "reproducible_clean": True,
    }
    fingerprint = {
        "identity_schema": "synthetic-evaluation-test",
        "source_sha256": {},
        "git": git,
        "inputs": {
            "snapshot": {"snapshot_id": snapshot_manifest["snapshot_id"]},
            "features": {"config_sha256": feature_config.sha256},
        },
        "runtime": {"system": "synthetic", "machine": "synthetic"},
    }
    experiment_id = hashlib.sha256(canonical_json(fingerprint)).hexdigest()
    reproduction = {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "fingerprint": fingerprint,
        "reproducible_clean": True,
    }
    model = {
        "estimator": NeverFitEstimator(),
        "scaler": FrozenIdentityScaler(),
        "feature_variant": "without_step",
        "feature_version": feature_config.feature_version,
        "feature_config_sha256": model_feature_hash,
        "feature_columns": list(feature_config.output_columns),
        "snapshot_id": snapshot_manifest["snapshot_id"],
        "candidate_id": candidate_id,
    }
    report = {
        "report_version": 2,
        "run_id": run_id,
        "experiment_id": experiment_id,
        "candidate": {
            "id": candidate_id,
            "version": f"{candidate_id}_v1",
            "parameters": {"random_state": 42},
        },
        "snapshot": {
            "snapshot_id": snapshot_manifest["snapshot_id"],
            "source_sha256": snapshot_manifest["source"]["sha256"],
            "artifact_sha256": snapshot_manifest["artifact"]["sha256"],
            "row_count": snapshot_manifest["dataset"]["row_count"],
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
            "rows_used": 2,
            "rows_available": 2,
            "class_counts_used": {"0": 1, "1": 1},
        },
        "validation": {"split": "validation", "complete": True, "rows": 2},
        "configuration": {
            "variant": "without_step",
            "feature_version": feature_config.feature_version,
            "feature_config_sha256": feature_config.sha256,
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
            "threshold": 0.25,
            "threshold_objective": "maximum_validation_f1",
        },
        "resources": {},
        "environment": {"python_version": "3.12.test", "locked_dependency_versions": {}},
        "reproducibility": {"git": git, "reproducible_clean": True},
        "artifacts": {},
    }
    return publish_bundle(
        artifact_root,
        run_id=run_id,
        experiment_id=experiment_id,
        model_payload=pickle.dumps(model, protocol=5),
        report=report,
        reproduction=reproduction,
    )


def _evaluation_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    incompatible_model_features: bool = False,
) -> dict[str, Any]:
    snapshot_path, snapshot_manifest = _synthetic_snapshot(tmp_path)
    feature_config = load_feature_config(variant="without_step")
    artifact_root = tmp_path / "experiments"
    selection_root = tmp_path / "selections"
    selected_run_id = evaluation.EXPECTED_RUN_ID
    other_run_id = "9fa595bf50fc49cb88c52640b1de9054"
    _publish_candidate(
        artifact_root,
        snapshot_manifest,
        run_id=selected_run_id,
        candidate_id="hist_gradient_boosting",
        average_precision=0.8,
        model_feature_hash=(
            "wrong-feature-hash" if incompatible_model_features else feature_config.sha256
        ),
    )
    _publish_candidate(
        artifact_root,
        snapshot_manifest,
        run_id=other_run_id,
        candidate_id="random_forest",
        average_precision=0.6,
        model_feature_hash=feature_config.sha256,
    )
    selection = freeze_model_selection(
        artifact_root,
        [selected_run_id, other_run_id],
        selection_root=selection_root,
    )
    monkeypatch.setattr(evaluation, "EXPECTED_SELECTION_ID", selection["selection_id"])
    return {
        "snapshot_path": snapshot_path,
        "snapshot_manifest": snapshot_manifest,
        "artifact_root": artifact_root,
        "selection_root": selection_root,
        "selection": selection,
        "evaluation_root": tmp_path / "evaluations",
        "token": evaluation.authorization_token_for(
            selection["selection_id"], snapshot_manifest["snapshot_id"]
        ),
    }


def _evaluate(fixture: dict[str, Any]) -> dict[str, Any]:
    return evaluation.evaluate_frozen_test(
        selection_root=fixture["selection_root"],
        artifact_root=fixture["artifact_root"],
        selection_id=fixture["selection"]["selection_id"],
        snapshot_path=fixture["snapshot_path"],
        authorization_token=fixture["token"],
        confirm_final_test_evaluation=True,
        evaluation_root=fixture["evaluation_root"],
        chunksize=2,
    )


def test_preflight_verifies_model_without_opening_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch)

    def fail_if_opened(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Preflight must not open the snapshot")

    monkeypatch.setattr(evaluation, "verify_snapshot", fail_if_opened)
    prepared = evaluation.verify_evaluation_preparation(
        selection_root=fixture["selection_root"],
        artifact_root=fixture["artifact_root"],
        selection_id=fixture["selection"]["selection_id"],
        snapshot_path=fixture["snapshot_path"],
    )
    assert prepared["prepared"] is True
    assert prepared["test_snapshot_opened"] is False
    assert prepared["feature_variant"] == "without_step"


@pytest.mark.parametrize("altered", ["selection", "bundle"])
def test_altered_selection_or_model_bundle_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    altered: str,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch)
    if altered == "selection":
        path = fixture["selection_root"] / fixture["selection"]["selection_id"] / "selection.json"
        content = path.read_bytes()
        path.write_bytes(content.replace(b"hist_gradient_boosting", b"hist_gradient_boostinX"))
    else:
        model_path = fixture["artifact_root"] / "runs" / evaluation.EXPECTED_RUN_ID / "model.pkl"
        model_path.write_bytes(b"altered-model")

    with pytest.raises(ArtifactIntegrityError):
        evaluation.verify_evaluation_preparation(
            selection_root=fixture["selection_root"],
            artifact_root=fixture["artifact_root"],
            selection_id=fixture["selection"]["selection_id"],
            snapshot_path=fixture["snapshot_path"],
        )


def test_threshold_must_match_frozen_validation_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch)
    original = evaluation.verify_frozen_selection

    def changed_threshold(*args: Any, **kwargs: Any) -> dict[str, Any]:
        selection = original(*args, **kwargs)
        selection["selected"]["validation_threshold"]["value"] += 0.01
        return selection

    monkeypatch.setattr(evaluation, "verify_frozen_selection", changed_threshold)
    with pytest.raises(ArtifactIntegrityError, match="threshold differs"):
        evaluation.verify_evaluation_preparation(
            selection_root=fixture["selection_root"],
            artifact_root=fixture["artifact_root"],
            selection_id=fixture["selection"]["selection_id"],
            snapshot_path=fixture["snapshot_path"],
        )


def test_incompatible_model_features_are_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch, incompatible_model_features=True)
    with pytest.raises(ArtifactIntegrityError, match="incompatible with frozen features"):
        evaluation.verify_evaluation_preparation(
            selection_root=fixture["selection_root"],
            artifact_root=fixture["artifact_root"],
            selection_id=fixture["selection"]["selection_id"],
            snapshot_path=fixture["snapshot_path"],
        )


def test_explicit_authorization_scores_without_retraining_and_publishes_immutably(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch)
    NeverFitEstimator.fit_calls = 0

    with pytest.raises(evaluation.EvaluationAuthorizationError):
        evaluation.evaluate_frozen_test(
            selection_root=fixture["selection_root"],
            artifact_root=fixture["artifact_root"],
            selection_id=fixture["selection"]["selection_id"],
            snapshot_path=fixture["snapshot_path"],
            authorization_token="wrong",
            confirm_final_test_evaluation=False,
            evaluation_root=fixture["evaluation_root"],
        )

    result = _evaluate(fixture)
    report = result["report"]
    assert NeverFitEstimator.fit_calls == 0
    assert report["test_snapshot"]["evaluated_rows"] == 4
    assert report["features"]["variant"] == "without_step"
    assert report["decision_threshold"]["value"] == 0.25
    assert report["decision_threshold"]["recalculated_on_test"] is False
    assert report["metrics"]["fraud_prevalence"] == 0.5
    assert report["metrics"]["recall_at_k"]["tie_order"] == "stable_source_order"
    report_path = (
        fixture["evaluation_root"] / result["manifest"]["evaluation_id"] / "evaluation.json"
    )
    original = report_path.read_bytes()
    assert (
        evaluation.verify_published_evaluation(
            fixture["evaluation_root"],
            result["manifest"]["evaluation_id"],
            selection_root=fixture["selection_root"],
            artifact_root=fixture["artifact_root"],
        )["report"]
        == report
    )
    report_path.write_bytes(original.replace(b"0.25", b"0.26", 1))
    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        evaluation.verify_published_evaluation(
            fixture["evaluation_root"],
            result["manifest"]["evaluation_id"],
            selection_root=fixture["selection_root"],
            artifact_root=fixture["artifact_root"],
        )
    report_path.write_bytes(original)
    with pytest.raises(evaluation.EvaluationConflict):
        _evaluate(fixture)
    assert report_path.read_bytes() == original


def test_repeated_test_snapshot_is_rejected_before_reading_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch)
    _evaluate(fixture)

    def fail_if_read(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Duplicate detection must precede test data access")

    monkeypatch.setattr(evaluation, "verify_snapshot", fail_if_read)
    monkeypatch.setattr(evaluation, "iter_snapshot_batches", fail_if_read)
    with pytest.raises(evaluation.EvaluationConflict):
        _evaluate(fixture)


def test_interrupted_publication_leaves_identifiable_failed_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _evaluation_fixture(tmp_path, monkeypatch)

    def fail_rename(*args: Any, **kwargs: Any) -> None:
        raise OSError("synthetic publication interruption")

    monkeypatch.setattr(evaluation.os, "rename", fail_rename)
    with pytest.raises(OSError, match="publication interruption"):
        _evaluate(fixture)
    staging = list((fixture["evaluation_root"] / ".staging").iterdir())
    assert len(staging) == 1
    attempt = json.loads((staging[0] / "attempt.json").read_text())
    assert attempt["status"] == "failed"
    assert not list(fixture["evaluation_root"].glob("*/manifest.json"))


def test_recall_at_k_uses_stable_source_order_for_score_ties() -> None:
    metrics = evaluation.evaluate_frozen_scores(
        np.asarray([1, 0, 1, 0], dtype=np.int8),
        np.asarray([0.9, 0.9, 0.8, 0.7]),
        frozen_threshold=0.5,
        recall_at_k=1,
    )
    assert metrics["average_precision"] > 0.0
    assert metrics["threshold"] == 0.5
    assert metrics["threshold_recalculated_on_test"] is False
    assert metrics["precision_at_k"]["positive_rows_in_top_k"] == 1
    assert metrics["recall_at_k"]["value"] == 0.5
    assert metrics["recall_at_k"]["tie_order"] == "stable_source_order"
