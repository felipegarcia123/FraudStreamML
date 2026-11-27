"""Verified local inference helpers for the frozen FraudStream model."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import pickle
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from fraudstream_ml.experiment_store import (
    ArtifactIntegrityError,
    file_sha256,
    verify_published_run,
)
from fraudstream_ml.features import FeatureConfig, load_feature_config, transform_features
from fraudstream_ml.model_selection import verify_frozen_selection

EXPECTED_SELECTION_ID = "eb06b98a2b8faaff513a7b17e6f8c8432fdb4ee57e4036c1f73e2b1163dd58f9"
EXPECTED_RUN_ID = "56f895ec207e4e1fbea55695c43a18c0"
EXPECTED_CANDIDATE_ID = "hist_gradient_boosting"
EXPECTED_FEATURE_VARIANT = "without_step"
EXPECTED_THRESHOLD = 0.9693944359657961
EXPECTED_FEATURE_COLUMNS = (
    "amount",
    "type__cash_in",
    "type__cash_out",
    "type__debit",
    "type__payment",
    "type__transfer",
)
EXPECTED_TRANSACTION_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
TRAINING_PIPELINE_SOURCES = (
    "src/fraudstream_ml/features.py",
    "src/fraudstream_ml/experiments.py",
)
REQUIRED_RUNTIME_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "experiments"
DEFAULT_SELECTION_ROOT = PROJECT_ROOT / "artifacts" / "selections"


class FrozenModelLoadError(RuntimeError):
    """The selected model cannot be loaded with its recorded provenance."""


@dataclass(frozen=True)
class ServingSettings:
    """Trusted process configuration; these values are never request parameters."""

    selection_id: str = EXPECTED_SELECTION_ID
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT
    selection_root: Path = DEFAULT_SELECTION_ROOT

    @classmethod
    def from_environment(cls) -> ServingSettings:
        """Read the pinned selection ID from the process environment."""
        import os

        return cls(selection_id=os.environ.get("FRAUDSTREAM_SELECTION_ID", EXPECTED_SELECTION_ID))


@dataclass(frozen=True)
class FrozenModel:
    estimator: HistGradientBoostingClassifier
    scaler: Any
    feature_config: FeatureConfig
    threshold: float
    selection_id: str
    run_id: str
    experiment_id: str
    model_sha256: str


@dataclass(frozen=True)
class RiskScore:
    risk_score: float
    threshold: float
    is_flagged: bool
    model_run_id: str
    calibrated_probability: bool = False


def validate_transaction_type(value: object) -> str:
    """Validate the same fixed transaction type contract used by HTTP and batch."""
    if not isinstance(value, str) or value not in EXPECTED_TRANSACTION_TYPES:
        raise ValueError("Unsupported transaction type")
    return value


def validate_transaction_amount(value: object) -> float:
    """Require the API's finite, non-negative JSON floating-point amount contract."""
    if type(value) is not float or not math.isfinite(value) or value < 0:
        raise ValueError("Amount must be a finite non-negative float")
    return value


def _check_runtime_versions(environment: dict[str, Any]) -> None:
    expected_python = environment.get("python_version")
    if expected_python and platform.python_version() != expected_python:
        raise FrozenModelLoadError("Python version differs from the training environment")
    locked = environment.get("locked_dependency_versions", {})
    for package in REQUIRED_RUNTIME_PACKAGES:
        expected = locked.get(package)
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise FrozenModelLoadError("A model runtime dependency is missing") from error
        if expected is None or actual != expected:
            raise FrozenModelLoadError("A model runtime dependency version differs from training")
    if sklearn.__version__ != environment.get("scikit_learn_version"):
        raise FrozenModelLoadError("scikit-learn version differs from the selected run")
    if np.__version__ != environment.get("numpy_version"):
        raise FrozenModelLoadError("NumPy version differs from the selected run")


def load_verified_model(settings: ServingSettings) -> FrozenModel:
    """Verify selection, source pipeline, dependency versions, then deserialize once."""
    if settings.selection_id != EXPECTED_SELECTION_ID:
        raise ArtifactIntegrityError("Configured selection_id is not the pinned model selection")

    selection = verify_frozen_selection(
        settings.selection_root,
        settings.selection_id,
        artifact_root=settings.artifact_root,
    )
    selected = selection["selected"]
    if (
        selected.get("run_id") != EXPECTED_RUN_ID
        or selected.get("candidate_id") != EXPECTED_CANDIDATE_ID
        or selection.get("selection_id") != EXPECTED_SELECTION_ID
    ):
        raise ArtifactIntegrityError("Frozen selection points to an unexpected run")
    if selected.get("validation_threshold", {}).get("value") != EXPECTED_THRESHOLD:
        raise ArtifactIntegrityError("Frozen validation threshold differs from the pinned value")
    if selected.get("validation_threshold", {}).get("source") != "validation_only":
        raise ArtifactIntegrityError("Selected threshold was not fixed using validation")

    verified = verify_published_run(settings.artifact_root, EXPECTED_RUN_ID)
    report = verified["report"]
    run_manifest = verified["manifest"]
    if (
        report["selection"].get("mode") != "full_train"
        or report["selection"].get("official_comparison_eligible") is not True
        or report["training"].get("split") != "train"
        or report["selection"].get("feature_variant") != EXPECTED_FEATURE_VARIANT
    ):
        raise ArtifactIntegrityError("Selected run is not eligible for this serving contract")
    if report["metrics"].get("threshold") != EXPECTED_THRESHOLD:
        raise ArtifactIntegrityError("Run report threshold differs from frozen selection")
    if selected.get("experiment_id") != report.get("experiment_id"):
        raise ArtifactIntegrityError("Selected experiment_id differs from its run report")
    model_record = run_manifest["files"]["model.pkl"]
    if selected.get("model_sha256") != model_record["sha256"]:
        raise ArtifactIntegrityError("Selected model SHA-256 differs from its bundle")
    if selected.get("bundle_manifest_sha256") != file_sha256(
        Path(settings.artifact_root) / "runs" / EXPECTED_RUN_ID / "manifest.json"
    ):
        raise ArtifactIntegrityError("Selected bundle manifest hash differs")

    config = load_feature_config(variant=EXPECTED_FEATURE_VARIANT)
    if config.sha256 != report["configuration"].get(
        "feature_config_sha256"
    ) or config.sha256 != selection["protocol"].get("feature_config_sha256"):
        raise ArtifactIntegrityError("Current feature configuration differs from training")
    recorded_sources = verified["reproduction"]["fingerprint"].get("source_sha256", {})
    for relative_path in TRAINING_PIPELINE_SOURCES:
        current_path = PROJECT_ROOT / relative_path
        if recorded_sources.get(relative_path) != file_sha256(current_path):
            raise ArtifactIntegrityError("Training feature pipeline source has changed")

    _check_runtime_versions(selected.get("environment", {}))
    model_path = Path(settings.artifact_root) / "runs" / EXPECTED_RUN_ID / "model.pkl"
    payload = model_path.read_bytes()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != model_record["sha256"] or actual_sha256 != selected["model_sha256"]:
        raise ArtifactIntegrityError("Model artifact SHA-256 verification failed")
    try:
        serialized = pickle.loads(payload)
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError) as error:
        raise ArtifactIntegrityError("Verified model artifact could not be deserialized") from error

    if not isinstance(serialized, dict):
        raise ArtifactIntegrityError("Model artifact lacks inference metadata")
    if (
        serialized.get("candidate_id") != EXPECTED_CANDIDATE_ID
        or serialized.get("feature_variant") != EXPECTED_FEATURE_VARIANT
        or serialized.get("feature_version") != config.feature_version
        or serialized.get("feature_config_sha256") != config.sha256
        or serialized.get("feature_columns") != list(EXPECTED_FEATURE_COLUMNS)
        or serialized.get("snapshot_id") != selection["protocol"]["snapshot"]["snapshot_id"]
    ):
        raise ArtifactIntegrityError("Serialized model metadata does not match the selection")
    if not isinstance(serialized.get("estimator"), HistGradientBoostingClassifier):
        raise ArtifactIntegrityError("Selected artifact is not HistGradientBoostingClassifier")
    if not callable(getattr(serialized.get("scaler"), "transform", None)):
        raise ArtifactIntegrityError("Serialized scaler has no transform method")

    return FrozenModel(
        estimator=serialized["estimator"],
        scaler=serialized["scaler"],
        feature_config=config,
        threshold=EXPECTED_THRESHOLD,
        selection_id=EXPECTED_SELECTION_ID,
        run_id=EXPECTED_RUN_ID,
        experiment_id=report["experiment_id"],
        model_sha256=actual_sha256,
    )


def _inference_matrix(
    transaction_type: str,
    amount: float,
    model: FrozenModel,
) -> np.ndarray:
    return _inference_matrix_many([(transaction_type, amount)], model)


def _inference_matrix_many(
    transactions: Sequence[tuple[str, float]],
    model: FrozenModel,
) -> np.ndarray:
    if not transactions:
        return np.empty((0, len(EXPECTED_FEATURE_COLUMNS)), dtype=np.float32)
    source = pd.DataFrame(
        [
            {
                "step": 1,
                "type": validate_transaction_type(transaction_type),
                "amount": validate_transaction_amount(amount),
            }
            for transaction_type, amount in transactions
        ],
        columns=["step", "type", "amount"],
    )
    features = transform_features(source, model.feature_config)
    if tuple(features.columns) != EXPECTED_FEATURE_COLUMNS:
        raise ArtifactIntegrityError("Inference feature order differs from the frozen contract")
    matrix = features.loc[:, list(EXPECTED_FEATURE_COLUMNS)].to_numpy(
        dtype=np.float64,
        copy=True,
    )
    numeric = [name for name in ("step", "amount") if name in EXPECTED_FEATURE_COLUMNS]
    indices = [EXPECTED_FEATURE_COLUMNS.index(name) for name in numeric]
    if indices:
        matrix[:, indices] = model.scaler.transform(matrix[:, indices])
    return matrix.astype(np.float32, copy=False)


def score_transactions(
    transactions: Sequence[tuple[str, float]],
    model: FrozenModel,
) -> list[RiskScore]:
    """Score a bounded batch using the same frozen transform and estimator as HTTP."""
    matrix = _inference_matrix_many(transactions, model)
    if not len(transactions):
        return []
    probability_scores = np.asarray(model.estimator.predict_proba(matrix))
    classes = list(model.estimator.classes_)
    try:
        fraud_column = classes.index(1)
    except ValueError as error:
        raise FrozenModelLoadError("Selected estimator does not expose the fraud class") from error
    if probability_scores.shape != (len(transactions), len(classes)):
        raise FrozenModelLoadError("Selected estimator returned an invalid score matrix")

    results: list[RiskScore] = []
    for row in probability_scores[:, fraud_column]:
        score = float(row)
        if not math.isfinite(score):
            raise FrozenModelLoadError("Selected estimator returned a non-finite risk score")
        results.append(
            RiskScore(
                risk_score=score,
                threshold=model.threshold,
                is_flagged=score >= model.threshold,
                model_run_id=model.run_id,
                calibrated_probability=False,
            )
        )
    return results


def score_transaction(
    transaction_type: str,
    amount: float,
    model: FrozenModel,
) -> RiskScore:
    """Transform and score one validated transaction without fitting anything."""
    validate_transaction_type(transaction_type)
    validate_transaction_amount(amount)
    return score_transactions([(transaction_type, amount)], model)[0]
