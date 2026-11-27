"""Authorized, immutable evaluation of a frozen model on the test split."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import platform
import resource
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

from fraudstream_ml.experiment_metrics import CLASS_LABELS
from fraudstream_ml.experiment_store import (
    ArtifactIntegrityError,
    canonical_json,
    file_sha256,
    git_provenance,
    verify_published_run,
)
from fraudstream_ml.experiments import _scores_for, _to_matrix
from fraudstream_ml.features import FeatureConfig, iter_snapshot_batches, load_feature_config
from fraudstream_ml.model_selection import verify_frozen_selection
from fraudstream_ml.snapshots import verify_snapshot

EVALUATION_VERSION = "fraudstream_frozen_test_evaluation_v1"
EXPECTED_SELECTION_ID = "eb06b98a2b8faaff513a7b17e6f8c8432fdb4ee57e4036c1f73e2b1163dd58f9"
EXPECTED_RUN_ID = "56f895ec207e4e1fbea55695c43a18c0"
EXPECTED_CANDIDATE_ID = "hist_gradient_boosting"
EXPECTED_FEATURE_VARIANT = "without_step"
RECALL_AT_K = 1000
ESTIMATOR_WORKING_OVERHEAD_MIB = 512
DEFAULT_MAX_MEMORY_MIB = 1024


class FinalEvaluationError(RuntimeError):
    """Base class for invalid frozen test evaluation requests."""


class EvaluationAuthorizationError(FinalEvaluationError):
    """The caller has not provided the explicit bound authorization."""


class EvaluationConflict(FinalEvaluationError):
    """An evaluation or incomplete attempt already exists for this selection/test pair."""


def authorization_token_for(selection_id: str, test_snapshot_id: str) -> str:
    """Return the explicit confirmation phrase bound to this selection and snapshot."""
    return f"AUTHORIZE-FINAL-TEST-EVALUATION:{selection_id}:{test_snapshot_id}"


def _evaluation_id(selection_id: str, test_snapshot_id: str) -> str:
    payload = {
        "evaluation_version": EVALUATION_VERSION,
        "selection_id": selection_id,
        "test_snapshot_id": test_snapshot_id,
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _expected_memory_mib(row_count: int, model_bytes: int) -> int:
    # Labels and float64 scores are retained for exact global ranking metrics;
    # the factor of two covers list-to-array consolidation at the end of streaming.
    metric_buffers = row_count * (np.dtype(np.int8).itemsize + np.dtype(np.float64).itemsize) * 2
    total = ESTIMATOR_WORKING_OVERHEAD_MIB * 1024**2 + metric_buffers + model_bytes
    return math.ceil(total / 1024**2)


def _load_verified_model(
    selection_root: str | Path,
    artifact_root: str | Path,
    selection_id: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], FeatureConfig, dict[str, Any]]:
    if selection_id != EXPECTED_SELECTION_ID:
        raise ArtifactIntegrityError("This evaluator accepts only the designated frozen selection")
    selection_file = Path(selection_root) / selection_id / "selection.json"
    if selection_file.is_symlink() or not selection_file.is_file():
        raise ArtifactIntegrityError("Frozen selection file is missing or is a symlink")
    selection = verify_frozen_selection(
        selection_root,
        selection_id,
        artifact_root=artifact_root,
    )
    chosen = selection["selected"]
    if (
        chosen.get("run_id") != EXPECTED_RUN_ID
        or chosen.get("candidate_id") != EXPECTED_CANDIDATE_ID
    ):
        raise ArtifactIntegrityError("Frozen selection points to an unexpected model run")
    if chosen.get("validation_threshold", {}).get("source") != "validation_only":
        raise ArtifactIntegrityError("Frozen threshold was not obtained from validation")
    if chosen.get("validation_threshold", {}).get("scores_calibrated") is not False:
        raise ArtifactIntegrityError("Frozen selection must not claim calibrated scores")

    verified = verify_published_run(artifact_root, EXPECTED_RUN_ID)
    report = verified["report"]
    if (
        report["selection"].get("mode") != "full_train"
        or report["selection"].get("official_comparison_eligible") is not True
    ):
        raise ArtifactIntegrityError("Selected run is not eligible full_train")
    if report["training"].get("split") != "train":
        raise ArtifactIntegrityError("Selected model was not trained exclusively on train")
    if report["validation"].get("split") != "validation" or not report["validation"].get(
        "complete"
    ):
        raise ArtifactIntegrityError("Selected run does not contain complete validation metrics")
    if report["selection"].get("feature_variant") != EXPECTED_FEATURE_VARIANT:
        raise ArtifactIntegrityError("The frozen feature variant is not without_step")
    if chosen.get("model_sha256") != verified["manifest"]["files"]["model.pkl"]["sha256"]:
        raise ArtifactIntegrityError("Selection model SHA-256 differs from its verified bundle")
    if chosen.get("experiment_id") != report.get("experiment_id"):
        raise ArtifactIntegrityError("Selection experiment_id differs from the published run")
    if chosen.get("bundle_manifest_sha256") != file_sha256(
        Path(artifact_root) / "runs" / EXPECTED_RUN_ID / "manifest.json"
    ):
        raise ArtifactIntegrityError("Selection manifest reference differs from the model bundle")

    threshold = chosen["validation_threshold"].get("value")
    report_threshold = report["metrics"].get("threshold")
    if not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ArtifactIntegrityError("Frozen validation threshold is invalid")
    if float(threshold) != float(report_threshold):
        raise ArtifactIntegrityError("Selection threshold differs from the verified run report")
    if report["selection"].get("threshold_source") != "validation_only":
        raise ArtifactIntegrityError("Run threshold source is not validation_only")

    config = load_feature_config(variant=EXPECTED_FEATURE_VARIANT)
    bundle_path = Path(artifact_root) / "runs" / EXPECTED_RUN_ID / "model.pkl"
    payload = bundle_path.read_bytes()
    try:
        model = pickle.loads(payload)
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError) as error:
        raise ArtifactIntegrityError("Verified model artifact cannot be deserialized") from error
    if not isinstance(model, dict):
        raise ArtifactIntegrityError("Model payload must contain inference metadata")
    required = {
        "estimator",
        "scaler",
        "feature_variant",
        "feature_version",
        "feature_config_sha256",
        "feature_columns",
        "snapshot_id",
        "candidate_id",
    }
    if not required.issubset(model):
        raise ArtifactIntegrityError("Model payload lacks required inference metadata")
    expected_snapshot = selection["protocol"]["snapshot"]
    if (
        model["candidate_id"] != EXPECTED_CANDIDATE_ID
        or model["feature_variant"] != EXPECTED_FEATURE_VARIANT
        or model["feature_version"] != config.feature_version
        or model["feature_config_sha256"] != config.sha256
        or model["feature_columns"] != list(config.output_columns)
        or model["snapshot_id"] != expected_snapshot["snapshot_id"]
        or report["configuration"]["feature_config_sha256"] != config.sha256
    ):
        raise ArtifactIntegrityError("Model metadata is incompatible with frozen features")
    if not callable(getattr(model["scaler"], "transform", None)):
        raise ArtifactIntegrityError("Frozen scaler has no transform method")
    if not (
        callable(getattr(model["estimator"], "predict_proba", None))
        or callable(getattr(model["estimator"], "decision_function", None))
    ):
        raise ArtifactIntegrityError("Frozen estimator has no inference scoring method")
    return selection, verified, model, config, report


def verify_evaluation_preparation(
    *,
    selection_root: str | Path,
    artifact_root: str | Path,
    selection_id: str,
    snapshot_path: str | Path,
    max_memory_mib: int = DEFAULT_MAX_MEMORY_MIB,
) -> dict[str, Any]:
    """Verify selection/model/features and snapshot path identity without opening the snapshot."""
    selection, verified, model, config, report = _load_verified_model(
        selection_root,
        artifact_root,
        selection_id,
    )
    expected_snapshot = selection["protocol"]["snapshot"]
    snapshot_directory = Path(snapshot_path)
    if (
        snapshot_directory.is_symlink()
        or not snapshot_directory.is_dir()
        or snapshot_directory.name != expected_snapshot["snapshot_id"]
    ):
        raise ArtifactIntegrityError("Snapshot directory name differs from frozen snapshot_id")
    if max_memory_mib < 1:
        raise ValueError("max_memory_mib must be positive")
    estimated_mib = _expected_memory_mib(
        int(expected_snapshot["row_count"]),
        int(verified["manifest"]["files"]["model.pkl"]["size_bytes"]),
    )
    if estimated_mib > max_memory_mib:
        raise FinalEvaluationError(
            f"Estimated evaluation memory {estimated_mib} MiB exceeds budget {max_memory_mib} MiB"
        )
    return {
        "prepared": True,
        "test_snapshot_opened": False,
        "selection_id": selection["selection_id"],
        "run_id": selection["selected"]["run_id"],
        "model_sha256": selection["selected"]["model_sha256"],
        "feature_variant": model["feature_variant"],
        "feature_columns": list(config.output_columns),
        "threshold": selection["selected"]["validation_threshold"]["value"],
        "test_snapshot_id": expected_snapshot["snapshot_id"],
        "snapshot_row_count_upper_bound": expected_snapshot["row_count"],
        "estimated_working_set_mib": estimated_mib,
        "memory_budget_mib": max_memory_mib,
        "candidate_id": report["candidate"]["id"],
    }


def evaluate_frozen_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    frozen_threshold: float,
    recall_at_k: int = RECALL_AT_K,
) -> dict[str, Any]:
    """Evaluate continuous risk scores without fitting or selecting a test threshold."""
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.size != values.size:
        raise ValueError("labels and scores must be non-empty arrays of equal length")
    if not np.isin(y, CLASS_LABELS).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(values).all() or not math.isfinite(float(frozen_threshold)):
        raise ValueError("scores and frozen threshold must be finite")
    if recall_at_k < 1:
        raise ValueError("recall_at_k must be positive")

    positives = int(y.sum())
    prevalence = positives / int(y.size)
    predictions = (values >= frozen_threshold).astype(np.int8)
    matrix = confusion_matrix(y, predictions, labels=CLASS_LABELS)
    precision = float(precision_score(y, predictions, zero_division=0))
    recall = float(recall_score(y, predictions, zero_division=0))
    k = min(recall_at_k, int(y.size))
    # Batches are appended in source order; stable sorting makes score ties reproducible.
    top_indices = np.argsort(-values, kind="stable")[:k]
    top_positives = int(y[top_indices].sum())
    return {
        "rows": int(y.size),
        "fraud_rows": positives,
        "fraud_prevalence": prevalence,
        "average_precision": float(average_precision_score(y, values)),
        "threshold": float(frozen_threshold),
        "threshold_source": "validation_only",
        "threshold_recalculated_on_test": False,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(precision + recall, 1e-15),
        "confusion_matrix": {
            "labels": [0, 1],
            "rows_actual_columns_predicted": matrix.tolist(),
        },
        "precision_at_k": {
            "requested_k": recall_at_k,
            "k_used": k,
            "value": top_positives / k,
            "positive_rows_in_top_k": top_positives,
            "tie_order": "stable_source_order",
        },
        "recall_at_k": {
            "requested_k": recall_at_k,
            "k_used": k,
            "value": top_positives / positives if positives else 0.0,
            "positive_rows_in_top_k": top_positives,
            "tie_order": "stable_source_order",
        },
        "risk_score_semantics": (
            "continuous model scores; not asserted to be calibrated probabilities"
        ),
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with path.open("xb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rewrite_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with temporary.open("xb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def _mark_failed(stage: Path, error: BaseException) -> None:
    try:
        attempt_path = stage / "attempt.json"
        attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
        attempt.update(
            {
                "status": "failed",
                "failure_type": type(error).__name__,
                "finished_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        _rewrite_json(attempt_path, attempt)
    except (OSError, ValueError, TypeError):
        return


def _assert_no_existing_evaluation(
    evaluation_root: Path,
    evaluation_id: str,
) -> None:
    destination = evaluation_root / evaluation_id
    if destination.is_symlink() or destination.exists():
        raise EvaluationConflict("An evaluation already exists for this selection/test snapshot")
    staging_root = evaluation_root / ".staging"
    if staging_root.is_dir() and any(staging_root.glob(f"{evaluation_id}-*")):
        raise EvaluationConflict(
            "An incomplete evaluation attempt exists for this selection/test snapshot"
        )


def _read_model_scores(estimator: Any, matrix: np.ndarray) -> np.ndarray:
    return _scores_for(estimator, matrix)


def _process_rss_mib() -> float | None:
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    bytes_used = value if platform.system() == "Darwin" else value * 1024
    return round(bytes_used / 1024**2, 2)


def verify_published_evaluation(
    evaluation_root: str | Path,
    evaluation_id: str,
    *,
    selection_root: str | Path = "artifacts/selections",
    artifact_root: str | Path = "artifacts/experiments",
) -> dict[str, Any]:
    if len(evaluation_id) != 64 or any(char not in "0123456789abcdef" for char in evaluation_id):
        raise ValueError("evaluation_id must be a 64-character lowercase SHA-256")
    root = Path(evaluation_root)
    bundle = root / evaluation_id
    if bundle.is_symlink() or not bundle.is_dir():
        raise ArtifactIntegrityError(f"Published evaluation is missing: {evaluation_id}")
    try:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        report = json.loads((bundle / "evaluation.json").read_text(encoding="utf-8"))
        authorization = json.loads((bundle / "authorization.json").read_text(encoding="utf-8"))
        attempt = json.loads((bundle / "attempt.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactIntegrityError("Evaluation bundle metadata is missing or invalid") from error
    expected_files = {"evaluation.json", "authorization.json", "attempt.json"}
    if manifest.get("evaluation_version") != EVALUATION_VERSION:
        raise ArtifactIntegrityError("Unsupported evaluation manifest version")
    if set(manifest.get("files", {})) != expected_files:
        raise ArtifactIntegrityError("Evaluation manifest file list is incomplete")
    if {path.name for path in bundle.iterdir()} != expected_files | {"manifest.json"}:
        raise ArtifactIntegrityError("Evaluation bundle contains unexpected files")
    for name, record in manifest["files"].items():
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ArtifactIntegrityError(f"Evaluation file is missing: {name}")
        if path.stat().st_size != record["size_bytes"] or file_sha256(path) != record["sha256"]:
            raise ArtifactIntegrityError(f"Evaluation file hash mismatch: {name}")
    if (
        manifest.get("evaluation_id") != evaluation_id
        or report.get("evaluation_id") != evaluation_id
    ):
        raise ArtifactIntegrityError("Evaluation ID mismatch")
    if attempt.get("status") != "completed":
        raise ArtifactIntegrityError("Evaluation attempt is not complete")
    if (
        report.get("selection_id") != manifest.get("selection_id")
        or report.get("test_snapshot", {}).get("snapshot_id") != manifest.get("test_snapshot_id")
        or authorization.get("selection_id") != manifest.get("selection_id")
        or authorization.get("test_snapshot_id") != manifest.get("test_snapshot_id")
        or authorization.get("authorization_token_sha256")
        != report.get("authorization", {}).get("token_sha256")
    ):
        raise ArtifactIntegrityError("Evaluation provenance differs between bundle files")
    if (
        manifest.get("run_id") != EXPECTED_RUN_ID
        or report.get("selected_run_id") != EXPECTED_RUN_ID
    ):
        raise ArtifactIntegrityError("Evaluation does not reference the designated model run")
    if evaluation_id != _evaluation_id(manifest["selection_id"], manifest["test_snapshot_id"]):
        raise ArtifactIntegrityError("Evaluation ID does not match its selection/test pair")
    if (
        report.get("decision_threshold", {}).get("recalculated_on_test") is not False
        or report.get("metrics", {}).get("threshold_recalculated_on_test") is not False
        or report.get("decision_threshold", {}).get("value")
        != report.get("metrics", {}).get("threshold")
    ):
        raise ArtifactIntegrityError("Evaluation report changed the frozen threshold")
    selection = verify_frozen_selection(
        selection_root,
        manifest["selection_id"],
        artifact_root=artifact_root,
    )
    verified_run = verify_published_run(artifact_root, EXPECTED_RUN_ID)
    if (
        selection["selected"]["model_sha256"] != report.get("model_sha256")
        or verified_run["manifest"]["files"]["model.pkl"]["sha256"] != report.get("model_sha256")
        or report.get("bundle_manifest_sha256")
        != file_sha256(Path(artifact_root) / "runs" / EXPECTED_RUN_ID / "manifest.json")
        or report.get("selection_file_sha256")
        != file_sha256(Path(selection_root) / manifest["selection_id"] / "selection.json")
        or selection["protocol"]["snapshot"]["snapshot_id"] != manifest.get("test_snapshot_id")
    ):
        raise ArtifactIntegrityError("Evaluation model reference differs from frozen selection")
    expected_token = authorization_token_for(manifest["selection_id"], manifest["test_snapshot_id"])
    if (
        authorization.get("authorization_token_sha256")
        != hashlib.sha256(expected_token.encode("utf-8")).hexdigest()
    ):
        raise ArtifactIntegrityError("Evaluation authorization receipt is invalid")
    return {"manifest": manifest, "report": report, "authorization": authorization}


def evaluate_frozen_test(
    *,
    selection_root: str | Path,
    artifact_root: str | Path,
    selection_id: str,
    snapshot_path: str | Path,
    authorization_token: str,
    confirm_final_test_evaluation: bool,
    evaluation_root: str | Path = "artifacts/test_evaluations",
    chunksize: int = 50000,
    max_memory_mib: int = DEFAULT_MAX_MEMORY_MIB,
) -> dict[str, Any]:
    """Evaluate one frozen model on test after a bound, explicit authorization."""
    if not confirm_final_test_evaluation:
        raise EvaluationAuthorizationError("Explicit final-test authorization flag is required")
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    selection, verified, model, config, train_report = _load_verified_model(
        selection_root,
        artifact_root,
        selection_id,
    )
    expected_snapshot_id = selection["protocol"]["snapshot"]["snapshot_id"]
    if authorization_token != authorization_token_for(selection_id, expected_snapshot_id):
        raise EvaluationAuthorizationError("Authorization token does not match selection/snapshot")
    if Path(snapshot_path).name != expected_snapshot_id:
        raise ArtifactIntegrityError("Test snapshot directory differs from frozen selection")
    preparation = verify_evaluation_preparation(
        selection_root=selection_root,
        artifact_root=artifact_root,
        selection_id=selection_id,
        snapshot_path=snapshot_path,
        max_memory_mib=max_memory_mib,
    )

    evaluation_id = _evaluation_id(selection_id, expected_snapshot_id)
    root = Path(evaluation_root)
    if root.is_symlink():
        raise ArtifactIntegrityError("Evaluation root must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    _assert_no_existing_evaluation(root, evaluation_id)
    staging_root = root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    if staging_root.is_symlink():
        raise ArtifactIntegrityError("Evaluation staging root must not be a symlink")
    stage = Path(tempfile.mkdtemp(prefix=f"{evaluation_id}-", dir=staging_root))
    now = datetime.now(UTC).isoformat()
    authorization = {
        "authorization_version": 1,
        "scheme": "explicit_selection_and_snapshot_bound_confirmation_v1",
        "confirmation_flag_required": True,
        "selection_id": selection_id,
        "test_snapshot_id": expected_snapshot_id,
        "authorization_token_sha256": hashlib.sha256(
            authorization_token.encode("utf-8")
        ).hexdigest(),
        "authorized_at_utc": now,
    }
    attempt = {
        "attempt_version": 1,
        "evaluation_id": evaluation_id,
        "selection_id": selection_id,
        "run_id": EXPECTED_RUN_ID,
        "test_snapshot_id": expected_snapshot_id,
        "authorization_token_sha256": authorization["authorization_token_sha256"],
        "status": "running",
        "started_at_utc": now,
    }
    _write_json(stage / "attempt.json", attempt)
    _write_json(stage / "authorization.json", authorization)

    try:
        time_started = time.perf_counter()
        snapshot_manifest = verify_snapshot(snapshot_path)
        frozen_snapshot = selection["protocol"]["snapshot"]
        snapshot_matches = (
            snapshot_manifest["snapshot_id"] == frozen_snapshot["snapshot_id"]
            and snapshot_manifest["source"]["sha256"] == frozen_snapshot["source_sha256"]
            and snapshot_manifest["artifact"]["sha256"] == frozen_snapshot["artifact_sha256"]
            and snapshot_manifest["dataset"]["row_count"] == frozen_snapshot["row_count"]
        )
        if not snapshot_matches:
            raise ArtifactIntegrityError("Test snapshot manifest differs from frozen snapshot")

        label_chunks: list[np.ndarray] = []
        score_chunks: list[np.ndarray] = []
        rows = 0
        score_method = (
            "predict_proba_class_1"
            if callable(getattr(model["estimator"], "predict_proba", None))
            else "decision_function"
        )
        for batch in iter_snapshot_batches(
            snapshot_path,
            config,
            chunksize=chunksize,
            split="test",
        ):
            if (
                batch.split != "test"
                or batch.variant != EXPECTED_FEATURE_VARIANT
                or batch.feature_config_sha256 != config.sha256
                or batch.snapshot_id != expected_snapshot_id
            ):
                raise ArtifactIntegrityError("Feature batch provenance differs from frozen test")
            matrix = _to_matrix(batch, config, model["scaler"])
            scores = _read_model_scores(model["estimator"], matrix)
            labels = batch.y.to_numpy(dtype=np.int8, copy=True)
            if scores.ndim != 1 or scores.size != labels.size:
                raise FinalEvaluationError("Estimator returned scores with an invalid shape")
            label_chunks.append(labels)
            score_chunks.append(np.asarray(scores, dtype=np.float64))
            rows += int(labels.size)
        if rows == 0:
            raise FinalEvaluationError("Frozen test partition is empty")
        labels = np.concatenate(label_chunks)
        scores = np.concatenate(score_chunks)
        threshold = float(selection["selected"]["validation_threshold"]["value"])
        metrics = evaluate_frozen_scores(
            labels,
            scores,
            frozen_threshold=threshold,
            recall_at_k=RECALL_AT_K,
        )
        repo_root = Path(__file__).resolve().parents[2]
        report = {
            "evaluation_version": EVALUATION_VERSION,
            "evaluation_id": evaluation_id,
            "selection_id": selection_id,
            "selection_file_sha256": file_sha256(
                Path(selection_root) / selection_id / "selection.json"
            ),
            "selected_run_id": EXPECTED_RUN_ID,
            "experiment_id": train_report["experiment_id"],
            "model_sha256": verified["manifest"]["files"]["model.pkl"]["sha256"],
            "bundle_manifest_sha256": file_sha256(
                Path(artifact_root) / "runs" / EXPECTED_RUN_ID / "manifest.json"
            ),
            "test_snapshot": {
                "snapshot_id": snapshot_manifest["snapshot_id"],
                "source_sha256": snapshot_manifest["source"]["sha256"],
                "artifact_sha256": snapshot_manifest["artifact"]["sha256"],
                "row_count": snapshot_manifest["dataset"]["row_count"],
                "evaluated_rows": rows,
                "split": "test",
            },
            "features": {
                "variant": EXPECTED_FEATURE_VARIANT,
                "feature_version": config.feature_version,
                "feature_config_sha256": config.sha256,
                "ordered_columns": list(config.output_columns),
                "scaler_fitted_on": "train_only_at_model_training_time",
            },
            "decision_threshold": {
                "value": threshold,
                "source": "validation_only",
                "objective": selection["selected"]["validation_threshold"]["objective"],
                "recalculated_on_test": False,
            },
            "score_output": {
                "method": score_method,
                "semantics": "risk_score",
                "calibrated_probability": False,
            },
            "metrics": metrics,
            "protocol": {
                "evaluation_version": EVALUATION_VERSION,
                "test_used_for_training": False,
                "test_used_for_selection_or_calibration": False,
                "test_results_added_to_leaderboard": False,
                "threshold_source": "validation_only",
                "tie_order": "stable_source_order",
                "chunksize": chunksize,
                "max_memory_mib": max_memory_mib,
                "estimated_working_set_mib": preparation["estimated_working_set_mib"],
            },
            "authorization": {
                "confirmation_flag": True,
                "token_sha256": authorization["authorization_token_sha256"],
                "scope": "this_selection_and_test_snapshot_pair",
            },
            "provenance": {
                "selection_git": selection["selection_provenance"]["git"],
                "selection_source_sha256": selection["selection_provenance"]["source_sha256"],
                "evaluation_git": git_provenance(repo_root),
                "evaluation_code_sha256": file_sha256(__file__),
                "python_version": platform.python_version(),
                "system": platform.system(),
                "machine": platform.machine(),
                "numpy_version": np.__version__,
                "scikit_learn_version": sklearn.__version__,
                "training_environment": selection["selected"]["environment"],
            },
            "resources": {
                "duration_seconds": round(time.perf_counter() - time_started, 6),
                "peak_rss_mib": _process_rss_mib(),
                "estimated_working_set_mib": preparation["estimated_working_set_mib"],
            },
        }
        _write_json(stage / "evaluation.json", report)
        attempt.update({"status": "completed", "finished_at_utc": datetime.now(UTC).isoformat()})
        _rewrite_json(stage / "attempt.json", attempt)
        manifest = {
            "evaluation_version": EVALUATION_VERSION,
            "evaluation_id": evaluation_id,
            "selection_id": selection_id,
            "run_id": EXPECTED_RUN_ID,
            "test_snapshot_id": expected_snapshot_id,
            "files": {
                name: {
                    "sha256": file_sha256(stage / name),
                    "size_bytes": (stage / name).stat().st_size,
                }
                for name in ("evaluation.json", "authorization.json", "attempt.json")
            },
        }
        _write_json(stage / "manifest.json", manifest)
        destination = root / evaluation_id
        try:
            os.rename(stage, destination)
        except FileExistsError as error:
            raise EvaluationConflict("Evaluation destination already exists") from error
        descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException as error:
        if stage.exists():
            _mark_failed(stage, error)
        raise
    return verify_published_evaluation(
        root,
        evaluation_id,
        selection_root=selection_root,
        artifact_root=artifact_root,
    )
