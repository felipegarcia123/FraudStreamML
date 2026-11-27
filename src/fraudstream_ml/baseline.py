"""Train and evaluate a reproducible, streaming logistic SGD baseline."""

from __future__ import annotations

import hashlib
import json
import platform
import tomllib
from collections.abc import Iterator
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from fraudstream_ml.experiment_metrics import evaluate_scores
from fraudstream_ml.features import (
    FeatureBatch,
    FeatureConfig,
    iter_snapshot_batches,
    load_feature_config,
)
from fraudstream_ml.snapshots import verify_snapshot

BASELINE_CONFIG_RESOURCE = files("fraudstream_ml").joinpath("configs", "baseline_v1.toml")
CLASS_LABELS = np.asarray([0, 1], dtype=np.int8)
VARIANTS = ("with_step", "without_step")


def load_baseline_config(config_path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Load the fixed baseline settings and return them with their SHA-256."""
    raw = (
        BASELINE_CONFIG_RESOURCE.read_bytes()
        if config_path is None
        else Path(config_path).read_bytes()
    )
    config = tomllib.loads(raw.decode("utf-8"))
    expected = {
        "loss": "log_loss",
        "penalty": "l2",
        "class_balance": "inverse_frequency",
        "selection_metric": "average_precision",
        "threshold_objective": "max_f1",
        "threshold_tie_break": "higher_recall_then_higher_threshold",
        "selection_tie_break": "without_step",
    }
    invalid = {key: config.get(key) for key, value in expected.items() if config.get(key) != value}
    if invalid:
        raise ValueError(f"Unsupported baseline configuration values: {invalid}")
    if not isinstance(config.get("random_seed"), int) or config["random_seed"] < 0:
        raise ValueError("random_seed must be a non-negative integer")
    if not isinstance(config.get("chunksize"), int) or config["chunksize"] < 1:
        raise ValueError("chunksize must be a positive integer")
    if not isinstance(config.get("max_epochs"), int) or config["max_epochs"] != 1:
        raise ValueError("baseline v1 supports exactly one incremental pass over train")
    if not isinstance(config.get("recall_at_k"), int) or config["recall_at_k"] < 1:
        raise ValueError("recall_at_k must be a positive integer")
    if not isinstance(config.get("alpha"), (float, int)) or config["alpha"] <= 0:
        raise ValueError("alpha must be positive")
    return config, hashlib.sha256(raw).hexdigest()


def balanced_sample_weights(
    labels: np.ndarray | pd.Series,
) -> tuple[np.ndarray, dict[int, float], dict[int, int]]:
    """Compute inverse-frequency sample weights from the training labels."""
    y = np.asarray(labels, dtype=np.int8)
    counts = {label: int(np.count_nonzero(y == label)) for label in (0, 1)}
    weights = inverse_frequency_weights(counts)
    return np.asarray([weights[int(label)] for label in y], dtype=np.float64), weights, counts


def inverse_frequency_weights(class_counts: dict[int, int]) -> dict[int, float]:
    """Give each class equal total weight based on full training counts."""
    counts = {label: int(class_counts.get(label, 0)) for label in (0, 1)}
    if not counts[0] or not counts[1]:
        raise ValueError("Training data must contain both fraud and non-fraud rows")
    total = sum(counts.values())
    return {label: total / (2.0 * count) for label, count in counts.items()}


def _feature_matrix(
    batch: FeatureBatch,
    config: FeatureConfig,
    scaler: StandardScaler,
) -> np.ndarray:
    """Scale only continuous columns using train-fitted statistics."""
    matrix = batch.X.loc[:, list(config.output_columns)].to_numpy(dtype=np.float64, copy=True)
    if config.include_step:
        matrix[:, :2] = scaler.transform(matrix[:, :2])
    else:
        amount_mean = float(scaler.mean_[1])
        amount_scale = float(scaler.scale_[1])
        matrix[:, 0] = (matrix[:, 0] - amount_mean) / amount_scale
    return matrix


def _iter_split(
    snapshot_path: Path,
    config: FeatureConfig,
    split: str,
    chunksize: int,
) -> Iterator[FeatureBatch]:
    """Single explicit split gateway; keeping test absent here is deliberate."""
    yield from iter_snapshot_batches(snapshot_path, config, split=split, chunksize=chunksize)


def _collect_training_statistics(
    snapshot_path: Path,
    config: FeatureConfig,
    chunksize: int,
) -> tuple[StandardScaler, dict[int, int], int]:
    scaler = StandardScaler()
    class_counts = {0: 0, 1: 0}
    row_count = 0
    numeric_columns = ("step", "amount")
    for batch in _iter_split(snapshot_path, config, "train", chunksize):
        scaler.partial_fit(batch.X.loc[:, numeric_columns].to_numpy(dtype=np.float64))
        labels = batch.y.to_numpy(dtype=np.int8)
        row_count += int(labels.size)
        class_counts[0] += int(np.count_nonzero(labels == 0))
        class_counts[1] += int(np.count_nonzero(labels == 1))
    if row_count == 0 or not class_counts[0] or not class_counts[1]:
        raise ValueError("Training split must contain both classes")
    return scaler, class_counts, row_count


def _train_candidates(
    snapshot_path: Path,
    configs: dict[str, FeatureConfig],
    scaler: StandardScaler,
    class_weights: dict[int, float],
    *,
    chunksize: int,
    seed: int,
    alpha: float,
) -> tuple[dict[str, SGDClassifier], int]:
    estimators = {
        variant: SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha,
            random_state=seed,
            shuffle=True,
            class_weight=None,
        )
        for variant in VARIANTS
    }
    first_batch = {variant: True for variant in VARIANTS}
    rows_trained = 0
    for batch in _iter_split(snapshot_path, configs["with_step"], "train", chunksize):
        labels = batch.y.to_numpy(dtype=np.int8)
        sample_weights = np.asarray(
            [class_weights[int(label)] for label in labels], dtype=np.float64
        )
        for variant in VARIANTS:
            matrix = _feature_matrix(batch, configs[variant], scaler)
            kwargs: dict[str, Any] = {"sample_weight": sample_weights}
            if first_batch[variant]:
                kwargs["classes"] = CLASS_LABELS
            estimators[variant].partial_fit(matrix, labels, **kwargs)
            first_batch[variant] = False
        rows_trained += int(labels.size)
    return estimators, rows_trained


def _evaluate_candidates(
    snapshot_path: Path,
    configs: dict[str, FeatureConfig],
    scaler: StandardScaler,
    estimators: dict[str, SGDClassifier],
    *,
    chunksize: int,
    recall_at_k: int,
) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    labels_seen: list[np.ndarray] = []
    score_chunks: dict[str, list[np.ndarray]] = {variant: [] for variant in VARIANTS}
    validation_rows = 0
    validation_positives = 0
    for batch in _iter_split(snapshot_path, configs["with_step"], "validation", chunksize):
        labels = batch.y.to_numpy(dtype=np.int8)
        labels_seen.append(labels)
        validation_rows += int(labels.size)
        validation_positives += int(labels.sum())
        for variant in VARIANTS:
            matrix = _feature_matrix(batch, configs[variant], scaler)
            score_chunks[variant].append(estimators[variant].predict_proba(matrix)[:, 1])
    if not validation_rows or not validation_positives or validation_positives == validation_rows:
        raise ValueError("Validation split must contain both classes")
    labels = np.concatenate(labels_seen)
    scores = {variant: np.concatenate(score_chunks[variant]) for variant in VARIANTS}
    metrics = {
        variant: evaluate_scores(labels, scores[variant], recall_at_k=recall_at_k)
        for variant in VARIANTS
    }
    return metrics, labels


def _json_safe_model(
    variant: str,
    config: FeatureConfig,
    scaler: StandardScaler,
    estimator: SGDClassifier,
    threshold: float,
) -> dict[str, Any]:
    numeric_names = ["step", "amount"] if config.include_step else ["amount"]
    stats = {
        "source_split": "train",
        "numeric_columns": numeric_names,
        "mean": [float(value) for value in scaler.mean_],
        "scale": [float(value) for value in scaler.scale_],
    }
    if not config.include_step:
        stats = {
            "source_split": "train",
            "numeric_columns": ["amount"],
            "mean": [float(scaler.mean_[1])],
            "scale": [float(scaler.scale_[1])],
        }
    return {
        "variant": variant,
        "feature_version": config.feature_version,
        "feature_config_sha256": config.sha256,
        "feature_columns": list(config.output_columns),
        "scaler": stats,
        "estimator": "sklearn.linear_model.SGDClassifier",
        "classes": [int(value) for value in estimator.classes_],
        "coefficients": [float(value) for value in estimator.coef_[0]],
        "intercept": float(estimator.intercept_[0]),
        "decision_threshold": float(threshold),
    }


def train_baseline(
    snapshot_path: str | Path,
    output_path: str | Path,
    *,
    chunksize: int | None = None,
    seed: int | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train both linear baselines on train and select using validation only."""
    snapshot = Path(snapshot_path)
    manifest = verify_snapshot(snapshot)
    baseline_config, baseline_config_sha256 = load_baseline_config(config_path)
    actual_chunksize = chunksize if chunksize is not None else baseline_config["chunksize"]
    actual_seed = seed if seed is not None else baseline_config["random_seed"]
    if actual_chunksize < 1 or actual_seed < 0:
        raise ValueError("chunksize must be positive and seed must be non-negative")
    if manifest["dataset"]["schema_version"] != "paysim_source_v1":
        raise ValueError("Baseline requires a paysim_source_v1 snapshot")

    configs = {variant: load_feature_config(variant=variant) for variant in VARIANTS}
    lockfile_path = Path(__file__).resolve().parents[2] / "uv.lock"
    lockfile_sha256 = hashlib.sha256(lockfile_path.read_bytes()).hexdigest()
    scaler, train_counts, rows_seen_for_statistics = _collect_training_statistics(
        snapshot, configs["with_step"], actual_chunksize
    )
    total_train = sum(train_counts.values())
    class_weights = inverse_frequency_weights(train_counts)
    estimators, rows_trained = _train_candidates(
        snapshot,
        configs,
        scaler,
        class_weights,
        chunksize=actual_chunksize,
        seed=actual_seed,
        alpha=float(baseline_config["alpha"]),
    )
    candidate_metrics, validation_labels = _evaluate_candidates(
        snapshot,
        configs,
        scaler,
        estimators,
        chunksize=actual_chunksize,
        recall_at_k=int(baseline_config["recall_at_k"]),
    )
    validation_prevalence = float(validation_labels.mean())
    constant_scores = np.full(
        candidate_metrics["with_step"]["rows"], train_counts[1] / total_train, dtype=np.float64
    )
    constant_ap = float(average_precision_score(validation_labels, constant_scores))
    selected_variant = max(
        VARIANTS,
        key=lambda variant: (
            candidate_metrics[variant]["average_precision"],
            variant == baseline_config["selection_tie_break"],
        ),
    )
    selected = candidate_metrics[selected_variant]
    artifact = {
        "artifact_format": "fraudstream_linear_baseline_v1",
        "reproducibility": {
            "snapshot_id": manifest["snapshot_id"],
            "snapshot_sha256": manifest["source"]["sha256"],
            "snapshot_artifact_sha256": manifest["artifact"]["sha256"],
            "source_schema_version": manifest["dataset"]["schema_version"],
            "feature_version": configs["with_step"].feature_version,
            "feature_config_sha256": configs["with_step"].sha256,
            "baseline_config_version": baseline_config["baseline_version"],
            "baseline_config_sha256": baseline_config_sha256,
            "uv_lock_sha256": lockfile_sha256,
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "random_seed": actual_seed,
            "chunksize": actual_chunksize,
            "train_split_only_for_scaler_and_fit": True,
            "selection_split": "validation",
            "test_split_requested": False,
        },
        "hyperparameters": {
            "estimator": "SGDClassifier",
            "loss": baseline_config["loss"],
            "penalty": baseline_config["penalty"],
            "alpha": float(baseline_config["alpha"]),
            "epochs": int(baseline_config["max_epochs"]),
            "shuffle": True,
            "class_balance": baseline_config["class_balance"],
            "class_weights_from_train": {
                str(label): value for label, value in class_weights.items()
            },
        },
        "training": {
            "split": "train",
            "rows_for_scaler_statistics": rows_seen_for_statistics,
            "rows_trained": rows_trained,
            "class_counts": {str(label): count for label, count in train_counts.items()},
            "scaler_statistics_source_split": "train",
        },
        "baseline": {
            "predictor": "constant_train_prevalence",
            "constant_score": train_counts[1] / total_train,
            "validation_prevalence": validation_prevalence,
            "validation_average_precision": constant_ap,
            "expected_constant_score_average_precision": validation_prevalence,
        },
        "validation": candidate_metrics,
        "selection": {
            "metric": baseline_config["selection_metric"],
            "criterion": "highest_validation_average_precision",
            "tie_break": baseline_config["selection_tie_break"],
            "selected_variant": selected_variant,
            "threshold_objective": baseline_config["threshold_objective"],
            "threshold_tie_break": baseline_config["threshold_tie_break"],
            "recall_at_k": int(baseline_config["recall_at_k"]),
        },
        "model": _json_safe_model(
            selected_variant,
            configs[selected_variant],
            scaler,
            estimators[selected_variant],
            selected["threshold"],
        ),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(destination)
    return artifact
