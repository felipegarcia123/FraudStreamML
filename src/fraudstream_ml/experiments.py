"""Resource-aware experiment registry and runner for PaySim classifiers."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import pickle
import platform
import resource
import time
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from fraudstream_ml.experiment_metrics import CLASS_LABELS, evaluate_scores
from fraudstream_ml.experiment_store import (
    REPRODUCIBILITY_FILES,
    begin_staging,
    build_experiment_identity,
    mark_staging_failed,
    new_run_id,
    publish_bundle,
    rebuild_leaderboard,
)
from fraudstream_ml.features import (
    FeatureBatch,
    FeatureConfig,
    iter_snapshot_batches,
    load_feature_config,
)
from fraudstream_ml.snapshots import verify_snapshot

CATALOG_RESOURCE = files("fraudstream_ml").joinpath("configs", "experiments_v1.toml")
SKLEARN_ESTIMATORS = {
    cls.__name__: cls
    for cls in (
        SGDClassifier,
        DecisionTreeClassifier,
        RandomForestClassifier,
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
    )
}


class ExperimentError(RuntimeError):
    """Base error for invalid or unsafe experiment requests."""


class MemoryBudgetRequired(ExperimentError):
    """Raised when full train materialization has no explicit memory budget."""


class MemoryBudgetExceeded(ExperimentError):
    """Raised before materialization when its conservative estimate exceeds budget."""


class CandidateUnavailable(ExperimentError):
    """Raised when an optional candidate is disabled or its package is missing."""


@dataclass(frozen=True)
class CandidateSpec:
    candidate_id: str
    version: str
    library: str
    package: str
    estimator: str
    strategy: str
    seed_parameter: str
    memory_multiplier: int
    enabled: bool
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ExperimentCatalog:
    version: str
    sha256: str
    default_seed: int
    chunksize: int
    pilot_train_rows: int
    recall_at_k: int
    max_model_artifact_mib: int
    materialized_fixed_overhead_mib: int
    candidates: dict[str, CandidateSpec]


def load_experiment_catalog(path: str | Path | None = None) -> ExperimentCatalog:
    """Load the versioned candidate registry and validate each execution strategy."""
    raw = CATALOG_RESOURCE.read_bytes() if path is None else Path(path).read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    candidate_specs: dict[str, CandidateSpec] = {}
    for candidate_id, item in data.get("candidates", {}).items():
        if item.get("strategy") not in {"incremental", "materialized", "plugin_materialized"}:
            raise ValueError(f"Unsupported strategy for candidate {candidate_id!r}")
        if not isinstance(item.get("parameters"), dict):
            raise ValueError(f"Candidate {candidate_id!r} must define parameter values")
        multiplier = item.get("memory_multiplier")
        if not isinstance(multiplier, int) or multiplier < 1:
            raise ValueError(f"Candidate {candidate_id!r} must define a positive memory multiplier")
        candidate_specs[candidate_id] = CandidateSpec(
            candidate_id=candidate_id,
            version=str(item["version"]),
            library=str(item["library"]),
            package=str(item["package"]),
            estimator=str(item["estimator"]),
            strategy=str(item["strategy"]),
            seed_parameter=str(item["seed_parameter"]),
            memory_multiplier=multiplier,
            enabled=bool(item.get("enabled", False)),
            parameters=dict(item["parameters"]),
        )
    required = {
        "catalog_version",
        "default_seed",
        "chunksize",
        "pilot_train_rows",
        "recall_at_k",
        "max_model_artifact_mib",
        "materialized_fixed_overhead_mib",
    }
    if required.difference(data):
        raise ValueError(f"Experiment catalog is missing keys: {sorted(required.difference(data))}")
    return ExperimentCatalog(
        version=str(data["catalog_version"]),
        sha256=hashlib.sha256(raw).hexdigest(),
        default_seed=int(data["default_seed"]),
        chunksize=int(data["chunksize"]),
        pilot_train_rows=int(data["pilot_train_rows"]),
        recall_at_k=int(data["recall_at_k"]),
        max_model_artifact_mib=int(data["max_model_artifact_mib"]),
        materialized_fixed_overhead_mib=int(data["materialized_fixed_overhead_mib"]),
        candidates=candidate_specs,
    )


def candidate_catalog() -> list[dict[str, Any]]:
    """Return a display-safe inventory, including optional disabled libraries."""
    catalog = load_experiment_catalog()
    result = []
    for spec in catalog.candidates.values():
        try:
            installed_version = importlib.metadata.version(spec.package)
            installed = True
        except importlib.metadata.PackageNotFoundError:
            installed_version = None
            installed = False
        result.append(
            {
                "candidate_id": spec.candidate_id,
                "version": spec.version,
                "library": spec.library,
                "strategy": spec.strategy,
                "enabled": spec.enabled,
                "installed": installed,
                "installed_version": installed_version,
            }
        )
    return result


def _estimator_for(spec: CandidateSpec, seed: int) -> Any:
    if not spec.enabled:
        raise CandidateUnavailable(f"Candidate {spec.candidate_id!r} is disabled in the catalog")
    try:
        importlib.metadata.version(spec.package)
    except importlib.metadata.PackageNotFoundError as error:
        raise CandidateUnavailable(
            f"Candidate {spec.candidate_id!r} requires optional package {spec.package!r}"
        ) from error
    if spec.library == "scikit-learn":
        estimator_class = SKLEARN_ESTIMATORS.get(spec.estimator)
        if estimator_class is None:
            raise CandidateUnavailable(f"No scikit-learn adapter for {spec.estimator!r}")
    else:
        module_name = {
            "xgboost": "xgboost",
            "lightgbm": "lightgbm",
            "catboost": "catboost",
        }.get(spec.library)
        if module_name is None:
            raise CandidateUnavailable(f"No plugin adapter for library {spec.library!r}")
        module = importlib.import_module(module_name)
        estimator_class = getattr(module, spec.estimator)
    parameters = dict(spec.parameters)
    parameters[spec.seed_parameter] = seed
    return estimator_class(**parameters)


def _iter_split(
    snapshot: Path,
    config: FeatureConfig,
    split: str,
    chunksize: int,
) -> Iterator[FeatureBatch]:
    if split not in {"train", "validation"}:
        raise ValueError("Experiments may only load train or validation")
    yield from iter_snapshot_batches(snapshot, config, split=split, chunksize=chunksize)


def _numeric_columns(config: FeatureConfig) -> list[str]:
    return [name for name in ("step", "amount") if name in config.output_columns]


def _to_matrix(batch: FeatureBatch, config: FeatureConfig, scaler: StandardScaler) -> np.ndarray:
    matrix = batch.X.loc[:, list(config.output_columns)].to_numpy(dtype=np.float64, copy=True)
    numeric = _numeric_columns(config)
    indices = [config.output_columns.index(name) for name in numeric]
    matrix[:, indices] = scaler.transform(matrix[:, indices])
    return matrix.astype(np.float32, copy=False)


def _fit_train_statistics(
    snapshot: Path,
    config: FeatureConfig,
    chunksize: int,
) -> tuple[StandardScaler, dict[int, int], int]:
    scaler = StandardScaler()
    counts = {0: 0, 1: 0}
    rows = 0
    columns = _numeric_columns(config)
    for batch in _iter_split(snapshot, config, "train", chunksize):
        scaler.partial_fit(batch.X.loc[:, columns].to_numpy(dtype=np.float64))
        labels = batch.y.to_numpy(dtype=np.int8)
        counts[0] += int(np.count_nonzero(labels == 0))
        counts[1] += int(np.count_nonzero(labels == 1))
        rows += int(labels.size)
    if not rows or not counts[0] or not counts[1]:
        raise ExperimentError("Train must contain both classes")
    return scaler, counts, rows


def _sample_train_positions(
    snapshot: Path,
    config: FeatureConfig,
    chunksize: int,
    *,
    limit: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    rows = sum(len(batch.y) for batch in _iter_split(snapshot, config, "train", chunksize))
    if rows < 1:
        raise ExperimentError("Train partition is empty")
    sample_size = min(limit, rows)
    positions = np.sort(np.random.default_rng(seed).choice(rows, size=sample_size, replace=False))
    return positions, rows


def _collect_pilot_matrix(
    snapshot: Path,
    config: FeatureConfig,
    chunksize: int,
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler, dict[int, int], np.ndarray]:
    features: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    record_ids: list[np.ndarray] = []
    seen = 0
    for batch in _iter_split(snapshot, config, "train", chunksize):
        stop = seen + len(batch.y)
        left = int(np.searchsorted(positions, seen, side="left"))
        right = int(np.searchsorted(positions, stop, side="left"))
        if right > left:
            local = positions[left:right] - seen
            selected = batch.X.iloc[local].loc[:, list(config.output_columns)]
            features.append(selected.to_numpy(dtype=np.float64, copy=True))
            labels_list.append(batch.y.iloc[local].to_numpy(dtype=np.int8, copy=True))
            record_ids.append(
                batch.source_record_numbers.iloc[local].to_numpy(dtype=np.int64, copy=True)
            )
        seen = stop
    if seen <= int(positions[-1]):
        raise ExperimentError("Pilot positions exceeded the train partition")
    matrix = np.concatenate(features, axis=0)
    labels = np.concatenate(labels_list)
    ids = np.concatenate(record_ids)
    numeric = _numeric_columns(config)
    indices = [config.output_columns.index(name) for name in numeric]
    scaler = StandardScaler().fit(matrix[:, indices])
    matrix[:, indices] = scaler.transform(matrix[:, indices])
    counts = {label: int(np.count_nonzero(labels == label)) for label in (0, 1)}
    if not counts[0] or not counts[1]:
        raise ExperimentError(
            "Deterministic train pilot did not contain both classes; increase pilot_train_rows"
        )
    return matrix.astype(np.float32), labels, scaler, counts, ids


def _materialization_estimate_mib(
    rows: int,
    feature_count: int,
    spec: CandidateSpec,
    catalog: ExperimentCatalog,
) -> int:
    matrix_bytes = rows * feature_count * np.dtype(np.float32).itemsize
    labels_and_weights = rows * (np.dtype(np.int8).itemsize + np.dtype(np.float64).itemsize)
    estimated = (
        catalog.materialized_fixed_overhead_mib * 1024**2
        + (matrix_bytes + labels_and_weights) * spec.memory_multiplier
    )
    return int(np.ceil(estimated / 1024**2))


def _materialize_train(
    snapshot: Path,
    config: FeatureConfig,
    scaler: StandardScaler,
    chunksize: int,
    rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.empty((rows, len(config.output_columns)), dtype=np.float32)
    labels = np.empty(rows, dtype=np.int8)
    offset = 0
    for batch in _iter_split(snapshot, config, "train", chunksize):
        stop = offset + len(batch.y)
        matrix[offset:stop] = _to_matrix(batch, config, scaler)
        labels[offset:stop] = batch.y.to_numpy(dtype=np.int8)
        offset = stop
    if offset != rows:
        raise ExperimentError(f"Materialized {offset} train rows; expected {rows}")
    return matrix, labels


def _scores_for(estimator: Any, matrix: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        scores = np.asarray(estimator.predict_proba(matrix))
        classes = list(estimator.classes_)
        return scores[:, classes.index(1)].astype(np.float64, copy=False)
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(matrix), dtype=np.float64)
    raise ExperimentError("Candidate must expose predict_proba or decision_function")


def _locked_dependency_versions(lock_path: Path) -> dict[str, str | None]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    versions: dict[str, str | None] = {}
    for package in lock.get("package", []):
        name = str(package["name"])
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _evaluate_validation(
    snapshot: Path,
    config: FeatureConfig,
    scaler: StandardScaler,
    estimator: Any,
    chunksize: int,
    recall_at_k: int,
) -> tuple[dict[str, Any], int]:
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    rows = 0
    for batch in _iter_split(snapshot, config, "validation", chunksize):
        matrix = _to_matrix(batch, config, scaler)
        current_labels = batch.y.to_numpy(dtype=np.int8, copy=True)
        labels.append(current_labels)
        scores.append(_scores_for(estimator, matrix))
        rows += int(current_labels.size)
    if not rows:
        raise ExperimentError("Validation partition is empty")
    all_labels = np.concatenate(labels)
    all_scores = np.concatenate(scores)
    if not np.isin(all_labels, CLASS_LABELS).all():
        raise ExperimentError("Validation yielded unexpected class labels")
    return evaluate_scores(all_labels, all_scores, recall_at_k=recall_at_k), rows


def _peak_rss_mib() -> float | None:
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    peak_bytes = peak if platform.system() == "Darwin" else peak * 1024
    return round(peak_bytes / 1024**2, 2)


def _train_incremental_pilot(
    estimator: Any,
    matrix: np.ndarray,
    labels: np.ndarray,
    counts: dict[int, int],
    chunksize: int,
) -> None:
    weights = {label: len(labels) / (2.0 * count) for label, count in counts.items()}
    first = True
    for start in range(0, len(labels), chunksize):
        stop = min(start + chunksize, len(labels))
        y = labels[start:stop]
        kwargs: dict[str, Any] = {
            "sample_weight": np.asarray([weights[int(value)] for value in y], dtype=np.float64)
        }
        if first:
            kwargs["classes"] = CLASS_LABELS
        estimator.partial_fit(matrix[start:stop], y, **kwargs)
        first = False


def _train_incremental_full(
    estimator: Any,
    snapshot: Path,
    config: FeatureConfig,
    scaler: StandardScaler,
    chunksize: int,
    counts: dict[int, int],
) -> int:
    total = sum(counts.values())
    weights = {label: total / (2.0 * count) for label, count in counts.items()}
    first = True
    rows = 0
    for batch in _iter_split(snapshot, config, "train", chunksize):
        matrix = _to_matrix(batch, config, scaler)
        labels = batch.y.to_numpy(dtype=np.int8)
        kwargs: dict[str, Any] = {
            "sample_weight": np.asarray([weights[int(value)] for value in labels], dtype=np.float64)
        }
        if first:
            kwargs["classes"] = CLASS_LABELS
        estimator.partial_fit(matrix, labels, **kwargs)
        first = False
        rows += len(labels)
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def _write_legacy_leaderboard_entries(
    entries: Any,
    leaderboard_path: str | Path,
) -> dict[str, Any]:
    """Write the explicitly requested historical index; modern leaderboard reads bundles."""
    items = list(entries)
    items.sort(
        key=lambda item: (
            item["snapshot_id"],
            item["feature_config_sha256"],
            item["feature_variant"],
            item["mode"],
            item["training_rows_used"],
            item["seed"],
            item["chunksize"],
            -item["average_precision"],
            item["candidate_id"],
            item["run_id"],
        )
    )
    grouped: dict[tuple[str, str, str, str, int, int, int], int] = {}
    for item in items:
        group = (
            item["snapshot_id"],
            item["feature_config_sha256"],
            item["feature_variant"],
            item["mode"],
            item["training_rows_used"],
            item["seed"],
            item["chunksize"],
        )
        grouped[group] = grouped.get(group, 0) + 1
        item["rank_in_group"] = grouped[group]
    result = {"leaderboard_version": 1, "runs": items}
    _write_json(Path(leaderboard_path), result)
    return result


def register_baseline_artifact(
    baseline_path: str | Path,
    leaderboard_path: str | Path,
) -> dict[str, Any]:
    """Register the already trained baseline without retraining or copying its model."""
    path = Path(baseline_path)
    raw = path.read_bytes()
    artifact = json.loads(raw)
    if artifact.get("artifact_format") != "fraudstream_linear_baseline_v1":
        raise ValueError(f"Not a FraudStream baseline artifact: {path}")
    selected = artifact["selection"]["selected_variant"]
    metrics = artifact["validation"][selected]
    reproducibility = artifact["reproducibility"]
    artifact_sha256 = hashlib.sha256(raw).hexdigest()
    entry = {
        "run_id": f"baseline-{artifact_sha256[:20]}",
        "candidate_id": "sgd_logistic",
        "candidate_version": load_experiment_catalog().candidates["sgd_logistic"].version,
        "candidate_parameters": artifact["hyperparameters"],
        "snapshot_id": reproducibility["snapshot_id"],
        "feature_variant": selected,
        "feature_config_sha256": reproducibility["feature_config_sha256"],
        "mode": "full_train",
        "training_rows_used": artifact["training"]["rows_trained"],
        "seed": reproducibility["random_seed"],
        "chunksize": reproducibility["chunksize"],
        "validation_rows": metrics["rows"],
        "validation_complete": True,
        "average_precision": metrics["average_precision"],
        "recall_at_k": metrics["recall_at_k"],
        "duration_seconds": None,
        "peak_rss_mib": None,
        "estimated_peak_working_set_mib": None,
        "explicit_memory_budget_mib": None,
        "official_comparison_eligible": True,
        "source": "imported_baseline_artifact",
        "source_artifact": str(path),
        "source_artifact_sha256": artifact_sha256,
    }
    leaderboard_path = Path(leaderboard_path)
    existing = (
        json.loads(leaderboard_path.read_text(encoding="utf-8"))
        if leaderboard_path.is_file()
        else {"runs": []}
    )
    entries = {item["run_id"]: item for item in existing.get("runs", [])}
    entries[entry["run_id"]] = entry
    return _write_legacy_leaderboard_entries(entries.values(), leaderboard_path)


def run_experiment(
    snapshot_path: str | Path,
    candidate_id: str,
    *,
    feature_variant: str = "without_step",
    mode: str = "pilot_train",
    seed: int | None = None,
    chunksize: int | None = None,
    pilot_train_rows: int | None = None,
    max_memory_mib: int | None = None,
    artifact_root: str | Path = "artifacts/experiments",
) -> dict[str, Any]:
    """Run one candidate and retain a failed staging record if it aborts."""
    staging_holder: list[Path] = []
    try:
        return _run_experiment(
            snapshot_path,
            candidate_id,
            feature_variant=feature_variant,
            mode=mode,
            seed=seed,
            chunksize=chunksize,
            pilot_train_rows=pilot_train_rows,
            max_memory_mib=max_memory_mib,
            artifact_root=artifact_root,
            _staging_holder=staging_holder,
        )
    except BaseException as error:
        if staging_holder:
            mark_staging_failed(staging_holder[0], error)
        raise


def _run_experiment(
    snapshot_path: str | Path,
    candidate_id: str,
    *,
    feature_variant: str = "without_step",
    mode: str = "pilot_train",
    seed: int | None = None,
    chunksize: int | None = None,
    pilot_train_rows: int | None = None,
    max_memory_mib: int | None = None,
    artifact_root: str | Path = "artifacts/experiments",
    _staging_holder: list[Path] | None = None,
) -> dict[str, Any]:
    """Run one explicitly requested candidate; this function never loads test."""
    if mode not in {"pilot_train", "full_train"}:
        raise ValueError("mode must be 'pilot_train' or 'full_train'")
    catalog = load_experiment_catalog()
    spec = catalog.candidates.get(candidate_id)
    if spec is None:
        raise ValueError(
            f"Unknown candidate {candidate_id!r}; choices: {sorted(catalog.candidates)}"
        )
    actual_seed = catalog.default_seed if seed is None else seed
    actual_chunksize = catalog.chunksize if chunksize is None else chunksize
    sample_limit = catalog.pilot_train_rows if pilot_train_rows is None else pilot_train_rows
    if actual_seed < 0 or actual_chunksize < 1:
        raise ValueError("seed must be non-negative and chunksize positive")
    if mode == "pilot_train" and sample_limit < 2:
        raise ValueError("pilot_train_rows must be at least two")
    if mode == "pilot_train" and sample_limit > catalog.pilot_train_rows:
        raise ValueError(
            f"pilot_train_rows exceeds the versioned limit of {catalog.pilot_train_rows}; "
            "raise the catalog limit deliberately after reviewing memory needs"
        )
    if mode == "full_train" and spec.strategy != "incremental" and max_memory_mib is None:
        raise MemoryBudgetRequired(
            "Full materialized training requires an explicit --max-memory-mib budget"
        )

    started = time.perf_counter()
    snapshot = Path(snapshot_path)
    manifest = verify_snapshot(snapshot)
    if manifest["dataset"]["schema_version"] != "paysim_source_v1":
        raise ExperimentError("Experiment runner requires a paysim_source_v1 snapshot")
    feature_config = load_feature_config(variant=feature_variant)
    estimator = _estimator_for(spec, actual_seed)
    try:
        package_version = importlib.metadata.version(spec.package)
    except importlib.metadata.PackageNotFoundError:
        package_version = "unknown"
    environment = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": importlib.metadata.version("pandas"),
        "candidate_package_version": package_version,
        "locked_dependency_versions": _locked_dependency_versions(
            Path(__file__).resolve().parents[2] / "uv.lock"
        ),
    }
    identity_inputs = {
        "protocol_version": "fraudstream_experiment_protocol_v2",
        "snapshot": {
            "snapshot_id": manifest["snapshot_id"],
            "source_sha256": manifest["source"]["sha256"],
            "artifact_sha256": manifest["artifact"]["sha256"],
            "row_count": manifest["dataset"]["row_count"],
        },
        "candidate": {
            "id": spec.candidate_id,
            "version": spec.version,
            "library": spec.library,
            "package": spec.package,
            "package_version": package_version,
            "parameters": {**spec.parameters, spec.seed_parameter: actual_seed},
        },
        "features": {
            "variant": feature_variant,
            "version": feature_config.feature_version,
            "config_sha256": feature_config.sha256,
        },
        "execution": {
            "mode": mode,
            "seed": actual_seed,
            "chunksize": actual_chunksize,
            "pilot_train_rows_limit": sample_limit if mode == "pilot_train" else None,
            "max_memory_mib": max_memory_mib,
            "recall_at_k": catalog.recall_at_k,
            "class_balance": "inverse_frequency_from_training_rows",
        },
        "environment": environment,
    }
    repo_root = Path(__file__).resolve().parents[2]
    experiment_id, reproduction = build_experiment_identity(
        identity_inputs,
        repo_root=repo_root,
        source_paths=REPRODUCIBILITY_FILES,
    )
    run_id = new_run_id()
    artifact_root_path = Path(artifact_root)
    staging_path = begin_staging(
        artifact_root_path,
        run_id=run_id,
        experiment_id=experiment_id,
        reproduction=reproduction,
    )
    if _staging_holder is not None:
        _staging_holder.append(staging_path)

    pilot_ids: np.ndarray | None = None
    pilot_matrix: np.ndarray | None = None
    pilot_labels: np.ndarray | None = None
    if mode == "pilot_train":
        positions, train_available = _sample_train_positions(
            snapshot,
            feature_config,
            actual_chunksize,
            limit=sample_limit,
            seed=actual_seed,
        )
        pilot_matrix, pilot_labels, scaler, train_counts, pilot_ids = _collect_pilot_matrix(
            snapshot, feature_config, actual_chunksize, positions
        )
        train_rows_used = len(pilot_labels)
    else:
        scaler, train_counts, train_available = _fit_train_statistics(
            snapshot, feature_config, actual_chunksize
        )
        train_rows_used = train_available

    class_weights = {
        label: train_rows_used / (2.0 * count) for label, count in train_counts.items()
    }
    estimated_mib: int | None = None
    if mode == "pilot_train":
        assert pilot_matrix is not None and pilot_labels is not None
        if spec.strategy == "incremental":
            _train_incremental_pilot(
                estimator, pilot_matrix, pilot_labels, train_counts, actual_chunksize
            )
        else:
            sample_weights = np.asarray(
                [class_weights[int(value)] for value in pilot_labels], dtype=np.float64
            )
            estimator.fit(pilot_matrix, pilot_labels, sample_weight=sample_weights)
    elif spec.strategy == "incremental":
        rows_trained = _train_incremental_full(
            estimator,
            snapshot,
            feature_config,
            scaler,
            actual_chunksize,
            train_counts,
        )
        if rows_trained != train_rows_used:
            raise ExperimentError(f"Incremental fit saw {rows_trained}; expected {train_rows_used}")
    else:
        estimated_mib = _materialization_estimate_mib(
            train_rows_used, len(feature_config.output_columns), spec, catalog
        )
        if estimated_mib > int(max_memory_mib or 0):
            raise MemoryBudgetExceeded(
                f"Estimated {estimated_mib} MiB exceeds explicit budget {max_memory_mib} MiB; "
                "reduce the experiment or raise the budget deliberately"
            )
        matrix, labels = _materialize_train(
            snapshot, feature_config, scaler, actual_chunksize, train_rows_used
        )
        sample_weights = np.asarray(
            [class_weights[int(value)] for value in labels], dtype=np.float64
        )
        estimator.fit(matrix, labels, sample_weight=sample_weights)

    metrics, validation_rows = _evaluate_validation(
        snapshot,
        feature_config,
        scaler,
        estimator,
        actual_chunksize,
        catalog.recall_at_k,
    )
    duration = round(time.perf_counter() - started, 6)
    model_payload = pickle.dumps(
        {
            "estimator": estimator,
            "scaler": scaler,
            "feature_variant": feature_variant,
            "feature_version": feature_config.feature_version,
            "feature_config_sha256": feature_config.sha256,
            "feature_columns": list(feature_config.output_columns),
            "snapshot_id": manifest["snapshot_id"],
            "candidate_id": spec.candidate_id,
        },
        protocol=5,
    )
    artifact_mib = len(model_payload) / 1024**2
    if artifact_mib > catalog.max_model_artifact_mib:
        raise ExperimentError(
            f"Model artifact is {artifact_mib:.1f} MiB; limit is "
            f"{catalog.max_model_artifact_mib} MiB"
        )
    model_sha256 = hashlib.sha256(model_payload).hexdigest()
    pilot_sample_hash = (
        hashlib.sha256(pilot_ids.astype("<i8", copy=False).tobytes()).hexdigest()
        if pilot_ids is not None
        else None
    )
    reproducible_clean = reproduction["fingerprint"]["git"]["reproducible_clean"]
    report = {
        "report_version": 2,
        "run_id": run_id,
        "experiment_id": experiment_id,
        "candidate": {
            "id": spec.candidate_id,
            "version": spec.version,
            "library": spec.library,
            "package_version": package_version,
            "strategy": spec.strategy,
            "parameters": {**spec.parameters, spec.seed_parameter: actual_seed},
        },
        "snapshot": {
            "snapshot_id": manifest["snapshot_id"],
            "source_sha256": manifest["source"]["sha256"],
            "artifact_sha256": manifest["artifact"]["sha256"],
            "row_count": manifest["dataset"]["row_count"],
        },
        "configuration": {
            "catalog_version": catalog.version,
            "catalog_sha256": catalog.sha256,
            "feature_version": feature_config.feature_version,
            "feature_config_sha256": feature_config.sha256,
            "variant": feature_variant,
            "seed": actual_seed,
            "chunksize": actual_chunksize,
            "recall_at_k": catalog.recall_at_k,
            "class_balance": "inverse_frequency_from_training_rows",
            "class_weights": {str(key): value for key, value in class_weights.items()},
        },
        "selection": {
            "mode": mode,
            "feature_variant": feature_variant,
            "selection_metric": "average_precision",
            "threshold_source": "validation_only",
            "official_comparison_eligible": mode == "full_train" and reproducible_clean,
            "pilot_sampling": (
                "uniform_without_replacement_by_train_position" if mode == "pilot_train" else None
            ),
        },
        "training": {
            "split": "train",
            "rows_available": train_available,
            "rows_used": train_rows_used,
            "class_counts_used": {str(key): value for key, value in train_counts.items()},
            "pilot_source_record_numbers_sha256": pilot_sample_hash,
        },
        "validation": {"split": "validation", "complete": True, "rows": validation_rows},
        "metrics": metrics,
        "resources": {
            "duration_seconds": duration,
            "peak_rss_mib": _peak_rss_mib(),
            "duration_scope": "snapshot_verification_train_fit_validation",
            "peak_rss_scope": "process_lifetime_high_water_mark",
            "estimated_peak_working_set_mib": estimated_mib,
            "explicit_memory_budget_mib": max_memory_mib,
            "model_artifact_mib": round(artifact_mib, 6),
        },
        "environment": {
            **environment,
        },
        "reproducibility": {
            "git": reproduction["fingerprint"]["git"],
            "reproducible_clean": reproducible_clean,
            "source_sha256": reproduction["fingerprint"]["source_sha256"],
        },
        "artifacts": {
            "bundle_path": f"runs/{run_id}",
            "model_file": "model.pkl",
            "model_sha256": model_sha256,
            "report_file": "report.json",
            "reproduction_file": "reproduction.json",
            "manifest_file": "manifest.json",
        },
    }
    reproduction["reproducible_clean"] = reproducible_clean
    bundle_path = publish_bundle(
        artifact_root_path,
        run_id=run_id,
        experiment_id=experiment_id,
        model_payload=model_payload,
        report=report,
        reproduction=reproduction,
        staging_path=staging_path,
    )
    rebuild_leaderboard(artifact_root_path)
    report["artifacts"]["bundle_path"] = bundle_path.relative_to(
        artifact_root_path.resolve(strict=True)
    ).as_posix()
    return report
