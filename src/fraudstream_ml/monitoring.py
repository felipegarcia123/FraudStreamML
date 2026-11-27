"""Train-only drift references and immutable batch monitoring reports."""

from __future__ import annotations

import bisect
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import tomllib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from fraudstream_ml.batch_scoring import OUTPUT_COLUMNS, BatchInputError, verify_batch
from fraudstream_ml.experiment_store import ArtifactIntegrityError, canonical_json, file_sha256
from fraudstream_ml.features import DEFAULT_FEATURE_CHUNK_SIZE, iter_snapshot_batches
from fraudstream_ml.serving import (
    EXPECTED_FEATURE_VARIANT,
    PROJECT_ROOT,
    FrozenModel,
    ServingSettings,
    load_verified_model,
    score_transactions,
)
from fraudstream_ml.snapshots import verify_snapshot

MONITORING_CONFIG_NAME = "monitoring_v1.toml"
REFERENCE_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1
MONITOR_CODE_PATHS = (
    "src/fraudstream_ml/monitoring.py",
    "src/fraudstream_ml/features.py",
    "src/fraudstream_ml/serving.py",
    "src/fraudstream_ml/batch_scoring.py",
)
TYPE_CATEGORIES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")


class MonitoringError(RuntimeError):
    """Reference or monitoring work could not complete safely."""


@dataclass(frozen=True)
class MonitoringConfig:
    version: str
    sample_size: int
    seed: int
    amount_upper_edges: tuple[float, ...]
    score_edges: tuple[float, ...]
    psi_smoothing: float
    psi_warn: float
    psi_alert: float
    type_total_variation_warn: float
    type_total_variation_alert: float
    flag_rate_delta_warn: float
    flag_rate_delta_alert: float
    minimum_batch_rows: int
    sha256: str


@dataclass(frozen=True)
class ReferenceRun:
    reference_id: str
    train_rows: int
    score_sample_rows: int
    reference_path: Path
    reused: bool


@dataclass(frozen=True)
class MonitorRun:
    monitor_id: str
    batch_id: str
    rows_monitored: int
    status: str
    report_path: Path
    reused: bool


def load_monitoring_config(config_path: str | Path | None = None) -> MonitoringConfig:
    raw = (
        files("fraudstream_ml").joinpath("configs", MONITORING_CONFIG_NAME).read_bytes()
        if config_path is None
        else Path(config_path).read_bytes()
    )
    parsed = tomllib.loads(raw.decode("utf-8"))
    reference = parsed.get("reference", {})
    drift = parsed.get("drift", {})
    amount_edges = tuple(float(value) for value in reference.get("amount_upper_edges", ()))
    score_edges = tuple(float(value) for value in reference.get("score_edges", ()))
    if not parsed.get("monitoring_version"):
        raise ValueError("Monitoring config needs a version")
    if type(reference.get("sample_size")) is not int or reference["sample_size"] < 1:
        raise ValueError("Reference sample_size must be a positive integer")
    if type(reference.get("seed")) is not int:
        raise ValueError("Reference seed must be an integer")
    if not amount_edges or any(not math.isfinite(value) or value <= 0 for value in amount_edges):
        raise ValueError("Amount histogram edges must be positive")
    if tuple(sorted(set(amount_edges))) != amount_edges:
        raise ValueError("Amount histogram edges must be strictly increasing")
    if (
        len(score_edges) < 2
        or any(not math.isfinite(value) for value in score_edges)
        or score_edges[0] != 0.0
        or score_edges[-1] != 1.0
    ):
        raise ValueError("Score histogram edges must cover [0, 1]")
    if tuple(sorted(set(score_edges))) != score_edges:
        raise ValueError("Score histogram edges must be strictly increasing")
    thresholds = (
        float(drift.get("psi_warn", -1)),
        float(drift.get("psi_alert", -1)),
        float(drift.get("type_total_variation_warn", -1)),
        float(drift.get("type_total_variation_alert", -1)),
        float(drift.get("flag_rate_delta_warn", -1)),
        float(drift.get("flag_rate_delta_alert", -1)),
    )
    if any(not math.isfinite(value) or value < 0 for value in thresholds) or any(
        warn >= alert for warn, alert in (thresholds[0:2], thresholds[2:4], thresholds[4:6])
    ):
        raise ValueError("Each drift alert threshold must exceed its warning threshold")
    smoothing = float(drift.get("psi_smoothing", 0))
    minimum = drift.get("minimum_batch_rows")
    if not math.isfinite(smoothing) or smoothing <= 0 or type(minimum) is not int or minimum < 1:
        raise ValueError("PSI smoothing and minimum_batch_rows must be positive")
    return MonitoringConfig(
        version=str(parsed["monitoring_version"]),
        sample_size=reference["sample_size"],
        seed=reference["seed"],
        amount_upper_edges=amount_edges,
        score_edges=score_edges,
        psi_smoothing=smoothing,
        psi_warn=thresholds[0],
        psi_alert=thresholds[1],
        type_total_variation_warn=thresholds[2],
        type_total_variation_alert=thresholds[3],
        flag_rate_delta_warn=thresholds[4],
        flag_rate_delta_alert=thresholds[5],
        minimum_batch_rows=minimum,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as output:
        os.chmod(temporary, 0o600)
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    _write_bytes(path, (payload + "\n").encode("utf-8"))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactIntegrityError(
            "Monitoring artifact metadata is missing or invalid"
        ) from error
    if not isinstance(payload, dict):
        raise ArtifactIntegrityError("Monitoring artifact metadata must be a JSON object")
    return payload


def _ensure_store_root(root_path: str | Path, collection: str) -> Path:
    requested = Path(root_path)
    requested.mkdir(parents=True, exist_ok=True, mode=0o700)
    if requested.is_symlink():
        raise ArtifactIntegrityError("Monitoring store root must not be a symlink")
    root = requested.resolve(strict=True)
    for name in (".staging", ".locks", collection):
        path = root / name
        if path.is_symlink():
            raise ArtifactIntegrityError("Monitoring store directories must not be symlinks")
        path.mkdir(mode=0o700, exist_ok=True)
    return root


def _update_attempt(stage: Path, status: str, **fields: Any) -> None:
    attempt = _read_json(stage / "attempt.json")
    attempt.update(status=status, **fields)
    _write_json(stage / "attempt.json", attempt)


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}


def _source_code_hashes() -> dict[str, str]:
    return {name: file_sha256(PROJECT_ROOT / name) for name in MONITOR_CODE_PATHS}


def _identity_id(identity: dict[str, Any]) -> str:
    return _sha256_json(identity)


def _verify_bundle_directory(
    path: Path,
    *,
    expected_id: str,
    id_key: str,
    payload_name: str,
) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    sidecar_path = path / "manifest.json.sha256"
    if manifest_path.is_symlink() or sidecar_path.is_symlink():
        raise ArtifactIntegrityError("Monitoring manifests must not be symlinks")
    manifest_bytes = manifest_path.read_bytes()
    sidecar = sidecar_path.read_text(encoding="ascii").strip()
    if len(sidecar) != 64 or hashlib.sha256(manifest_bytes).hexdigest() != sidecar:
        raise ArtifactIntegrityError("Monitoring manifest checksum mismatch")
    manifest = _read_json(manifest_path)
    files = manifest.get("files")
    if (
        manifest.get("bundle_version") != 1
        or manifest.get(id_key) != expected_id
        or not isinstance(files, dict)
        or set(files) != {"attempt.json", payload_name}
    ):
        raise ArtifactIntegrityError("Monitoring bundle identity or file inventory is invalid")
    for name, record in files.items():
        item = path / name
        if (
            not isinstance(record, dict)
            or item.is_symlink()
            or not item.is_file()
            or file_sha256(item) != record.get("sha256")
            or item.stat().st_size != record.get("size_bytes")
        ):
            raise ArtifactIntegrityError("Monitoring bundle file failed hash verification")
    attempt = _read_json(path / "attempt.json")
    if attempt.get("status") != "complete" or attempt.get(id_key) != expected_id:
        raise ArtifactIntegrityError("Monitoring publication attempt is incomplete")
    payload = _read_json(path / payload_name)
    identity = payload.get("identity")
    if not isinstance(identity, dict) or _identity_id(identity) != expected_id:
        raise ArtifactIntegrityError("Monitoring payload identity hash mismatch")
    content = {key: value for key, value in payload.items() if key != "content_sha256"}
    if payload.get("content_sha256") != _sha256_json(content):
        raise ArtifactIntegrityError("Monitoring payload content hash mismatch")
    return payload


def verify_reference(reference_root: str | Path, reference_id: str) -> dict[str, Any]:
    if len(reference_id) != 64 or any(char not in "0123456789abcdef" for char in reference_id):
        raise ValueError("reference_id must be a lowercase SHA-256")
    root = Path(reference_root)
    if root.is_symlink():
        raise ArtifactIntegrityError("Reference root must not be a symlink")
    root = root.resolve(strict=True)
    directory = root / "references" / reference_id
    if directory.is_symlink() or not directory.is_dir():
        raise ArtifactIntegrityError("Reference does not exist")
    reference = _verify_bundle_directory(
        directory,
        expected_id=reference_id,
        id_key="reference_id",
        payload_name="reference.json",
    )
    if reference.get("reference_version") != REFERENCE_SCHEMA_VERSION:
        raise ArtifactIntegrityError("Unsupported monitoring reference version")
    return reference


def verify_monitor_report(report_root: str | Path, monitor_id: str) -> dict[str, Any]:
    if len(monitor_id) != 64 or any(char not in "0123456789abcdef" for char in monitor_id):
        raise ValueError("monitor_id must be a lowercase SHA-256")
    root = Path(report_root)
    if root.is_symlink():
        raise ArtifactIntegrityError("Monitor report root must not be a symlink")
    root = root.resolve(strict=True)
    directory = root / "reports" / monitor_id
    if directory.is_symlink() or not directory.is_dir():
        raise ArtifactIntegrityError("Monitor report does not exist")
    report = _verify_bundle_directory(
        directory,
        expected_id=monitor_id,
        id_key="monitor_id",
        payload_name="report.json",
    )
    if report.get("report_version") != REPORT_SCHEMA_VERSION:
        raise ArtifactIntegrityError("Unsupported monitor report version")
    return report


def _make_bundle_manifest(
    stage: Path,
    *,
    object_id: str,
    id_key: str,
    payload_name: str,
) -> None:
    manifest = {
        "bundle_version": 1,
        id_key: object_id,
        "files": {
            "attempt.json": _file_record(stage / "attempt.json"),
            payload_name: _file_record(stage / payload_name),
        },
    }
    _write_json(stage / "manifest.json", manifest)
    digest = file_sha256(stage / "manifest.json")
    _write_bytes(stage / "manifest.json.sha256", f"{digest}\n".encode("ascii"))


def _publish_bundle(
    root: Path,
    stage: Path,
    *,
    object_id: str,
    id_key: str,
    payload_name: str,
    collection: str,
) -> Path:
    _make_bundle_manifest(
        stage,
        object_id=object_id,
        id_key=id_key,
        payload_name=payload_name,
    )
    _verify_bundle_directory(
        stage,
        expected_id=object_id,
        id_key=id_key,
        payload_name=payload_name,
    )
    lock = root / ".locks" / f"publish-{object_id}.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise MonitoringError("Another process is publishing this monitoring artifact") from error
    try:
        destination = root / collection / object_id
        if destination.exists():
            raise ArtifactIntegrityError("Refusing to overwrite an existing monitoring artifact")
        os.rename(stage, destination)
        descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        lock.rmdir()
    return destination


def _score_bin_counts(values: list[float], edges: tuple[float, ...]) -> list[int]:
    counts = [0] * (len(edges) - 1)
    for value in values:
        index = min(max(bisect.bisect_right(edges, value) - 1, 0), len(counts) - 1)
        counts[index] += 1
    return counts


def _reference_identity(
    snapshot_path: Path,
    snapshot_manifest: dict[str, Any],
    model: FrozenModel,
    settings: ServingSettings,
    config: MonitoringConfig,
    *,
    chunksize: int,
    sample_size: int,
) -> dict[str, Any]:
    return {
        "protocol_version": "fraudstream_train_drift_reference_v1",
        "snapshot_id": snapshot_manifest["snapshot_id"],
        "snapshot_manifest_sha256": file_sha256(snapshot_path / "manifest.json"),
        "snapshot_artifact_sha256": snapshot_manifest["artifact"]["sha256"],
        "split": "train",
        "labels_used": False,
        "selection_id": model.selection_id,
        "selection_sha256": file_sha256(
            settings.selection_root / model.selection_id / "selection.json"
        ),
        "run_id": model.run_id,
        "experiment_id": model.experiment_id,
        "model_sha256": model.model_sha256,
        "threshold": model.threshold,
        "feature_variant": model.feature_config.variant,
        "feature_config_sha256": model.feature_config.sha256,
        "monitoring_config_version": config.version,
        "monitoring_config_sha256": config.sha256,
        "amount_upper_edges": list(config.amount_upper_edges),
        "score_edges": list(config.score_edges),
        "score_sample_size_limit": sample_size,
        "sampling_seed": config.seed,
        "chunksize": chunksize,
        "python_version": platform.python_version(),
        "dependency_versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "scikit-learn", "scipy")
        },
        "code_sha256": _source_code_hashes(),
    }


def _train_statistics(
    snapshot_path: Path,
    model: FrozenModel,
    config: MonitoringConfig,
    *,
    chunksize: int,
    sample_size: int,
) -> dict[str, Any]:
    amount_counts = [0] * (len(config.amount_upper_edges) + 1)
    type_counts = dict.fromkeys(TYPE_CATEGORIES, 0)
    reservoir: list[tuple[str, float]] = []
    rng = random.Random(config.seed)
    rows_seen = 0
    feature_columns = tuple(model.feature_config.output_columns)
    type_columns = tuple(f"type__{name.lower()}" for name in TYPE_CATEGORIES)

    for batch in iter_snapshot_batches(
        snapshot_path,
        model.feature_config,
        chunksize=chunksize,
        split="train",
    ):
        if batch.variant != EXPECTED_FEATURE_VARIANT or tuple(batch.X.columns) != feature_columns:
            raise ArtifactIntegrityError(
                "Snapshot feature batch is incompatible with the selection"
            )
        if "amount" not in batch.X or not set(type_columns).issubset(batch.X.columns):
            raise ArtifactIntegrityError("Snapshot train features do not match monitoring schema")
        amounts = batch.X["amount"].to_numpy(dtype=np.float64, copy=False)
        one_hot = batch.X.loc[:, type_columns].to_numpy(dtype=np.uint8, copy=False)
        if not np.all(one_hot.sum(axis=1) == 1):
            raise ArtifactIntegrityError("Train batch contains invalid transaction type encoding")
        amount_bin_indexes = np.searchsorted(
            np.asarray(config.amount_upper_edges), amounts, side="right"
        )
        chunk_amount_counts = np.bincount(
            amount_bin_indexes,
            minlength=len(config.amount_upper_edges) + 1,
        )
        amount_counts = [
            old + int(increment)
            for old, increment in zip(amount_counts, chunk_amount_counts, strict=True)
        ]
        chunk_type_counts = one_hot.sum(axis=0, dtype=np.int64)
        for category, count in zip(TYPE_CATEGORIES, chunk_type_counts, strict=True):
            type_counts[category] += int(count)

        category_indexes = one_hot.argmax(axis=1)
        for category_index, amount in zip(category_indexes, amounts, strict=True):
            rows_seen += 1
            observation = (TYPE_CATEGORIES[int(category_index)], float(amount))
            if len(reservoir) < sample_size:
                reservoir.append(observation)
            else:
                replacement = rng.randrange(rows_seen)
                if replacement < sample_size:
                    reservoir[replacement] = observation

    if rows_seen == 0 or not reservoir:
        raise MonitoringError("Train split has no rows for a drift reference")
    scored = score_transactions(reservoir, model)
    reference_scores = [item.risk_score for item in scored]
    score_counts = _score_bin_counts(reference_scores, config.score_edges)
    flagged_count = sum(item.is_flagged for item in scored)
    return {
        "train_rows_scanned": rows_seen,
        "amount": {
            "bins": _amount_bin_labels(config.amount_upper_edges),
            "counts": amount_counts,
            "sample_rows": rows_seen,
            "method": "fixed_versioned_edges_exact_train_counts",
        },
        "type": {
            "categories": list(TYPE_CATEGORIES),
            "counts": type_counts,
            "sample_rows": rows_seen,
        },
        "risk_score": {
            "bins": _score_bin_labels(config.score_edges),
            "counts": score_counts,
            "sample_rows": len(reference_scores),
            "source": "deterministic_uniform_reservoir_from_train",
            "sampling_seed": config.seed,
            "model_scores_are_in_sample": True,
            "threshold": model.threshold,
            "flagged_count": flagged_count,
            "flagged_rate": flagged_count / len(reference_scores),
        },
    }


def _amount_bin_labels(upper_edges: tuple[float, ...]) -> list[str]:
    edges = (0.0, *upper_edges)
    labels = [f"[{edges[index]:g},{edges[index + 1]:g})" for index in range(len(edges) - 1)]
    labels.append(f"[{upper_edges[-1]:g},+inf)")
    return labels


def _score_bin_labels(edges: tuple[float, ...]) -> list[str]:
    return [
        f"[{lower:g},{upper:g}{']' if index == len(edges) - 2 else ')'}"
        for index, (lower, upper) in enumerate(zip(edges, edges[1:], strict=False))
    ]


def build_reference(
    snapshot_path: str | Path,
    reference_root: str | Path,
    *,
    chunksize: int = DEFAULT_FEATURE_CHUNK_SIZE,
    sample_size: int | None = None,
    settings: ServingSettings | None = None,
    config_path: str | Path | None = None,
) -> ReferenceRun:
    """Build train-only distributions without fitting or using target labels."""
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer")
    trusted_settings = settings or ServingSettings.from_environment()
    model = load_verified_model(trusted_settings)
    if model.feature_config.variant != EXPECTED_FEATURE_VARIANT:
        raise ArtifactIntegrityError("The selected model uses an unsupported feature variant")
    config = load_monitoring_config(config_path)
    effective_sample_size = config.sample_size if sample_size is None else sample_size
    if type(effective_sample_size) is not int or effective_sample_size < 1:
        raise ValueError("sample_size must be positive")
    snapshot = Path(snapshot_path)
    snapshot_manifest = verify_snapshot(snapshot)
    identity = _reference_identity(
        snapshot,
        snapshot_manifest,
        model,
        trusted_settings,
        config,
        chunksize=chunksize,
        sample_size=effective_sample_size,
    )
    reference_id = _identity_id(identity)
    root = _ensure_store_root(reference_root, "references")
    destination = root / "references" / reference_id
    if destination.exists():
        reference = verify_reference(root, reference_id)
        if canonical_json(reference["identity"]) != canonical_json(identity):
            raise ArtifactIntegrityError("Existing reference uses different provenance")
        return ReferenceRun(
            reference_id,
            reference["statistics"]["train_rows_scanned"],
            reference["statistics"]["risk_score"]["sample_rows"],
            destination / "reference.json",
            True,
        )

    execution_id = uuid.uuid4().hex
    stage = root / ".staging" / f"{reference_id}-{execution_id}"
    stage.mkdir(mode=0o700)
    _write_json(
        stage / "attempt.json",
        {
            "attempt_version": 1,
            "reference_id": reference_id,
            "execution_id": execution_id,
            "started_at_utc": datetime.now(UTC).isoformat(),
            "status": "running",
        },
    )
    lock = root / ".locks" / f"work-{reference_id}.lock"
    lock_acquired = False
    try:
        try:
            lock.mkdir()
            lock_acquired = True
        except FileExistsError as error:
            raise MonitoringError("Another process is building this reference") from error
        if destination.exists():
            reference = verify_reference(root, reference_id)
            return ReferenceRun(
                reference_id,
                reference["statistics"]["train_rows_scanned"],
                reference["statistics"]["risk_score"]["sample_rows"],
                destination / "reference.json",
                True,
            )
        statistics = _train_statistics(
            snapshot,
            model,
            config,
            chunksize=chunksize,
            sample_size=effective_sample_size,
        )
        _update_attempt(
            stage,
            "complete",
            finished_at_utc=datetime.now(UTC).isoformat(),
            train_rows_scanned=statistics["train_rows_scanned"],
        )
        reference = {
            "reference_version": REFERENCE_SCHEMA_VERSION,
            "reference_id": reference_id,
            "identity": identity,
            "statistics": statistics,
            "interpretation": {
                "reference_split": "train_only",
                "labels_used_for_statistics": False,
                "risk_score_reference_is_in_sample": True,
                "scores_are_calibrated_probabilities": False,
            },
        }
        reference["content_sha256"] = _sha256_json(reference)
        _write_json(stage / "reference.json", reference)
        published = _publish_bundle(
            root,
            stage,
            object_id=reference_id,
            id_key="reference_id",
            payload_name="reference.json",
            collection="references",
        )
        return ReferenceRun(
            reference_id,
            statistics["train_rows_scanned"],
            statistics["risk_score"]["sample_rows"],
            published / "reference.json",
            False,
        )
    except BaseException as error:
        try:
            _update_attempt(stage, "failed", failure_type=type(error).__name__)
        except (OSError, ValueError, ArtifactIntegrityError):
            pass
        raise
    finally:
        if lock_acquired:
            lock.rmdir()


def _amount_bin_index(value: float, upper_edges: tuple[float, ...]) -> int:
    return bisect.bisect_right(upper_edges, value)


def _score_bin_index(value: float, edges: tuple[float, ...]) -> int:
    return min(max(bisect.bisect_right(edges, value) - 1, 0), len(edges) - 2)


def _read_batch_statistics(
    predictions_path: Path,
    *,
    model: FrozenModel,
    config: MonitoringConfig,
    expected_rows: int,
) -> dict[str, Any]:
    amount_counts = [0] * (len(config.amount_upper_edges) + 1)
    type_counts = dict.fromkeys(TYPE_CATEGORIES, 0)
    score_counts = [0] * (len(config.score_edges) - 1)
    flagged_count = 0
    rows_seen = 0
    try:
        with predictions_path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source, strict=True)
            if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
                raise BatchInputError("Published batch has an incompatible output schema")
            for row in reader:
                rows_seen += 1
                if int(row["row_number"]) != rows_seen:
                    raise BatchInputError(
                        f"Published batch row {rows_seen} has an unstable row number"
                    )
                record_id = row["record_id"]
                if not record_id or not record_id.strip():
                    raise BatchInputError(f"Published batch row {rows_seen} has an empty record_id")
                category = row["type"]
                if category not in type_counts:
                    raise BatchInputError(f"Published batch row {rows_seen} has an unknown type")
                try:
                    amount = float(row["amount"])
                    score = float(row["risk_score"])
                    threshold = float(row["threshold"])
                except (TypeError, ValueError, OverflowError) as error:
                    raise BatchInputError(
                        f"Published batch row {rows_seen} has invalid numeric fields"
                    ) from error
                if (
                    not math.isfinite(amount)
                    or amount < 0
                    or not math.isfinite(score)
                    or not 0 <= score <= 1
                    or threshold != model.threshold
                    or row["model_run_id"] != model.run_id
                    or row["selection_id"] != model.selection_id
                ):
                    raise BatchInputError(
                        f"Published batch row {rows_seen} is incompatible with reference"
                    )
                flagged_text = row["is_flagged"]
                if flagged_text not in {"true", "false"}:
                    raise BatchInputError(f"Published batch row {rows_seen} has invalid is_flagged")
                is_flagged = flagged_text == "true"
                if is_flagged != (score >= model.threshold):
                    raise BatchInputError(
                        f"Published batch row {rows_seen} has inconsistent threshold result"
                    )
                amount_counts[_amount_bin_index(amount, config.amount_upper_edges)] += 1
                type_counts[category] += 1
                score_counts[_score_bin_index(score, config.score_edges)] += 1
                flagged_count += int(is_flagged)
    except csv.Error as error:
        raise BatchInputError("Published predictions CSV is malformed") from error
    if rows_seen != expected_rows or rows_seen == 0:
        raise ArtifactIntegrityError("Batch row count differs from its published manifest")
    return {
        "rows": rows_seen,
        "amount_counts": amount_counts,
        "type_counts": type_counts,
        "risk_score_counts": score_counts,
        "flagged_count": flagged_count,
        "flagged_rate": flagged_count / rows_seen,
    }


def _proportions(counts: list[int], smoothing: float) -> list[float]:
    denominator = sum(counts) + smoothing * len(counts)
    return [(count + smoothing) / denominator for count in counts]


def _psi(reference_counts: list[int], observed_counts: list[int], smoothing: float) -> float:
    if len(reference_counts) != len(observed_counts):
        raise ValueError("PSI distributions must use identical bins")
    reference = _proportions(reference_counts, smoothing)
    observed = _proportions(observed_counts, smoothing)
    return sum(
        (current - baseline) * math.log(current / baseline)
        for baseline, current in zip(reference, observed, strict=True)
    )


def _total_variation(
    reference_counts: dict[str, int],
    observed_counts: dict[str, int],
    categories: tuple[str, ...],
) -> float:
    reference_total = sum(reference_counts.values())
    observed_total = sum(observed_counts.values())
    return 0.5 * sum(
        abs(
            reference_counts[category] / reference_total
            - observed_counts[category] / observed_total
        )
        for category in categories
    )


def _level(value: float, warn: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warning"
    return "ok"


def _monitor_identity(
    batch_id: str,
    batch_manifest: dict[str, Any],
    reference: dict[str, Any],
    config: MonitoringConfig,
) -> dict[str, Any]:
    return {
        "protocol_version": "fraudstream_batch_drift_report_v1",
        "batch_id": batch_id,
        "batch_manifest_sha256": batch_manifest["_manifest_sha256"],
        "batch_predictions_sha256": batch_manifest["files"]["predictions.csv"]["sha256"],
        "reference_id": reference["reference_id"],
        "reference_content_sha256": reference["content_sha256"],
        "selection_id": reference["identity"]["selection_id"],
        "run_id": reference["identity"]["run_id"],
        "model_sha256": reference["identity"]["model_sha256"],
        "feature_config_sha256": reference["identity"]["feature_config_sha256"],
        "monitoring_config_version": config.version,
        "monitoring_config_sha256": config.sha256,
        "code_sha256": _source_code_hashes(),
    }


def _evaluate_drift(
    reference: dict[str, Any],
    observed: dict[str, Any],
    config: MonitoringConfig,
) -> dict[str, Any]:
    ref_stats = reference["statistics"]
    amount_psi = _psi(
        ref_stats["amount"]["counts"], observed["amount_counts"], config.psi_smoothing
    )
    type_tv = _total_variation(
        ref_stats["type"]["counts"], observed["type_counts"], TYPE_CATEGORIES
    )
    score_psi = _psi(
        ref_stats["risk_score"]["counts"],
        observed["risk_score_counts"],
        config.psi_smoothing,
    )
    flag_rate_delta = abs(observed["flagged_rate"] - ref_stats["risk_score"]["flagged_rate"])
    metrics = {
        "amount_psi": {
            "value": amount_psi,
            "level": _level(amount_psi, config.psi_warn, config.psi_alert),
            "reference_counts": ref_stats["amount"]["counts"],
            "observed_counts": observed["amount_counts"],
            "bins": ref_stats["amount"]["bins"],
        },
        "type_total_variation": {
            "value": type_tv,
            "level": _level(
                type_tv,
                config.type_total_variation_warn,
                config.type_total_variation_alert,
            ),
            "reference_counts": ref_stats["type"]["counts"],
            "observed_counts": observed["type_counts"],
            "categories": list(TYPE_CATEGORIES),
        },
        "risk_score_psi": {
            "value": score_psi,
            "level": _level(score_psi, config.psi_warn, config.psi_alert),
            "reference_counts": ref_stats["risk_score"]["counts"],
            "observed_counts": observed["risk_score_counts"],
            "bins": ref_stats["risk_score"]["bins"],
            "reference_source": "in_sample_train_reservoir",
        },
        "flag_rate_delta": {
            "value": flag_rate_delta,
            "level": _level(
                flag_rate_delta,
                config.flag_rate_delta_warn,
                config.flag_rate_delta_alert,
            ),
            "reference_rate": ref_stats["risk_score"]["flagged_rate"],
            "observed_rate": observed["flagged_rate"],
            "reference_flagged_count": ref_stats["risk_score"]["flagged_count"],
            "reference_rows": ref_stats["risk_score"]["sample_rows"],
            "observed_flagged_count": observed["flagged_count"],
            "observed_rows": observed["rows"],
        },
    }
    levels = [metric["level"] for metric in metrics.values()]
    if observed["rows"] < config.minimum_batch_rows:
        status = "insufficient_sample"
    elif "alert" in levels:
        status = "alert"
    elif "warning" in levels:
        status = "warning"
    else:
        status = "ok"
    return {
        "status": status,
        "sample_warning": observed["rows"] < config.minimum_batch_rows,
        "minimum_batch_rows": config.minimum_batch_rows,
        "signals": [name for name, metric in metrics.items() if metric["level"] != "ok"],
        "metrics": metrics,
        "interpretation": (
            "Thresholds are heuristic drift indicators, not statistical tests or proof of "
            "predictive degradation."
        ),
    }


def monitor_batch(
    batch_root: str | Path,
    batch_id: str,
    reference_root: str | Path,
    reference_id: str,
    report_root: str | Path,
    *,
    settings: ServingSettings | None = None,
    config_path: str | Path | None = None,
) -> MonitorRun:
    """Verify and compare one published batch against a train-only reference."""
    trusted_settings = settings or ServingSettings.from_environment()
    model = load_verified_model(trusted_settings)
    reference = verify_reference(reference_root, reference_id)
    config = load_monitoring_config(config_path)
    reference_identity = reference["identity"]
    if reference_identity["monitoring_config_sha256"] != config.sha256:
        raise ArtifactIntegrityError("Reference was built with a different monitoring config")
    if (
        reference_identity["selection_id"] != model.selection_id
        or reference_identity["run_id"] != model.run_id
        or reference_identity["model_sha256"] != model.model_sha256
        or reference_identity["feature_config_sha256"] != model.feature_config.sha256
        or reference_identity["feature_variant"] != model.feature_config.variant
        or reference_identity["split"] != "train"
    ):
        raise ArtifactIntegrityError(
            "Reference is incompatible with the currently verified selection"
        )
    batch_manifest = verify_batch(batch_root, batch_id)
    batch_dir = Path(batch_root).resolve(strict=True) / "batches" / batch_id
    manifest_file_sha = file_sha256(batch_dir / "manifest.json")
    batch_model = batch_manifest.get("model", {})
    batch_identity = batch_manifest.get("identity", {})
    if (
        batch_identity.get("selection_id") != model.selection_id
        or batch_identity.get("selection_sha256") != reference_identity["selection_sha256"]
        or batch_identity.get("model_sha256") != model.model_sha256
        or batch_identity.get("threshold") != model.threshold
        or batch_identity.get("feature_variant") != model.feature_config.variant
        or batch_identity.get("feature_config_sha256") != model.feature_config.sha256
        or batch_model.get("selection_id") != model.selection_id
        or batch_model.get("run_id") != model.run_id
        or batch_model.get("sha256") != model.model_sha256
        or batch_model.get("threshold") != model.threshold
        or batch_manifest.get("features", {}).get("variant") != model.feature_config.variant
        or batch_manifest.get("features", {}).get("config_sha256") != model.feature_config.sha256
    ):
        raise ArtifactIntegrityError("Published batch is incompatible with the frozen model")
    batch_manifest = {**batch_manifest, "_manifest_sha256": manifest_file_sha}
    identity = _monitor_identity(batch_id, batch_manifest, reference, config)
    monitor_id = _identity_id(identity)
    root = _ensure_store_root(report_root, "reports")
    destination = root / "reports" / monitor_id
    if destination.exists():
        report = verify_monitor_report(root, monitor_id)
        if canonical_json(report["identity"]) != canonical_json(identity):
            raise ArtifactIntegrityError("Existing report uses different monitoring inputs")
        return MonitorRun(
            monitor_id,
            batch_id,
            report["batch"]["rows_monitored"],
            report["assessment"]["status"],
            destination / "report.json",
            True,
        )

    execution_id = uuid.uuid4().hex
    stage = root / ".staging" / f"{monitor_id}-{execution_id}"
    stage.mkdir(mode=0o700)
    _write_json(
        stage / "attempt.json",
        {
            "attempt_version": 1,
            "monitor_id": monitor_id,
            "execution_id": execution_id,
            "started_at_utc": datetime.now(UTC).isoformat(),
            "status": "running",
        },
    )
    lock = root / ".locks" / f"work-{monitor_id}.lock"
    lock_acquired = False
    try:
        try:
            lock.mkdir()
            lock_acquired = True
        except FileExistsError as error:
            raise MonitoringError("Another process is monitoring this batch") from error
        predictions_path = batch_dir / "predictions.csv"
        observed = _read_batch_statistics(
            predictions_path,
            model=model,
            config=config,
            expected_rows=batch_manifest["rows_scored"],
        )
        assessment = _evaluate_drift(reference, observed, config)
        _update_attempt(
            stage,
            "complete",
            finished_at_utc=datetime.now(UTC).isoformat(),
            rows_monitored=observed["rows"],
        )
        report = {
            "report_version": REPORT_SCHEMA_VERSION,
            "monitor_id": monitor_id,
            "identity": identity,
            "reference": {
                "reference_id": reference_id,
                "content_sha256": reference["content_sha256"],
                "split": "train",
            },
            "batch": {
                "batch_id": batch_id,
                "manifest_sha256": manifest_file_sha,
                "input_sha256": batch_manifest["identity"]["input_sha256"],
                "predictions_sha256": batch_manifest["files"]["predictions.csv"]["sha256"],
                "rows_monitored": observed["rows"],
            },
            "model": {
                "selection_id": model.selection_id,
                "run_id": model.run_id,
                "model_sha256": model.model_sha256,
                "threshold": model.threshold,
                "scores_are_calibrated_probabilities": False,
            },
            "monitoring_config": {
                "version": config.version,
                "sha256": config.sha256,
            },
            "assessment": assessment,
        }
        report["content_sha256"] = _sha256_json(report)
        _write_json(stage / "report.json", report)
        _publish_bundle(
            root,
            stage,
            object_id=monitor_id,
            id_key="monitor_id",
            payload_name="report.json",
            collection="reports",
        )
        return MonitorRun(
            monitor_id,
            batch_id,
            observed["rows"],
            assessment["status"],
            root / "reports" / monitor_id / "report.json",
            False,
        )
    except BaseException as error:
        try:
            _update_attempt(stage, "failed", failure_type=type(error).__name__)
        except (OSError, ValueError, ArtifactIntegrityError):
            pass
        raise
    finally:
        if lock_acquired:
            lock.rmdir()


def _audit_store(
    root_path: str | Path, collection: str, payload_name: str, id_key: str
) -> dict[str, Any]:
    root = Path(root_path)
    if root.is_symlink():
        raise ArtifactIntegrityError("Monitoring store root must not be a symlink")
    root = root.resolve(strict=True)
    collection_path = root / collection
    staging_path = root / ".staging"
    locks_path = root / ".locks"
    for path in (collection_path, staging_path, locks_path):
        if path.is_symlink() or not path.is_dir():
            raise ArtifactIntegrityError("Monitoring store structure is invalid")
    published: list[dict[str, Any]] = []
    invalid: list[str] = []
    for path in sorted(collection_path.iterdir()):
        if path.is_symlink() or not path.is_dir():
            invalid.append(path.name)
            continue
        try:
            payload = _verify_bundle_directory(
                path,
                expected_id=path.name,
                id_key=id_key,
                payload_name=payload_name,
            )
            published.append({id_key: path.name, "content_sha256": payload["content_sha256"]})
        except (ArtifactIntegrityError, OSError, ValueError):
            invalid.append(path.name)
    attempts: list[dict[str, str]] = []
    for path in sorted(staging_path.iterdir()):
        if path.is_symlink() or not path.is_dir():
            attempts.append({"name": path.name, "status": "invalid"})
            continue
        try:
            attempt = _read_json(path / "attempt.json")
            attempts.append({"name": path.name, "status": str(attempt.get("status", "unknown"))})
        except ArtifactIntegrityError:
            attempts.append({"name": path.name, "status": "unreadable"})
    return {
        "published": published,
        "invalid_published": invalid,
        "staging_attempts": attempts,
        "publication_locks": sorted(item.name for item in locks_path.iterdir()),
    }


def audit_references(reference_root: str | Path) -> dict[str, Any]:
    return _audit_store(reference_root, "references", "reference.json", "reference_id")


def audit_monitor_reports(report_root: str | Path) -> dict[str, Any]:
    return _audit_store(report_root, "reports", "report.json", "monitor_id")
