"""Chunked, immutable batch scoring over strict synthetic or operational CSV inputs."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fraudstream_ml.experiment_store import ArtifactIntegrityError, canonical_json, file_sha256
from fraudstream_ml.serving import (
    PROJECT_ROOT,
    FrozenModel,
    ServingSettings,
    load_verified_model,
    score_transactions,
    validate_transaction_amount,
    validate_transaction_type,
)

BATCH_PROTOCOL_VERSION = "fraudstream_batch_scoring_v1"
INPUT_COLUMNS = ("record_id", "type", "amount")
OUTPUT_COLUMNS = (
    "row_number",
    "record_id",
    "type",
    "amount",
    "risk_score",
    "threshold",
    "is_flagged",
    "model_run_id",
    "selection_id",
)
CODE_PATHS = (
    "src/fraudstream_ml/batch_scoring.py",
    "src/fraudstream_ml/serving.py",
    "src/fraudstream_ml/features.py",
)


class BatchScoringError(RuntimeError):
    """A batch could not be safely validated, published, or verified."""


class BatchInputError(BatchScoringError):
    """The input CSV does not follow the strict scoring contract."""


@dataclass(frozen=True)
class BatchRun:
    batch_id: str
    execution_id: str
    rows_scored: int
    output_path: Path
    output_sha256: str
    reused: bool


def _sha256_file(path: Path) -> str:
    return file_sha256(path)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as destination:
        os.chmod(temporary, 0o600)
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        ).encode("utf-8")
        + b"\n"
    )
    _write_bytes(path, payload)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactIntegrityError("Batch metadata is missing or invalid") from error
    if not isinstance(value, dict):
        raise ArtifactIntegrityError("Batch metadata must be a JSON object")
    return value


def _ensure_output_root(output_root: str | Path) -> Path:
    requested_root = Path(output_root)
    requested_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if requested_root.is_symlink():
        raise ArtifactIntegrityError("Batch output root must not be a symlink")
    root = requested_root.resolve(strict=True)
    for name in (".staging", ".locks", "batches"):
        child = root / name
        if child.is_symlink():
            raise ArtifactIntegrityError(f"Batch {name} directory must not be a symlink")
        child.mkdir(mode=0o700, exist_ok=True)
    return root


def _attempt_update(stage: Path, status: str, **extra: Any) -> None:
    attempt = _read_json(stage / "attempt.json")
    attempt.update(status=status, **extra)
    _write_json(stage / "attempt.json", attempt)


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": _sha256_file(path), "size_bytes": path.stat().st_size}


def _batch_identity(
    input_sha256: str,
    model: FrozenModel,
    selection_sha256: str,
) -> dict[str, Any]:
    return {
        "protocol_version": BATCH_PROTOCOL_VERSION,
        "input_sha256": input_sha256,
        "model_sha256": model.model_sha256,
        "selection_id": model.selection_id,
        "selection_sha256": selection_sha256,
        "run_id": model.run_id,
        "experiment_id": model.experiment_id,
        "threshold": model.threshold,
        "feature_variant": model.feature_config.variant,
        "feature_config_sha256": model.feature_config.sha256,
        "input_columns": list(INPUT_COLUMNS),
        "output_columns": list(OUTPUT_COLUMNS),
        "code_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in CODE_PATHS},
    }


def _expected_batch_id(identity: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(identity)).hexdigest()


def verify_batch(output_root: str | Path, batch_id: str) -> dict[str, Any]:
    """Verify a published batch's path, identity, manifest, attempt, and output hashes."""
    if len(batch_id) != 64 or any(char not in "0123456789abcdef" for char in batch_id):
        raise ValueError("batch_id must be a 64-character lowercase SHA-256")
    requested_root = Path(output_root)
    if requested_root.is_symlink():
        raise ArtifactIntegrityError("Batch output root must not be a symlink")
    root = requested_root.resolve(strict=True)
    batch_path = root / "batches" / batch_id
    if batch_path.is_symlink() or not batch_path.is_dir():
        raise ArtifactIntegrityError("Published batch does not exist")
    manifest_path = batch_path / "manifest.json"
    sidecar_path = batch_path / "manifest.json.sha256"
    if manifest_path.is_symlink() or sidecar_path.is_symlink():
        raise ArtifactIntegrityError("Batch manifest files must not be symlinks")
    manifest_bytes = manifest_path.read_bytes()
    sidecar = sidecar_path.read_text(encoding="ascii").strip()
    actual_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if len(sidecar) != 64 or sidecar != actual_manifest_sha:
        raise ArtifactIntegrityError("Batch manifest SHA-256 verification failed")
    manifest = _read_json(manifest_path)
    identity = manifest.get("identity")
    try:
        identity_matches = isinstance(identity, dict) and _expected_batch_id(identity) == batch_id
    except (TypeError, ValueError):
        identity_matches = False
    if (
        manifest.get("manifest_version") != 1
        or manifest.get("batch_id") != batch_id
        or not identity_matches
    ):
        raise ArtifactIntegrityError("Batch identity does not match its manifest")
    expected_files = {"attempt.json", "predictions.csv"}
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != expected_files:
        raise ArtifactIntegrityError("Batch manifest has an unexpected file inventory")
    for name in sorted(expected_files):
        path = batch_path / name
        record = files[name]
        if not isinstance(record, dict):
            raise ArtifactIntegrityError("Batch file record is invalid")
        if (
            not path.is_file()
            or path.is_symlink()
            or _sha256_file(path) != record.get("sha256")
            or path.stat().st_size != record.get("size_bytes")
        ):
            raise ArtifactIntegrityError("A published batch file failed integrity verification")
    attempt = _read_json(batch_path / "attempt.json")
    if attempt.get("status") != "complete" or attempt.get("batch_id") != batch_id:
        raise ArtifactIntegrityError("Published batch attempt is not complete")
    rows_scored = manifest.get("rows_scored")
    if type(rows_scored) is not int or rows_scored < 1:
        raise ArtifactIntegrityError("Published batch must contain at least one scored row")
    return manifest


def _existing_batch(
    root: Path,
    batch_id: str,
    identity: dict[str, Any],
) -> BatchRun | None:
    final_path = root / "batches" / batch_id
    if not final_path.exists():
        return None
    manifest = verify_batch(root, batch_id)
    if canonical_json(manifest["identity"]) != canonical_json(identity):
        raise ArtifactIntegrityError("Existing batch has a different reproducibility identity")
    return BatchRun(
        batch_id=batch_id,
        execution_id=manifest["execution_id"],
        rows_scored=manifest["rows_scored"],
        output_path=final_path / "predictions.csv",
        output_sha256=manifest["files"]["predictions.csv"]["sha256"],
        reused=True,
    )


def _amount_from_csv(raw: str) -> float:
    try:
        value = float(raw)
        return validate_transaction_amount(value)
    except (ValueError, OverflowError) as error:
        raise BatchInputError("CSV contains an invalid amount") from error


def _score_csv(
    input_path: Path,
    output_path: Path,
    stage: Path,
    model: FrozenModel,
    *,
    chunksize: int,
) -> int:
    rows_scored = 0
    buffer: list[tuple[int, str, str, float]] = []
    record_db = sqlite3.connect(stage / "record_ids.sqlite")
    os.chmod(stage / "record_ids.sqlite", 0o600)
    record_db.execute("CREATE TABLE seen (record_id TEXT PRIMARY KEY)")
    try:
        with (
            input_path.open("r", encoding="utf-8-sig", newline="") as source,
            output_path.open("x", encoding="utf-8", newline="") as destination,
        ):
            os.chmod(output_path, 0o600)
            reader = csv.reader(source, strict=True)
            try:
                header = next(reader)
            except StopIteration as error:
                raise BatchInputError("Input CSV is empty") from error
            if tuple(header) != INPUT_COLUMNS:
                raise BatchInputError("Input CSV header must be exactly record_id,type,amount")
            writer = csv.DictWriter(destination, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()

            def write_buffer() -> None:
                nonlocal rows_scored
                scored = score_transactions(
                    [(transaction_type, amount) for _, _, transaction_type, amount in buffer],
                    model,
                )
                for (row_number, record_id, transaction_type, amount), risk in zip(
                    buffer, scored, strict=True
                ):
                    writer.writerow(
                        {
                            "row_number": row_number,
                            "record_id": record_id,
                            "type": transaction_type,
                            "amount": format(amount, ".17g"),
                            "risk_score": format(risk.risk_score, ".17g"),
                            "threshold": format(risk.threshold, ".17g"),
                            "is_flagged": str(risk.is_flagged).lower(),
                            "model_run_id": risk.model_run_id,
                            "selection_id": model.selection_id,
                        }
                    )
                rows_scored += len(buffer)
                buffer.clear()

            for row_number, row in enumerate(reader, start=1):
                if len(row) != len(INPUT_COLUMNS):
                    raise BatchInputError(f"CSV row {row_number} has an invalid number of columns")
                record_id, transaction_type_raw, amount_raw = row
                if not record_id or not record_id.strip():
                    raise BatchInputError(f"CSV row {row_number} has an empty record_id")
                try:
                    record_db.execute("INSERT INTO seen(record_id) VALUES (?)", (record_id,))
                except sqlite3.IntegrityError as error:
                    raise BatchInputError(f"Duplicate record_id at CSV row {row_number}") from error
                try:
                    transaction_type = validate_transaction_type(transaction_type_raw)
                except ValueError as error:
                    raise BatchInputError(
                        f"CSV row {row_number} has an unknown transaction type"
                    ) from error
                amount = _amount_from_csv(amount_raw)
                buffer.append((row_number, record_id, transaction_type, amount))
                if len(buffer) == chunksize:
                    write_buffer()

            if buffer:
                write_buffer()
            if rows_scored == 0:
                raise BatchInputError("Input CSV has a header but no transactions")
            destination.flush()
            os.fsync(destination.fileno())
    except csv.Error as error:
        raise BatchInputError("Input CSV is malformed") from error
    finally:
        record_db.close()
    (stage / "record_ids.sqlite").unlink(missing_ok=True)
    _fsync_directory(stage)
    return rows_scored


def run_batch(
    input_csv: str | Path,
    output_root: str | Path,
    *,
    chunksize: int = 10_000,
    settings: ServingSettings | None = None,
) -> BatchRun:
    """Score one strict CSV in bounded chunks and publish it as an immutable batch."""
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer")
    input_path = Path(input_csv)
    if not input_path.is_file() or input_path.is_symlink():
        raise BatchInputError("Input CSV must be an existing regular file")
    input_path = input_path.resolve(strict=True)
    model = load_verified_model(settings or ServingSettings.from_environment())
    trusted_settings = settings or ServingSettings.from_environment()
    if model.selection_id != trusted_settings.selection_id:
        raise ArtifactIntegrityError("Loaded model does not match the trusted selection")
    selection_path = trusted_settings.selection_root / model.selection_id / "selection.json"
    selection_sha256 = _sha256_file(selection_path)
    input_sha256 = _sha256_file(input_path)
    identity = _batch_identity(input_sha256, model, selection_sha256)
    batch_id = _expected_batch_id(identity)
    root = _ensure_output_root(output_root)

    existing = _existing_batch(root, batch_id, identity)
    if existing is not None:
        return existing

    execution_id = uuid.uuid4().hex
    stage = root / ".staging" / f"{batch_id}-{execution_id}"
    stage.mkdir(mode=0o700)
    started_at = datetime.now(UTC).isoformat()
    _write_json(
        stage / "attempt.json",
        {
            "attempt_version": 1,
            "batch_id": batch_id,
            "execution_id": execution_id,
            "status": "running",
            "started_at_utc": started_at,
        },
    )
    lock = root / ".locks" / f"{batch_id}.lock"
    lock_acquired = False
    try:
        try:
            lock.mkdir()
            lock_acquired = True
        except FileExistsError as error:
            raise BatchScoringError("Another execution is processing this batch") from error

        predictions_path = stage / "predictions.csv"
        rows_scored = _score_csv(input_path, predictions_path, stage, model, chunksize=chunksize)
        if _sha256_file(input_path) != input_sha256:
            raise BatchInputError("Input CSV changed while scoring")
        _attempt_update(
            stage,
            "complete",
            finished_at_utc=datetime.now(UTC).isoformat(),
            rows_scored=rows_scored,
        )
        manifest = {
            "manifest_version": 1,
            "batch_id": batch_id,
            "execution_id": execution_id,
            "identity": identity,
            "rows_scored": rows_scored,
            "input": {"sha256": input_sha256, "columns": list(INPUT_COLUMNS)},
            "model": {
                "selection_id": model.selection_id,
                "run_id": model.run_id,
                "experiment_id": model.experiment_id,
                "sha256": model.model_sha256,
                "threshold": model.threshold,
                "calibrated_probability": False,
            },
            "features": {
                "variant": model.feature_config.variant,
                "config_sha256": model.feature_config.sha256,
                "columns": list(model.feature_config.output_columns),
            },
            "execution": {
                "chunksize": chunksize,
                "python_version": platform.python_version(),
                "dependency_versions": {
                    package: importlib.metadata.version(package)
                    for package in ("numpy", "pandas", "scikit-learn", "scipy")
                },
                "started_at_utc": started_at,
                "finished_at_utc": datetime.now(UTC).isoformat(),
            },
            "files": {
                "attempt.json": _file_record(stage / "attempt.json"),
                "predictions.csv": _file_record(predictions_path),
            },
        }
        _write_json(stage / "manifest.json", manifest)
        manifest_sha256 = _sha256_file(stage / "manifest.json")
        _write_bytes(stage / "manifest.json.sha256", f"{manifest_sha256}\n".encode("ascii"))
        _fsync_directory(stage)

        # Verify staged contents with the same path-independent checks used by readers.
        _verify_batch_directory(stage, batch_id)
        existing = _existing_batch(root, batch_id, identity)
        if existing is not None:
            _attempt_update(
                stage, "duplicate_reused", finished_at_utc=datetime.now(UTC).isoformat()
            )
            return existing
        final_path = root / "batches" / batch_id
        os.rename(stage, final_path)
        _fsync_directory(final_path.parent)
        verified = verify_batch(root, batch_id)
        return BatchRun(
            batch_id=batch_id,
            execution_id=execution_id,
            rows_scored=rows_scored,
            output_path=root / "batches" / batch_id / "predictions.csv",
            output_sha256=verified["files"]["predictions.csv"]["sha256"],
            reused=False,
        )
    except BaseException as error:
        try:
            _attempt_update(stage, "failed", failure_type=type(error).__name__)
        except (OSError, ValueError, ArtifactIntegrityError):
            pass
        raise
    finally:
        if lock_acquired:
            lock.rmdir()


def _verify_batch_directory(batch_path: Path, expected_batch_id: str) -> dict[str, Any]:
    """Verify a staging directory before its atomic rename into batches/."""
    manifest_path = batch_path / "manifest.json"
    sidecar_path = batch_path / "manifest.json.sha256"
    if manifest_path.is_symlink() or sidecar_path.is_symlink():
        raise ArtifactIntegrityError("Staged manifest files must not be symlinks")
    manifest_bytes = manifest_path.read_bytes()
    sidecar = sidecar_path.read_text(encoding="ascii").strip()
    if len(sidecar) != 64 or hashlib.sha256(manifest_bytes).hexdigest() != sidecar:
        raise ArtifactIntegrityError("Staged batch manifest SHA-256 verification failed")
    manifest = _read_json(batch_path / "manifest.json")
    identity = manifest.get("identity")
    try:
        identity_matches = (
            isinstance(identity, dict) and _expected_batch_id(identity) == expected_batch_id
        )
    except (TypeError, ValueError):
        identity_matches = False
    if manifest.get("batch_id") != expected_batch_id or not identity_matches:
        raise ArtifactIntegrityError("Staged batch identity does not match")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"attempt.json", "predictions.csv"}:
        raise ArtifactIntegrityError("Staged batch file inventory is invalid")
    for name, record in files.items():
        if not isinstance(record, dict):
            raise ArtifactIntegrityError("Staged batch file record is invalid")
        path = batch_path / name
        if (
            path.is_symlink()
            or not path.is_file()
            or _sha256_file(path) != record.get("sha256")
            or path.stat().st_size != record.get("size_bytes")
        ):
            raise ArtifactIntegrityError("Staged batch file failed integrity verification")
    attempt = _read_json(batch_path / "attempt.json")
    if attempt.get("status") != "complete" or attempt.get("batch_id") != expected_batch_id:
        raise ArtifactIntegrityError("Staged batch attempt is incomplete")
    return manifest


def audit_batch_root(output_root: str | Path) -> dict[str, Any]:
    """List verified publications and identifiable incomplete attempts without cleanup."""
    requested_root = Path(output_root)
    if requested_root.is_symlink():
        raise ArtifactIntegrityError("Batch output root must not be a symlink")
    root = requested_root.resolve(strict=True)
    batches_path = root / "batches"
    staging_path = root / ".staging"
    locks_path = root / ".locks"
    for path in (batches_path, staging_path, locks_path):
        if path.is_symlink() or not path.is_dir():
            raise ArtifactIntegrityError("Batch output structure is invalid")
    published: list[dict[str, Any]] = []
    invalid: list[str] = []
    for path in sorted(batches_path.iterdir()):
        if path.is_symlink() or not path.is_dir():
            invalid.append(path.name)
            continue
        try:
            manifest = verify_batch(root, path.name)
            published.append({"batch_id": path.name, "rows_scored": manifest["rows_scored"]})
        except (ArtifactIntegrityError, OSError, ValueError):
            invalid.append(path.name)
    attempts: list[dict[str, Any]] = []
    for path in sorted(staging_path.iterdir()):
        if path.is_symlink() or not path.is_dir():
            attempts.append({"name": path.name, "status": "invalid"})
            continue
        try:
            attempt = _read_json(path / "attempt.json")
            attempts.append({"name": path.name, "status": attempt.get("status", "unknown")})
        except ArtifactIntegrityError:
            attempts.append({"name": path.name, "status": "unreadable"})
    return {
        "published": published,
        "invalid_published": invalid,
        "staging_attempts": attempts,
        "publication_locks": sorted(path.name for path in locks_path.iterdir()),
    }
