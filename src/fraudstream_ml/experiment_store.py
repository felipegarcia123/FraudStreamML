"""Immutable, verifiable storage for experiment execution bundles."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class ArtifactIntegrityError(RuntimeError):
    """A published experiment bundle failed verification."""


class PublicationConflict(RuntimeError):
    """Publication could not proceed without risking a concurrent overwrite."""


REPRODUCIBILITY_FILES = (
    "src/fraudstream_ml/configs/experiments_v1.toml",
    "src/fraudstream_ml/configs/features_v1.toml",
    "src/fraudstream_ml/experiments.py",
    "src/fraudstream_ml/features.py",
    "src/fraudstream_ml/experiment_metrics.py",
    "src/fraudstream_ml/snapshots.py",
    "src/fraudstream_ml/experiment_store.py",
    "uv.lock",
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(repo_root: str | Path) -> dict[str, Any]:
    """Return path-free Git provenance; dirty content is represented only by a digest."""
    root = Path(repo_root)

    def git_bytes(*args: str) -> bytes:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return result.stdout

    try:
        commit = git_bytes("rev-parse", "HEAD").decode("ascii").strip()
        status = git_bytes("status", "--porcelain=v1", "-z", "--untracked-files=all")
        dirty = bool(status)
        dirty_digest = hashlib.sha256()
        if dirty:
            dirty_digest.update(git_bytes("diff", "HEAD", "--binary"))
            untracked = git_bytes("ls-files", "--others", "--exclude-standard", "-z")
            for raw_name in sorted(filter(None, untracked.split(b"\0"))):
                relative = Path(os.fsdecode(raw_name))
                file_path = root / relative
                dirty_digest.update(raw_name)
                if file_path.is_file():
                    dirty_digest.update(file_path.read_bytes())
                elif file_path.is_dir():
                    for child in sorted(file_path.rglob("*")):
                        if child.is_file():
                            dirty_digest.update(child.relative_to(root).as_posix().encode())
                            dirty_digest.update(child.read_bytes())
        return {
            "available": True,
            "commit": commit,
            "dirty": dirty,
            "dirty_sha256": dirty_digest.hexdigest() if dirty else None,
            "status": "dirty" if dirty else "clean",
            "reproducible_clean": not dirty,
        }
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError):
        return {
            "available": False,
            "commit": None,
            "dirty": None,
            "dirty_sha256": None,
            "status": "unavailable",
            "reproducible_clean": False,
        }


def build_experiment_identity(
    identity_inputs: dict[str, Any],
    *,
    repo_root: str | Path,
    source_paths: tuple[str, ...] = REPRODUCIBILITY_FILES,
) -> tuple[str, dict[str, Any]]:
    """Hash the experiment inputs and exact source/lock bytes into a full SHA-256 ID."""
    root = Path(repo_root)
    source_hashes: dict[str, str] = {}
    for relative_name in source_paths:
        source = root / relative_name
        if not source.is_file():
            raise ArtifactIntegrityError(
                f"Required reproducibility input is missing: {relative_name}"
            )
        source_hashes[relative_name] = file_sha256(source)
    git = git_provenance(root)
    fingerprint = {
        "identity_schema": "fraudstream_experiment_identity_v2",
        "source_sha256": source_hashes,
        "git": git,
        "inputs": identity_inputs,
        "runtime": {
            "system": platform.system(),
            "machine": platform.machine(),
        },
    }
    experiment_id = sha256_bytes(canonical_json(fingerprint))
    return experiment_id, {"experiment_id": experiment_id, "fingerprint": fingerprint}


def new_run_id() -> str:
    """Create a path-safe, unique identifier for one execution attempt."""
    return uuid.uuid4().hex


def verify_published_run(artifact_root: str | Path, run_id: str) -> dict[str, Any]:
    if len(run_id) != 32 or any(character not in "0123456789abcdef" for character in run_id):
        raise ValueError("run_id must be a 32-character lowercase UUID hex value")
    return verify_bundle(Path(artifact_root) / "runs" / run_id)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    _write_bytes(
        path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    )


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("wb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _directory_lock(lock_path: Path):
    try:
        lock_path.mkdir()
    except FileExistsError as error:
        raise PublicationConflict(f"Publication lock already exists: {lock_path.name}") from error
    try:
        yield
    finally:
        try:
            lock_path.rmdir()
        except FileNotFoundError:
            pass


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}


def begin_staging(
    artifact_root: str | Path,
    *,
    run_id: str,
    experiment_id: str,
    reproduction: dict[str, Any],
) -> Path:
    """Create a uniquely named, discoverable record before training starts."""
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    staging_root = root / ".staging"
    if staging_root.is_symlink():
        raise ArtifactIntegrityError("The .staging directory must not be a symlink")
    staging_root.mkdir(parents=True, exist_ok=True)
    _fsync_directory(root)
    _fsync_directory(staging_root)
    stage = Path(tempfile.mkdtemp(prefix=f"{run_id}-", dir=staging_root))
    now = datetime.now(UTC).isoformat()
    reproduction["run_id"] = run_id
    reproduction["experiment_id"] = experiment_id
    reproduction["reproducible_clean"] = reproduction["fingerprint"]["git"]["reproducible_clean"]
    _write_json(stage / "reproduction.json", reproduction)
    _write_json(
        stage / "attempt.json",
        {
            "attempt_version": 1,
            "run_id": run_id,
            "experiment_id": experiment_id,
            "status": "running",
            "started_at_utc": now,
        },
    )
    _fsync_directory(stage)
    return stage


def mark_staging_failed(staging_path: str | Path, error: BaseException) -> None:
    """Record a handled failure without publishing or deleting the attempt."""
    stage = Path(staging_path)
    attempt_path = stage / "attempt.json"
    if not stage.is_dir() or not attempt_path.is_file():
        return
    try:
        attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
        attempt["status"] = "failed"
        attempt["failure_type"] = type(error).__name__
        attempt["finished_at_utc"] = datetime.now(UTC).isoformat()
        _write_json(attempt_path, attempt)
        _fsync_directory(stage)
    except (OSError, ValueError, TypeError):
        # Leave the partial staging files discoverable even if status recording fails.
        return


def verify_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Validate the report, reproduction metadata, and every file hash in a bundle."""
    bundle = Path(bundle_path)
    manifest_path = bundle / "manifest.json"
    if bundle.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
        raise ArtifactIntegrityError(f"Missing bundle manifest: {bundle}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ArtifactIntegrityError("Experiment manifest must be a JSON object")
    if manifest.get("manifest_version") != 1:
        raise ArtifactIntegrityError("Unsupported experiment manifest version")
    expected_files = {"model.pkl", "report.json", "reproduction.json", "attempt.json"}
    file_records = manifest.get("files")
    if not isinstance(file_records, dict) or set(file_records) != expected_files:
        raise ArtifactIntegrityError(
            "Manifest file list is incomplete or contains unexpected paths"
        )
    if {path.name for path in bundle.iterdir()} != expected_files | {"manifest.json"}:
        raise ArtifactIntegrityError("Published bundle contains missing or unexpected files")
    for name, record in file_records.items():
        if not isinstance(record, dict):
            raise ArtifactIntegrityError(f"Invalid manifest record for {name}")
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ArtifactIntegrityError(f"Missing bundle file: {name}")
        if path.stat().st_size != record.get("size_bytes") or file_sha256(path) != record.get(
            "sha256"
        ):
            raise ArtifactIntegrityError(f"Bundle file hash mismatch: {name}")

    report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    reproduction = json.loads((bundle / "reproduction.json").read_text(encoding="utf-8"))
    attempt = json.loads((bundle / "attempt.json").read_text(encoding="utf-8"))
    if not all(isinstance(item, dict) for item in (report, reproduction, attempt)):
        raise ArtifactIntegrityError("Bundle metadata files must contain JSON objects")
    run_id = manifest.get("run_id")
    experiment_id = manifest.get("experiment_id")
    if len(str(run_id)) != 32 or any(c not in "0123456789abcdef" for c in str(run_id)):
        raise ArtifactIntegrityError("Manifest run_id is not a path-safe UUID hex value")
    if bundle.parent.name == "runs" and bundle.name != run_id:
        raise ArtifactIntegrityError("Published directory name does not match manifest run_id")
    if (
        report.get("run_id") != run_id
        or reproduction.get("run_id") != run_id
        or attempt.get("run_id") != run_id
    ):
        raise ArtifactIntegrityError("Run ID mismatch between bundle files")
    if (
        report.get("experiment_id") != experiment_id
        or attempt.get("experiment_id") != experiment_id
    ):
        raise ArtifactIntegrityError("Experiment ID mismatch between report and manifest")
    if attempt.get("status") != "completed":
        raise ArtifactIntegrityError("Published attempt is not marked completed")
    if reproduction.get("experiment_id") != experiment_id:
        raise ArtifactIntegrityError(
            "Experiment ID mismatch between reproduction data and manifest"
        )
    fingerprint = reproduction.get("fingerprint")
    if not isinstance(fingerprint, dict):
        raise ArtifactIntegrityError("Reproduction metadata lacks its fingerprint object")
    fingerprint_git = fingerprint.get("git")
    if not isinstance(fingerprint_git, dict):
        raise ArtifactIntegrityError("Reproduction fingerprint lacks Git provenance")
    if sha256_bytes(canonical_json(fingerprint)) != experiment_id:
        raise ArtifactIntegrityError("Reproduction fingerprint does not match experiment_id")
    try:
        report_git = report["reproducibility"]["git"]
        is_clean = bool(report["reproducibility"]["reproducible_clean"])
        mode = report["selection"]["mode"]
        training_split = report["training"]["split"]
        validation_split = report["validation"]["split"]
        reported_snapshot = report["snapshot"]["snapshot_id"]
        fingerprint_inputs = fingerprint["inputs"]
        fingerprint_snapshot = fingerprint_inputs["snapshot"]["snapshot_id"]
        fingerprint_feature_hash = fingerprint_inputs["features"]["config_sha256"]
        validation_complete = report["validation"]["complete"]
    except (KeyError, TypeError) as error:
        raise ArtifactIntegrityError(
            "Report or fingerprint is missing required provenance fields"
        ) from error
    if report_git != fingerprint_git or is_clean != fingerprint_git["reproducible_clean"]:
        raise ArtifactIntegrityError("Git provenance differs between report and fingerprint")
    if training_split != "train" or validation_split != "validation":
        raise ArtifactIntegrityError(
            "Published report uses an invalid training or validation split"
        )
    if reported_snapshot != fingerprint_snapshot:
        raise ArtifactIntegrityError("Snapshot identity differs between report and fingerprint")
    if mode not in {"pilot_train", "full_train"}:
        raise ArtifactIntegrityError("Report contains an unsupported experiment mode")
    if report["configuration"]["feature_config_sha256"] != fingerprint_feature_hash:
        raise ArtifactIntegrityError("Feature configuration hash differs from fingerprint")
    expected_eligibility = mode == "full_train" and is_clean and validation_complete
    if report["selection"].get("official_comparison_eligible") is not expected_eligibility:
        raise ArtifactIntegrityError("Official eligibility does not match mode and Git cleanliness")
    if report.get("artifacts", {}).get("model_sha256") != file_records["model.pkl"]["sha256"]:
        raise ArtifactIntegrityError("Model digest in report does not match manifest")
    if (
        report.get("artifacts", {}).get("reproduction_sha256")
        != file_records["reproduction.json"]["sha256"]
    ):
        raise ArtifactIntegrityError("Reproduction digest in report does not match manifest")
    return {"manifest": manifest, "report": report, "reproduction": reproduction}


def publish_bundle(
    artifact_root: str | Path,
    *,
    run_id: str,
    experiment_id: str,
    model_payload: bytes,
    report: dict[str, Any],
    reproduction: dict[str, Any],
    staging_path: str | Path | None = None,
) -> Path:
    """Stage, validate, then atomically publish a complete immutable run directory."""
    if len(run_id) != 32 or any(character not in "0123456789abcdef" for character in run_id):
        raise ValueError("run_id must be a 32-character lowercase UUID hex value")
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    staging_root = root / ".staging"
    runs_root = root / "runs"
    if staging_root.is_symlink() or runs_root.is_symlink():
        raise ArtifactIntegrityError("Artifact store directories must not be symlinks")
    staging_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)
    _fsync_directory(root)
    _fsync_directory(staging_root)
    _fsync_directory(runs_root)
    staging_input = (
        Path(staging_path)
        if staging_path is not None
        else begin_staging(
            root,
            run_id=run_id,
            experiment_id=experiment_id,
            reproduction=reproduction,
        )
    )
    if staging_input.is_symlink():
        raise ArtifactIntegrityError("Staging directory must not be a symlink")
    try:
        staging = staging_input.resolve(strict=True)
        resolved_staging_root = staging_root.resolve(strict=True)
    except OSError as error:
        raise ArtifactIntegrityError("Staging directory or root does not exist") from error
    if (
        not staging.is_dir()
        or resolved_staging_root.parent != root
        or staging.parent != resolved_staging_root
    ):
        raise ArtifactIntegrityError("Staging directory must be an existing child of .staging")

    _write_bytes(staging / "model.pkl", model_payload)
    reproduction_path = staging / "reproduction.json"
    if not reproduction_path.is_file():
        _write_json(reproduction_path, reproduction)
    report.setdefault("artifacts", {})
    report["artifacts"].update(
        {
            "model_file": "model.pkl",
            "model_sha256": file_sha256(staging / "model.pkl"),
            "reproduction_file": "reproduction.json",
            "reproduction_sha256": file_sha256(staging / "reproduction.json"),
            "attempt_file": "attempt.json",
            "manifest_file": "manifest.json",
        }
    )
    _write_json(staging / "report.json", report)
    attempt_path = staging / "attempt.json"
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["status"] = "completed"
    attempt["finished_at_utc"] = datetime.now(UTC).isoformat()
    _write_json(attempt_path, attempt)
    manifest = {
        "manifest_version": 1,
        "run_id": run_id,
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "files": {
            name: _file_record(staging / name)
            for name in ("model.pkl", "report.json", "reproduction.json", "attempt.json")
        },
    }
    _write_json(staging / "manifest.json", manifest)
    _fsync_directory(staging)
    verify_bundle(staging)

    destination = runs_root / run_id
    with _directory_lock(root / ".publish.lock"):
        if destination.exists():
            raise PublicationConflict(f"Run already published; refusing overwrite: {run_id}")
        staging.rename(destination)
        _fsync_directory(staging_root)
        _fsync_directory(runs_root)
    return destination


def list_incomplete_staging(artifact_root: str | Path) -> list[str]:
    """List incomplete or unpublished staging directories without deleting them."""
    staging_root = Path(artifact_root) / ".staging"
    if not staging_root.is_dir():
        return []
    return sorted(path.name for path in staging_root.iterdir() if path.is_dir())


def _leaderboard_row(report: dict[str, Any]) -> dict[str, Any]:
    selection = report["selection"]
    metrics = report["metrics"]
    return {
        "run_id": report["run_id"],
        "experiment_id": report["experiment_id"],
        "candidate_id": report["candidate"]["id"],
        "candidate_version": report["candidate"]["version"],
        "candidate_parameters": report["candidate"]["parameters"],
        "snapshot_id": report["snapshot"]["snapshot_id"],
        "feature_variant": selection["feature_variant"],
        "feature_config_sha256": report["configuration"]["feature_config_sha256"],
        "mode": selection["mode"],
        "training_rows_used": report["training"]["rows_used"],
        "seed": report["configuration"]["seed"],
        "chunksize": report["configuration"]["chunksize"],
        "validation_rows": metrics["rows"],
        "validation_complete": report["validation"]["complete"],
        "average_precision": metrics["average_precision"],
        "recall_at_k": metrics["recall_at_k"],
        "official_comparison_eligible": selection["mode"] == "full_train"
        and report["validation"]["complete"]
        and report["reproducibility"]["reproducible_clean"],
    }


def _sort_and_rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows.sort(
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
    groups: dict[tuple[Any, ...], int] = {}
    for row in rows:
        key = tuple(
            row[name]
            for name in (
                "snapshot_id",
                "feature_config_sha256",
                "feature_variant",
                "mode",
                "training_rows_used",
                "seed",
                "chunksize",
            )
        )
        groups[key] = groups.get(key, 0) + 1
        row["rank_in_group"] = groups[key]
    return rows


def rebuild_leaderboard(artifact_root: str | Path) -> dict[str, Any]:
    """Rebuild the derived leaderboard from verified published bundles only."""
    root = Path(artifact_root)
    runs_root = root / "runs"
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    with _directory_lock(root / ".publish.lock"):
        if runs_root.is_dir():
            for bundle in sorted(path for path in runs_root.iterdir() if path.is_dir()):
                try:
                    verified = verify_bundle(bundle)
                    rows.append(_leaderboard_row(verified["report"]))
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    ArtifactIntegrityError,
                ) as error:
                    invalid.append({"run_id": bundle.name, "error": str(error)})
        result = {
            "leaderboard_version": 2,
            "source": "verified_published_runs",
            "runs": _sort_and_rank(rows),
            "invalid_runs": invalid,
            "incomplete_staging": list_incomplete_staging(root),
        }
        payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
        fd, temp_name = tempfile.mkstemp(prefix="leaderboard-", suffix=".tmp", dir=root)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            Path(temp_name).replace(root / "leaderboard.json")
            _fsync_directory(root)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
    return result


def audit_artifact_store(artifact_root: str | Path) -> dict[str, Any]:
    """Read-only inventory of published, damaged, staging, and locked store state."""
    root = Path(artifact_root)
    valid: list[str] = []
    invalid: list[dict[str, str]] = []
    runs_root = root / "runs"
    if runs_root.is_dir():
        for bundle in sorted(path for path in runs_root.iterdir() if path.is_dir()):
            try:
                verify_bundle(bundle)
                valid.append(bundle.name)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ArtifactIntegrityError,
            ) as error:
                invalid.append({"run_id": bundle.name, "error": str(error)})
    staging: list[dict[str, str | None]] = []
    staging_root = root / ".staging"
    if staging_root.is_dir():
        for path in sorted(item for item in staging_root.iterdir() if item.is_dir()):
            attempt_path = path / "attempt.json"
            try:
                attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                staging.append(
                    {
                        "directory": path.name,
                        "run_id": attempt.get("run_id"),
                        "status": attempt.get("status", "unknown"),
                    }
                )
            except (OSError, ValueError):
                staging.append({"directory": path.name, "run_id": None, "status": "unreadable"})
    return {
        "artifact_root_exists": root.is_dir(),
        "valid_published_runs": valid,
        "invalid_published_runs": invalid,
        "incomplete_staging": staging,
        "publication_lock_present": (root / ".publish.lock").exists(),
    }


def verify_legacy_report(
    report_path: str | Path,
    *,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify an old mutable report/model pair without promoting or rewriting it."""
    path = Path(report_path)
    raw = path.read_bytes()
    report = json.loads(raw)
    run_id = report.get("run_id")
    model_hash = report.get("artifacts", {}).get("model_sha256")
    recorded_model_path = model_path or report.get("artifacts", {}).get("model_path")
    if not run_id or not model_hash or not recorded_model_path:
        raise ArtifactIntegrityError("Legacy report lacks run_id, model path, or model SHA-256")
    candidate = Path(recorded_model_path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    if not candidate.is_file():
        raise ArtifactIntegrityError(f"Legacy model file is missing: {candidate.name}")
    actual_hash = file_sha256(candidate)
    if actual_hash != model_hash:
        raise ArtifactIntegrityError("Legacy model SHA-256 does not match its report")
    return {
        "legacy": True,
        "promoted": False,
        "run_id": run_id,
        "report_sha256": sha256_bytes(raw),
        "model_sha256": actual_hash,
        "verified": True,
    }
