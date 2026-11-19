"""Content-addressed, compressed PaySim snapshots with integrity verification."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import tempfile
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fraudstream_ml.contracts import SOURCE_SCHEMA_VERSION
from fraudstream_ml.profiling import DEFAULT_CHUNK_SIZE, profile_csv

MANIFEST_VERSION = 1
ARTIFACT_NAME = "data.csv.gz"
MANIFEST_NAME = "manifest.json"
MANIFEST_CHECKSUM_NAME = "manifest.json.sha256"
DEFAULT_SNAPSHOT_ROOT = Path(__file__).resolve().parents[2] / "data" / "snapshots"
COPY_CHUNK_BYTES = 1024 * 1024


class SnapshotIntegrityError(RuntimeError):
    """Raised when a snapshot artifact or manifest no longer matches its hashes."""


@dataclass(frozen=True)
class SnapshotResult:
    snapshot_id: str
    path: Path
    created: bool
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size_bytes = 0
    with path.open("rb") as source:
        while chunk := source.read(COPY_CHUNK_BYTES):
            digest.update(chunk)
            size_bytes += len(chunk)
    return digest.hexdigest(), size_bytes


def _copy_as_deterministic_gzip(source_path: Path, artifact_path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size_bytes = 0
    with source_path.open("rb") as source, artifact_path.open("xb") as artifact:
        with gzip.GzipFile(
            filename="",
            fileobj=artifact,
            mode="wb",
            compresslevel=6,
            mtime=0,
        ) as compressed:
            while chunk := source.read(COPY_CHUNK_BYTES):
                digest.update(chunk)
                size_bytes += len(chunk)
                compressed.write(chunk)
        artifact.flush()
        os.fsync(artifact.fileno())
    return digest.hexdigest(), size_bytes


def _write_synced(path: Path, content: bytes) -> None:
    with path.open("xb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _existing_snapshot(snapshot_path: Path, expected_snapshot_id: str) -> SnapshotResult:
    manifest = verify_snapshot(snapshot_path)
    if manifest["snapshot_id"] != expected_snapshot_id:
        raise SnapshotIntegrityError(
            f"Existing snapshot at {snapshot_path} has an unexpected identity"
        )
    return SnapshotResult(
        snapshot_id=expected_snapshot_id,
        path=snapshot_path,
        created=False,
        manifest=manifest,
    )


def create_snapshot(
    source_path: str | Path,
    snapshot_root: str | Path = DEFAULT_SNAPSHOT_ROOT,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> SnapshotResult:
    """Create or reuse a materialized, gzip-compressed snapshot.

    The original file is read in bounded blocks and never modified. The snapshot
    is published by atomically renaming a complete staging directory.
    """
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")

    source_sha256, source_size_bytes = _sha256_file(source)
    root = Path(snapshot_root)
    snapshot_path = root / source_sha256
    if snapshot_path.exists():
        return _existing_snapshot(snapshot_path, source_sha256)

    root.mkdir(parents=True, exist_ok=True)
    staging_path = Path(tempfile.mkdtemp(prefix=f".staging-{source_sha256[:12]}-", dir=root))
    try:
        artifact_path = staging_path / ARTIFACT_NAME
        copied_sha256, copied_size_bytes = _copy_as_deterministic_gzip(source, artifact_path)
        if copied_sha256 != source_sha256 or copied_size_bytes != source_size_bytes:
            raise SnapshotIntegrityError("Source changed while the snapshot was being created")

        # Validate and profile the materialized artifact, not merely its source reference.
        profile = profile_csv(artifact_path, chunksize=chunksize)
        artifact_sha256, artifact_size_bytes = _sha256_file(artifact_path)
        created_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        manifest: dict[str, Any] = {
            "manifest_version": MANIFEST_VERSION,
            "snapshot_id": source_sha256,
            "created_at_utc": created_at,
            "source": {
                "file_name": source.name,
                "sha256": source_sha256,
                "size_bytes": source_size_bytes,
            },
            "artifact": {
                "file_name": ARTIFACT_NAME,
                "format": "csv",
                "compression": "gzip",
                "sha256": artifact_sha256,
                "size_bytes": artifact_size_bytes,
            },
            "dataset": {
                "schema_version": SOURCE_SCHEMA_VERSION,
                "row_count": profile["row_count"],
                "columns": profile["columns"],
                "step_min": profile["step_coverage"]["min"],
                "step_max": profile["step_coverage"]["max"],
                "distinct_steps": profile["step_coverage"]["distinct_steps"],
            },
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        _write_synced(staging_path / MANIFEST_NAME, manifest_bytes)
        _write_synced(
            staging_path / MANIFEST_CHECKSUM_NAME,
            f"{manifest_sha256}  {MANIFEST_NAME}\n".encode("ascii"),
        )
        _sync_directory(staging_path)

        try:
            os.rename(staging_path, snapshot_path)
        except OSError:
            if snapshot_path.exists():
                return _existing_snapshot(snapshot_path, source_sha256)
            raise
        _sync_directory(root)
        return SnapshotResult(
            snapshot_id=source_sha256,
            path=snapshot_path,
            created=True,
            manifest=manifest,
        )
    finally:
        if staging_path.exists():
            shutil.rmtree(staging_path)


def verify_snapshot(snapshot_path: str | Path) -> dict[str, Any]:
    """Verify manifest, compressed artifact, and decompressed source-content hashes."""
    directory = Path(snapshot_path)
    if directory.is_symlink() or not directory.is_dir():
        raise SnapshotIntegrityError(f"Snapshot directory does not exist: {directory}")

    manifest_path = directory / MANIFEST_NAME
    checksum_path = directory / MANIFEST_CHECKSUM_NAME
    try:
        manifest_bytes = manifest_path.read_bytes()
        expected_manifest_sha256 = checksum_path.read_text(encoding="ascii").split()[0]
        manifest = json.loads(manifest_bytes)
    except (OSError, UnicodeDecodeError, IndexError, json.JSONDecodeError) as error:
        message = f"Snapshot manifest is missing or invalid: {directory}"
        raise SnapshotIntegrityError(message) from error

    actual_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise SnapshotIntegrityError("Manifest SHA-256 does not match its checksum file")
    if not isinstance(manifest, dict):
        raise SnapshotIntegrityError("Snapshot manifest must contain a JSON object")
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise SnapshotIntegrityError("Unsupported snapshot manifest version")

    snapshot_id = manifest.get("snapshot_id")
    source = manifest.get("source", {})
    artifact = manifest.get("artifact", {})
    dataset = manifest.get("dataset", {})
    if (
        not isinstance(source, dict)
        or not isinstance(artifact, dict)
        or not isinstance(dataset, dict)
        or not isinstance(snapshot_id, str)
        or len(snapshot_id) != 64
        or source.get("sha256") != snapshot_id
        or directory.name != snapshot_id
    ):
        raise SnapshotIntegrityError("Snapshot identity does not match its source SHA-256")
    if artifact.get("file_name") != ARTIFACT_NAME:
        raise SnapshotIntegrityError("Unexpected snapshot artifact path")
    if dataset.get("schema_version") != SOURCE_SCHEMA_VERSION:
        raise SnapshotIntegrityError("Snapshot schema version is not supported")

    artifact_path = directory / ARTIFACT_NAME
    if artifact_path.is_symlink() or not artifact_path.is_file():
        raise SnapshotIntegrityError("Snapshot artifact is missing or is not a regular file")
    actual_artifact_sha256, actual_artifact_size = _sha256_file(artifact_path)
    if actual_artifact_sha256 != artifact.get("sha256") or actual_artifact_size != artifact.get(
        "size_bytes"
    ):
        raise SnapshotIntegrityError(
            "Snapshot artifact SHA-256 or size does not match the manifest"
        )

    source_digest = hashlib.sha256()
    source_size_bytes = 0
    try:
        with gzip.open(artifact_path, "rb") as compressed:
            while chunk := compressed.read(COPY_CHUNK_BYTES):
                source_digest.update(chunk)
                source_size_bytes += len(chunk)
    except (OSError, EOFError, zlib.error) as error:
        raise SnapshotIntegrityError("Snapshot artifact is not a valid gzip stream") from error

    if source_digest.hexdigest() != snapshot_id or source_size_bytes != source.get("size_bytes"):
        raise SnapshotIntegrityError("Decompressed source content does not match the snapshot ID")
    if (
        not isinstance(dataset.get("row_count"), int)
        or dataset["row_count"] < 1
        or not isinstance(dataset.get("step_min"), int)
        or not isinstance(dataset.get("step_max"), int)
        or dataset["step_min"] < 1
        or dataset["step_max"] < dataset["step_min"]
    ):
        raise SnapshotIntegrityError("Snapshot dataset metadata is invalid")

    return manifest
