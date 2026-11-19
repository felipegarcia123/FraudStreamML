import csv
import gzip
import hashlib
from pathlib import Path

import pytest
from pandera.errors import SchemaErrors

from fraudstream_ml.snapshots import SnapshotIntegrityError, create_snapshot, verify_snapshot

CSV_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def write_sample_csv(path: Path) -> bytes:
    rows = [
        [1, "PAYMENT", 10.5, "C1", 100.0, 89.5, "M1", 0.0, 0.0, 0, 0],
        [2, "TRANSFER", 20.0, "C2", 80.0, 60.0, "C3", 2.0, 22.0, 1, 0],
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    return path.read_bytes()


def test_create_and_verify_materialized_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source_bytes = write_sample_csv(source)

    result = create_snapshot(source, tmp_path / "snapshots", chunksize=1)

    assert result.created is True
    assert result.snapshot_id == hashlib.sha256(source_bytes).hexdigest()
    assert result.manifest["source"]["sha256"] == result.snapshot_id
    assert (
        result.manifest["artifact"]["sha256"]
        == hashlib.sha256((result.path / "data.csv.gz").read_bytes()).hexdigest()
    )
    assert result.manifest["dataset"]["row_count"] == 2
    assert result.manifest["dataset"]["step_min"] == 1
    assert result.manifest["dataset"]["step_max"] == 2
    assert verify_snapshot(result.path) == result.manifest

    with gzip.open(result.path / "data.csv.gz", "rb") as materialized:
        assert materialized.read() == source_bytes


def test_materialized_snapshot_does_not_depend_on_original_file(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    write_sample_csv(source)
    result = create_snapshot(source, tmp_path / "snapshots", chunksize=2)
    source.unlink()

    assert verify_snapshot(result.path)["snapshot_id"] == result.snapshot_id


def test_repeated_creation_reuses_existing_snapshot_without_overwriting(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    write_sample_csv(source)
    snapshot_root = tmp_path / "snapshots"
    first = create_snapshot(source, snapshot_root, chunksize=1)
    first_manifest = (first.path / "manifest.json").read_bytes()
    first_artifact = (first.path / "data.csv.gz").read_bytes()

    second = create_snapshot(source, snapshot_root, chunksize=2)

    assert second.created is False
    assert second.path == first.path
    assert (second.path / "manifest.json").read_bytes() == first_manifest
    assert (second.path / "data.csv.gz").read_bytes() == first_artifact

    independent = create_snapshot(source, tmp_path / "other-snapshots", chunksize=2)
    assert (independent.path / "data.csv.gz").read_bytes() == first_artifact


def test_verification_detects_artifact_alteration_and_creation_will_not_overwrite(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    write_sample_csv(source)
    result = create_snapshot(source, tmp_path / "snapshots", chunksize=2)
    artifact_path = result.path / "data.csv.gz"
    artifact_path.write_bytes(artifact_path.read_bytes() + b"changed")
    altered_artifact = artifact_path.read_bytes()

    with pytest.raises(SnapshotIntegrityError, match="artifact SHA-256"):
        verify_snapshot(result.path)
    with pytest.raises(SnapshotIntegrityError):
        create_snapshot(source, tmp_path / "snapshots", chunksize=2)

    assert artifact_path.read_bytes() == altered_artifact


def test_verification_detects_manifest_alteration(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    write_sample_csv(source)
    result = create_snapshot(source, tmp_path / "snapshots", chunksize=2)
    manifest_path = result.path / "manifest.json"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace('"row_count": 2', '"row_count": 9'),
        encoding="utf-8",
    )

    with pytest.raises(SnapshotIntegrityError, match="Manifest SHA-256"):
        verify_snapshot(result.path)


def test_invalid_dataset_does_not_publish_partial_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "invalid.csv"
    write_sample_csv(source)
    source.write_text(
        source.read_text(encoding="utf-8").replace(",TRANSFER,", ",UNKNOWN,"),
        encoding="utf-8",
    )
    snapshot_root = tmp_path / "snapshots"

    with pytest.raises(SchemaErrors):
        create_snapshot(source, snapshot_root, chunksize=1)

    assert list(snapshot_root.iterdir()) == []
