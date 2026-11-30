"""Persist already-scored, integrity-verified batches in PostgreSQL."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_to_dict

from fraudstream_ml.batch_scoring import OUTPUT_COLUMNS, verify_batch
from fraudstream_ml.experiment_store import ArtifactIntegrityError
from fraudstream_ml.model_selection import verify_frozen_selection
from fraudstream_ml.serving import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_SELECTION_ROOT,
    EXPECTED_FEATURE_COLUMNS,
    EXPECTED_FEATURE_VARIANT,
    EXPECTED_RUN_ID,
    EXPECTED_SELECTION_ID,
    EXPECTED_THRESHOLD,
)

SOURCE_RECORD_ID = re.compile(r"^(?P<sha256>[0-9a-f]{64}):(?P<record_number>[1-9][0-9]*)$")
STORE_PROTOCOL_VERSION = "fraudstream_prediction_store_v1"
BATCH_PROTOCOL_VERSION = "fraudstream_batch_scoring_v1"


class PredictionStoreError(RuntimeError):
    """A batch is incompatible with the store or cannot be safely persisted."""


class PredictionConflictError(PredictionStoreError):
    """An immutable batch or prediction key already has different content."""


def validate_local_integration_conninfo(
    conninfo: str,
    *,
    allow_docker_network: bool = False,
) -> None:
    """Fail closed unless a connection points to a clearly named local test database."""
    try:
        fields = conninfo_to_dict(conninfo)
    except (TypeError, ValueError) as error:
        raise PredictionStoreError(
            "Integration database connection settings are invalid"
        ) from error
    database = fields.get("dbname", "")
    host = fields.get("host", "")
    port = fields.get("port", "")
    local_hosts = {"", "localhost", "127.0.0.1", "::1"}
    if not re.search(r"(^|[_-])(test|testing|integration)([_-]|$)", database, re.IGNORECASE):
        raise PredictionStoreError(
            "Integration database name must explicitly contain test or integration"
        )
    if host in local_hosts:
        return
    if allow_docker_network and host == "postgres" and port == "5432":
        return
    if host == "postgres":
        raise PredictionStoreError("Compose PostgreSQL access requires its explicit network guard")
    else:
        raise PredictionStoreError("Prediction Store integration database must be local")


@dataclass(frozen=True)
class PersistResult:
    batch_id: str
    rows_seen: int
    rows_inserted: int
    rows_reused: int
    output_sha256: str
    manifest_sha256: str


def parse_source_record_id(record_id: str) -> tuple[str, int]:
    """Parse the verifiable warehouse identity embedded in a batch record_id."""
    match = SOURCE_RECORD_ID.fullmatch(record_id)
    if match is None:
        raise PredictionStoreError(
            "record_id must be '<source_sha256>:<one-based-source-record-number>'"
        )
    return match.group("sha256"), int(match.group("record_number"))


def _manifest_sha256(batch_root: Path, batch_id: str) -> str:
    path = batch_root / "batches" / batch_id / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_batch_manifest(manifest: dict[str, Any], batch_id: str) -> dict[str, Any]:
    model = manifest.get("model")
    features = manifest.get("features")
    identity = manifest.get("identity")
    if (
        not isinstance(model, dict)
        or not isinstance(features, dict)
        or not isinstance(identity, dict)
    ):
        raise PredictionStoreError("Batch provenance is incomplete")
    if (
        model.get("selection_id") != EXPECTED_SELECTION_ID
        or model.get("run_id") != EXPECTED_RUN_ID
        or identity.get("selection_id") != EXPECTED_SELECTION_ID
        or identity.get("run_id") != EXPECTED_RUN_ID
    ):
        raise PredictionStoreError("Batch does not use the pinned model selection")
    if (
        model.get("threshold") != EXPECTED_THRESHOLD
        or identity.get("threshold") != EXPECTED_THRESHOLD
    ):
        raise PredictionStoreError("Batch threshold differs from the frozen validation threshold")
    if model.get("sha256") != identity.get("model_sha256"):
        raise ArtifactIntegrityError("Batch model hash provenance is inconsistent")
    if model.get("calibrated_probability") is not False:
        raise PredictionStoreError("Batch scores must remain explicitly marked as uncalibrated")
    if model.get("experiment_id") != identity.get("experiment_id"):
        raise ArtifactIntegrityError("Batch experiment provenance is inconsistent")
    if (
        features.get("variant") != EXPECTED_FEATURE_VARIANT
        or features.get("variant") != identity.get("feature_variant")
        or tuple(features.get("columns", ())) != EXPECTED_FEATURE_COLUMNS
    ):
        raise ArtifactIntegrityError("Batch feature variant provenance is inconsistent")
    if features.get("config_sha256") != identity.get("feature_config_sha256"):
        raise ArtifactIntegrityError("Batch feature configuration provenance is inconsistent")
    output = manifest.get("files", {}).get("predictions.csv", {})
    input_info = manifest.get("input", {})
    execution = manifest.get("execution", {})
    if (
        not isinstance(output, dict)
        or not isinstance(input_info, dict)
        or not isinstance(execution, dict)
    ):
        raise PredictionStoreError("Batch file provenance is incomplete")
    if (
        identity.get("protocol_version") != BATCH_PROTOCOL_VERSION
        or identity.get("output_columns") != list(OUTPUT_COLUMNS)
        or input_info.get("sha256") != identity.get("input_sha256")
        or input_info.get("columns") != ["record_id", "type", "amount"]
    ):
        raise PredictionStoreError("Batch scoring protocol is incompatible with this store")
    dependency_versions = execution.get("dependency_versions", {})
    if not isinstance(dependency_versions, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in dependency_versions.items()
    ):
        raise PredictionStoreError("Batch dependency provenance is invalid")
    safe_execution = {
        key: execution[key]
        for key in (
            "chunksize",
            "python_version",
            "started_at_utc",
            "finished_at_utc",
        )
        if isinstance(execution.get(key), (str, int, float))
    }
    safe_execution["dependency_versions"] = dependency_versions
    provenance = {
        "manifest_version": manifest.get("manifest_version"),
        "batch_protocol_version": identity.get("protocol_version"),
        "calibrated_probability": False,
        "input_columns": input_info.get("columns"),
        "output_columns": identity.get("output_columns"),
        "features": {
            "variant": features.get("variant"),
            "columns": features.get("columns"),
            "config_sha256": features.get("config_sha256"),
        },
        "execution": safe_execution,
    }
    try:
        json.dumps(provenance, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise PredictionStoreError("Batch provenance is not safe JSON") from error
    return {
        "batch_id": batch_id,
        "model_run_id": model["run_id"],
        "selection_id": model["selection_id"],
        "experiment_id": model["experiment_id"],
        "model_sha256": model["sha256"],
        "input_sha256": identity["input_sha256"],
        "manifest_sha256": "",  # Filled by the caller after verification.
        "predictions_sha256": output.get("sha256"),
        "feature_variant": features["variant"],
        "feature_config_sha256": features["config_sha256"],
        "protocol_version": identity["protocol_version"],
        "threshold": EXPECTED_THRESHOLD,
        "expected_rows": manifest.get("rows_scored"),
        "provenance": provenance,
    }


def _prediction_rows(
    predictions_path: Path,
    *,
    batch_id: str,
    model_run_id: str,
    selection_id: str,
    threshold: float,
    chunksize: int,
) -> Iterator[list[tuple[Any, ...]]]:
    with predictions_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
            raise PredictionStoreError("Batch prediction columns do not match the scoring contract")
        expected_row_number = 1
        chunk: list[tuple[Any, ...]] = []
        try:
            for row in reader:
                try:
                    row_number = int(row["row_number"])
                    risk_score = float(row["risk_score"])
                    row_threshold = float(row["threshold"])
                    source_sha256, source_record_number = parse_source_record_id(row["record_id"])
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    raise PredictionStoreError(
                        "Batch contains an invalid prediction row"
                    ) from error
                if row_number != expected_row_number:
                    raise PredictionStoreError("Batch row numbers are not contiguous and ordered")
                expected_row_number += 1
                if (
                    not math.isfinite(risk_score)
                    or not 0 <= risk_score <= 1
                    or row_threshold != threshold
                    or row.get("model_run_id") != model_run_id
                    or row.get("selection_id") != selection_id
                    or row.get("is_flagged") not in {"true", "false"}
                ):
                    raise PredictionStoreError(
                        "Batch prediction values conflict with its provenance"
                    )
                is_flagged = row["is_flagged"] == "true"
                if is_flagged != (risk_score >= threshold):
                    raise PredictionStoreError("Batch flag does not match its frozen threshold")
                chunk.append(
                    (
                        batch_id,
                        source_sha256,
                        source_record_number,
                        model_run_id,
                        selection_id,
                        risk_score,
                        threshold,
                        is_flagged,
                    )
                )
                if len(chunk) >= chunksize:
                    yield chunk
                    chunk = []
        except csv.Error as error:
            raise PredictionStoreError("Batch prediction CSV is malformed") from error
        if chunk:
            yield chunk


def _metadata_tuple(metadata: dict[str, Any]) -> tuple[Any, ...]:
    return (
        metadata["batch_id"],
        metadata["model_run_id"],
        metadata["selection_id"],
        metadata["experiment_id"],
        metadata["model_sha256"],
        metadata["input_sha256"],
        metadata["manifest_sha256"],
        metadata["predictions_sha256"],
        metadata["feature_variant"],
        metadata["feature_config_sha256"],
        metadata["protocol_version"],
        metadata["threshold"],
        metadata["expected_rows"],
        json.dumps(metadata["provenance"], sort_keys=True, separators=(",", ":")),
    )


def _register_batch(connection: psycopg.Connection, metadata: dict[str, Any]) -> bool:
    inserted = connection.execute(
        """
        INSERT INTO prediction_batches (
            batch_id, model_run_id, selection_id, experiment_id, model_sha256,
            input_sha256, manifest_sha256, predictions_sha256, feature_variant,
            feature_config_sha256, protocol_version, threshold, expected_rows, provenance
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (batch_id) DO NOTHING
        RETURNING batch_id
        """,
        _metadata_tuple(metadata),
    ).fetchone()
    if inserted is not None:
        return True
    existing = connection.execute(
        """
        SELECT model_run_id, selection_id, experiment_id, model_sha256, input_sha256,
               manifest_sha256, predictions_sha256, feature_variant, feature_config_sha256,
               protocol_version, threshold, expected_rows, provenance::text
        FROM prediction_batches WHERE batch_id = %s
        """,
        (metadata["batch_id"],),
    ).fetchone()
    expected = _metadata_tuple(metadata)[1:]
    actual = (
        tuple(existing[:-1])
        + (json.dumps(json.loads(existing[-1]), sort_keys=True, separators=(",", ":")),)
        if existing
        else None
    )
    if actual != expected:
        raise PredictionConflictError("Existing batch_id has different immutable provenance")
    return False


def _insert_prediction(connection: psycopg.Connection, row: tuple[Any, ...]) -> bool:
    inserted = connection.execute(
        """
        INSERT INTO transaction_predictions (
            batch_id, source_sha256, source_record_number, model_run_id, selection_id,
            risk_score, threshold, is_flagged
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (batch_id, source_sha256, source_record_number) DO NOTHING
        RETURNING batch_id
        """,
        row,
    ).fetchone()
    if inserted is not None:
        return True
    existing = connection.execute(
        """
        SELECT model_run_id, selection_id, risk_score, threshold, is_flagged
        FROM transaction_predictions
        WHERE batch_id = %s AND source_sha256 = %s AND source_record_number = %s
        """,
        row[:3],
    ).fetchone()
    expected = row[3:]
    if existing != expected:
        raise PredictionConflictError("Existing prediction identity has different score content")
    return False


def persist_verified_batch(
    connection: psycopg.Connection,
    batch_root: str | Path,
    batch_id: str,
    *,
    chunksize: int = 1_000,
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
    selection_root: str | Path = DEFAULT_SELECTION_ROOT,
) -> PersistResult:
    """Atomically import a verified batch without loading or scoring the full CSV."""
    if chunksize < 1:
        raise ValueError("chunksize must be a positive integer")
    root = Path(batch_root)
    if root.is_symlink() or not root.is_dir():
        raise ArtifactIntegrityError("Batch root must be an existing non-symlink directory")
    root = root.resolve(strict=True)
    manifest = verify_batch(root, batch_id)
    metadata = _validate_batch_manifest(manifest, batch_id)
    selection = verify_frozen_selection(
        selection_root,
        EXPECTED_SELECTION_ID,
        artifact_root=artifact_root,
    )
    selected = selection.get("selected", {})
    if (
        selected.get("run_id") != metadata["model_run_id"]
        or selected.get("model_sha256") != metadata["model_sha256"]
    ):
        raise ArtifactIntegrityError("Batch model does not match the verified frozen selection")
    metadata["manifest_sha256"] = _manifest_sha256(root, batch_id)
    predictions_path = root / "batches" / batch_id / "predictions.csv"
    rows_seen = rows_inserted = rows_reused = 0

    with connection.transaction():
        _register_batch(connection, metadata)
        for chunk in _prediction_rows(
            predictions_path,
            batch_id=batch_id,
            model_run_id=metadata["model_run_id"],
            selection_id=metadata["selection_id"],
            threshold=metadata["threshold"],
            chunksize=chunksize,
        ):
            for row in chunk:
                rows_seen += 1
                if _insert_prediction(connection, row):
                    rows_inserted += 1
                else:
                    rows_reused += 1
        if rows_seen != metadata["expected_rows"]:
            raise ArtifactIntegrityError("Prediction row count differs from the verified manifest")
        # Detect mutation between the initial integrity check and the database commit.
        verified_again = verify_batch(root, batch_id)
        if (
            verified_again != manifest
            or _manifest_sha256(root, batch_id) != metadata["manifest_sha256"]
        ):
            raise ArtifactIntegrityError("Batch changed while it was being persisted")

    return PersistResult(
        batch_id=batch_id,
        rows_seen=rows_seen,
        rows_inserted=rows_inserted,
        rows_reused=rows_reused,
        output_sha256=metadata["predictions_sha256"],
        manifest_sha256=metadata["manifest_sha256"],
    )


def audit_predictions(
    connection: psycopg.Connection,
    *,
    source_sha256: str | None = None,
    source_record_number: int | None = None,
    batch_id: str | None = None,
    model_run_id: str | None = None,
    selection_id: str | None = None,
) -> list[dict[str, Any]]:
    """Read predictions by exact transaction identity, batch, or model selection."""
    if (source_sha256 is None) != (source_record_number is None):
        raise ValueError("source_sha256 and source_record_number must be provided together")
    selectors = sum(
        (
            source_sha256 is not None,
            batch_id is not None,
            model_run_id is not None or selection_id is not None,
        )
    )
    if selectors != 1 or ((model_run_id is None) != (selection_id is None)):
        raise ValueError(
            "Choose exactly one audit selector: transaction, batch, or model+selection"
        )

    where: str
    params: tuple[Any, ...]
    if source_sha256 is not None:
        where = "p.source_sha256 = %s AND p.source_record_number = %s"
        params = (source_sha256, source_record_number)
    elif batch_id is not None:
        where = "p.batch_id = %s"
        params = (batch_id,)
    else:
        where = "p.model_run_id = %s AND p.selection_id = %s"
        params = (model_run_id, selection_id)
    rows = connection.execute(
        f"""
        SELECT p.batch_id, p.source_sha256, p.source_record_number, p.model_run_id,
               p.selection_id, p.risk_score, p.threshold, p.is_flagged, p.persisted_at
        FROM transaction_predictions AS p
        WHERE {where}
        ORDER BY p.persisted_at, p.batch_id, p.source_sha256, p.source_record_number
        """,
        params,
    ).fetchall()
    return [
        {
            "batch_id": row[0].strip(),
            "source_sha256": row[1].strip(),
            "source_record_number": row[2],
            "model_run_id": row[3],
            "selection_id": row[4].strip(),
            "risk_score": row[5],
            "threshold": row[6],
            "is_flagged": row[7],
            "persisted_at": row[8].isoformat(),
        }
        for row in rows
    ]
