from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from fraudstream_ml.experiment_store import (
    ArtifactIntegrityError,
    canonical_json,
    publish_bundle,
)
from fraudstream_ml.model_selection import freeze_model_selection, verify_frozen_selection


def _publish_run(
    artifact_root: Path,
    run_id: str,
    *,
    candidate_id: str,
    average_precision: float,
    recall_at_k: float,
    mode: str = "full_train",
    feature_hash: str = "feature-config-hash",
) -> Path:
    git = {
        "available": True,
        "commit": "synthetic-commit",
        "dirty": False,
        "dirty_sha256": None,
        "status": "clean",
        "reproducible_clean": True,
    }
    fingerprint = {
        "identity_schema": "synthetic-test-identity",
        "source_sha256": {},
        "git": git,
        "inputs": {
            "snapshot": {"snapshot_id": "synthetic-snapshot"},
            "features": {"config_sha256": feature_hash},
        },
        "runtime": {"system": "synthetic", "machine": "synthetic"},
    }
    experiment_id = hashlib.sha256(canonical_json(fingerprint)).hexdigest()
    reproduction = {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "fingerprint": fingerprint,
        "reproducible_clean": True,
    }
    report: dict[str, Any] = {
        "report_version": 2,
        "run_id": run_id,
        "experiment_id": experiment_id,
        "candidate": {"id": candidate_id, "version": f"{candidate_id}_v1", "parameters": {}},
        "snapshot": {
            "snapshot_id": "synthetic-snapshot",
            "source_sha256": "synthetic-source-hash",
            "artifact_sha256": "synthetic-artifact-hash",
            "row_count": 10,
        },
        "selection": {
            "mode": mode,
            "official_comparison_eligible": mode == "full_train",
            "feature_variant": "without_step",
            "selection_metric": "average_precision",
            "threshold_source": "validation_only",
        },
        "training": {
            "split": "train",
            "rows_used": 8,
            "rows_available": 8,
            "class_counts_used": {"0": 6, "1": 2},
        },
        "validation": {"split": "validation", "complete": True, "rows": 2000},
        "configuration": {
            "variant": "without_step",
            "feature_version": "features_v1",
            "feature_config_sha256": feature_hash,
            "recall_at_k": 1000,
            "class_balance": "inverse_frequency_from_training_rows",
            "seed": 42,
            "chunksize": 50000,
            "catalog_version": "experiments_v1",
            "catalog_sha256": "catalog-hash",
        },
        "metrics": {
            "average_precision": average_precision,
            "recall_at_k": {
                "requested_k": 1000,
                "k_used": 1000,
                "recall": recall_at_k,
                "tie_order": "stable_source_order",
            },
            "f1": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "threshold": 0.75,
            "threshold_objective": "maximum_validation_f1",
        },
        "resources": {"peak_rss_mib": 120.0, "duration_seconds": 1.0},
        "environment": {"python_version": "3.12.test", "locked_dependency_versions": {}},
        "reproducibility": {"git": git, "reproducible_clean": True},
        "artifacts": {},
    }
    return publish_bundle(
        artifact_root,
        run_id=run_id,
        experiment_id=experiment_id,
        model_payload=f"model:{candidate_id}".encode(),
        report=report,
        reproduction=reproduction,
    )


def _two_runs(tmp_path: Path) -> tuple[Path, list[str]]:
    artifact_root = tmp_path / "experiments"
    _publish_run(
        artifact_root,
        "a" * 32,
        candidate_id="hist_gradient_boosting",
        average_precision=0.28,
        recall_at_k=0.25,
    )
    _publish_run(
        artifact_root,
        "b" * 32,
        candidate_id="random_forest",
        average_precision=0.26,
        recall_at_k=0.24,
    )
    return artifact_root, ["b" * 32, "a" * 32]


def test_selection_is_deterministic_and_frozen_by_content_hash(tmp_path: Path) -> None:
    artifact_root, run_ids = _two_runs(tmp_path)
    selection_root = tmp_path / "selections"

    first = freeze_model_selection(artifact_root, run_ids, selection_root=selection_root)
    second = freeze_model_selection(
        artifact_root, list(reversed(run_ids)), selection_root=selection_root
    )

    assert first["selection_id"] == second["selection_id"]
    assert first["selected"]["run_id"] == "a" * 32
    assert first["selected"]["candidate_id"] == "hist_gradient_boosting"
    assert first["policy"]["test_accessed"] is False
    assert first["policy"]["production_promotion"] is False
    assert first["selected"]["validation_threshold"]["scores_calibrated"] is False
    assert (
        verify_frozen_selection(selection_root, first["selection_id"], artifact_root=artifact_root)
        == first
    )


def test_altered_bundle_is_rejected_before_selection(tmp_path: Path) -> None:
    artifact_root, run_ids = _two_runs(tmp_path)
    model_path = artifact_root / "runs" / run_ids[0] / "model.pkl"
    model_path.write_bytes(b"altered")

    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        freeze_model_selection(artifact_root, run_ids, selection_root=tmp_path / "selections")


def test_pilot_run_is_rejected(tmp_path: Path) -> None:
    artifact_root, run_ids = _two_runs(tmp_path)
    pilot_id = "c" * 32
    _publish_run(
        artifact_root,
        pilot_id,
        candidate_id="decision_tree",
        average_precision=0.1,
        recall_at_k=0.1,
        mode="pilot_train",
    )

    with pytest.raises(ArtifactIntegrityError, match="not a full_train"):
        freeze_model_selection(
            artifact_root, [run_ids[1], pilot_id], selection_root=tmp_path / "selections"
        )


def test_incompatible_protocol_is_rejected(tmp_path: Path) -> None:
    artifact_root, run_ids = _two_runs(tmp_path)
    _publish_run(
        artifact_root,
        "c" * 32,
        candidate_id="random_forest_alt",
        average_precision=0.27,
        recall_at_k=0.23,
        feature_hash="different-feature-config-hash",
    )

    with pytest.raises(ArtifactIntegrityError, match="incompatible snapshot"):
        freeze_model_selection(
            artifact_root, [run_ids[1], "c" * 32], selection_root=tmp_path / "selections"
        )


def test_modified_selection_record_and_referenced_bundle_are_detected(tmp_path: Path) -> None:
    artifact_root, run_ids = _two_runs(tmp_path)
    selection_root = tmp_path / "selections"
    selection = freeze_model_selection(artifact_root, run_ids, selection_root=selection_root)
    selection_path = selection_root / selection["selection_id"] / "selection.json"
    original = selection_path.read_bytes()

    selection_path.write_bytes(
        original.replace(b"hist_gradient_boosting", b"hist_gradient_boostinX")
    )
    with pytest.raises(ArtifactIntegrityError, match="hash or directory name"):
        verify_frozen_selection(
            selection_root, selection["selection_id"], artifact_root=artifact_root
        )

    selection_path.write_bytes(original)
    model_path = artifact_root / "runs" / selection["selected"]["run_id"] / "model.pkl"
    model_path.write_bytes(b"changed-after-freeze")
    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        verify_frozen_selection(
            selection_root, selection["selection_id"], artifact_root=artifact_root
        )
