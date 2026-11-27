"""Verified, deterministic model selection and immutable selection records."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fraudstream_ml.experiment_store import (
    ArtifactIntegrityError,
    canonical_json,
    file_sha256,
    git_provenance,
    verify_published_run,
)

SELECTION_VERSION = "fraudstream_model_selection_v1"
SELECTION_FILENAME = "selection.json"


def _compatibility_signature(report: dict[str, Any]) -> dict[str, Any]:
    """Extract the data and protocol fields that must match across candidates."""
    try:
        if report.get("test") is not None:
            raise ArtifactIntegrityError("Selection inputs must not contain test results")
        signature = {
            "snapshot": report["snapshot"],
            "training": {
                "split": report["training"]["split"],
                "rows_used": report["training"]["rows_used"],
                "rows_available": report["training"]["rows_available"],
                "class_counts_used": report["training"]["class_counts_used"],
            },
            "validation": {
                "split": report["validation"]["split"],
                "complete": report["validation"]["complete"],
                "rows": report["validation"]["rows"],
            },
            "feature_variant": report["selection"]["feature_variant"],
            "feature_version": report["configuration"]["feature_version"],
            "feature_config_sha256": report["configuration"]["feature_config_sha256"],
            "selection_metric": report["selection"]["selection_metric"],
            "threshold_source": report["selection"]["threshold_source"],
            "threshold_objective": report["metrics"]["threshold_objective"],
            "recall_at_k": {
                "requested_k": report["configuration"]["recall_at_k"],
                "k_used": report["metrics"]["recall_at_k"]["k_used"],
                "tie_order": report["metrics"]["recall_at_k"]["tie_order"],
            },
            "class_balance": report["configuration"]["class_balance"],
            "seed": report["configuration"]["seed"],
            "chunksize": report["configuration"]["chunksize"],
            "catalog_version": report["configuration"]["catalog_version"],
            "catalog_sha256": report["configuration"]["catalog_sha256"],
        }
    except (KeyError, TypeError) as error:
        raise ArtifactIntegrityError(
            "Run report is missing model-selection protocol fields"
        ) from error

    if signature["training"]["split"] != "train":
        raise ArtifactIntegrityError("Selection requires train-only model fitting")
    if signature["validation"]["split"] != "validation" or not signature["validation"]["complete"]:
        raise ArtifactIntegrityError("Selection requires complete validation metrics")
    if signature["selection_metric"] != "average_precision":
        raise ArtifactIntegrityError("Selection protocol must use Average Precision")
    if signature["feature_variant"] != report["configuration"].get("variant"):
        raise ArtifactIntegrityError("Feature variant differs between report sections")
    if signature["threshold_source"] != "validation_only":
        raise ArtifactIntegrityError("Threshold must be selected using validation only")
    return signature


def _metric_number(report: dict[str, Any], key: str) -> float:
    try:
        value = float(report["metrics"][key])
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactIntegrityError(f"Run report has no valid {key} metric") from error
    if not (value == value and abs(value) != float("inf")):
        raise ArtifactIntegrityError(f"Run report has a non-finite {key} metric")
    if key in {"average_precision", "f1", "precision", "recall"} and not 0.0 <= value <= 1.0:
        raise ArtifactIntegrityError(f"Run report has an out-of-range {key} metric")
    return value


def _recall_at_k(report: dict[str, Any]) -> float:
    try:
        value = float(report["metrics"]["recall_at_k"]["recall"])
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactIntegrityError("Run report has no valid Recall@K metric") from error
    if not (value == value and abs(value) != float("inf")):
        raise ArtifactIntegrityError("Run report has a non-finite Recall@K metric")
    if not 0.0 <= value <= 1.0:
        raise ArtifactIntegrityError("Run report has an out-of-range Recall@K metric")
    return value


def _verified_candidates(
    artifact_root: str | Path,
    run_ids: list[str] | tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(run_ids) < 2:
        raise ValueError("Model selection requires at least two candidate runs")
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("Candidate run_ids must be unique")

    candidates: list[dict[str, Any]] = []
    signatures: list[dict[str, Any]] = []
    for run_id in run_ids:
        verified = verify_published_run(artifact_root, run_id)
        report = verified["report"]
        if report["selection"].get("mode") != "full_train":
            raise ArtifactIntegrityError(f"Run {run_id} is not a full_train execution")
        if report["selection"].get("official_comparison_eligible") is not True:
            raise ArtifactIntegrityError(f"Run {run_id} is not eligible for official comparison")

        signature = _compatibility_signature(report)
        signatures.append(signature)
        bundle_path = Path(artifact_root) / "runs" / run_id
        manifest_path = bundle_path / "manifest.json"
        report_path = bundle_path / "report.json"
        model_record = verified["manifest"]["files"]["model.pkl"]
        if report["artifacts"].get("model_sha256") != model_record["sha256"]:
            raise ArtifactIntegrityError(f"Run {run_id} has a mismatched model SHA-256")

        try:
            threshold = float(report["metrics"]["threshold"])
            threshold_objective = str(report["metrics"]["threshold_objective"])
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactIntegrityError(f"Run {run_id} has no validation threshold") from error

        candidates.append(
            {
                "run_id": run_id,
                "experiment_id": report["experiment_id"],
                "candidate_id": report["candidate"]["id"],
                "candidate_version": report["candidate"]["version"],
                "parameters": report["candidate"]["parameters"],
                "model_sha256": model_record["sha256"],
                "bundle_manifest_sha256": file_sha256(manifest_path),
                "report_sha256": file_sha256(report_path),
                "metrics": {
                    "average_precision": _metric_number(report, "average_precision"),
                    "recall_at_k": _recall_at_k(report),
                    "f1": _metric_number(report, "f1"),
                    "precision": _metric_number(report, "precision"),
                    "recall": _metric_number(report, "recall"),
                },
                "validation_threshold": {
                    "value": threshold,
                    "objective": threshold_objective,
                    "source": "validation_only",
                    "scores_calibrated": False,
                },
                "resources": report.get("resources", {}),
                "environment": report.get("environment", {}),
            }
        )

    first_signature = signatures[0]
    for run_id, signature in zip(run_ids[1:], signatures[1:], strict=True):
        if canonical_json(signature) != canonical_json(first_signature):
            raise ArtifactIntegrityError(
                f"Run {run_id} uses an incompatible snapshot, split, feature, "
                "or evaluation protocol"
            )
    return candidates, first_signature


def _selection_document(
    candidates: list[dict[str, Any]], protocol: dict[str, Any]
) -> dict[str, Any]:
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            -candidate["metrics"]["average_precision"],
            -candidate["metrics"]["recall_at_k"],
            candidate["run_id"],
        ),
    )
    selected = ordered[0]
    alternative = ordered[1]
    ap_delta = (
        selected["metrics"]["average_precision"] - alternative["metrics"]["average_precision"]
    )
    recall_delta = selected["metrics"]["recall_at_k"] - alternative["metrics"]["recall_at_k"]
    selected_rss = selected["resources"].get("peak_rss_mib")
    alternative_rss = alternative["resources"].get("peak_rss_mib")
    repo_root = Path(__file__).resolve().parents[2]
    reproducibility_files = (
        "src/fraudstream_ml/model_selection.py",
        "src/fraudstream_ml/experiment_store.py",
        "scripts/freeze_model_selection.py",
        "uv.lock",
    )
    selection_git = git_provenance(repo_root)
    selection_source_sha256 = {
        name: file_sha256(repo_root / name)
        for name in reproducibility_files
        if (repo_root / name).is_file()
    }
    alternatives = []
    for candidate in ordered[1:]:
        if candidate["metrics"]["average_precision"] < selected["metrics"]["average_precision"]:
            ranking_reason = "Lower validation Average Precision than the selected candidate."
        elif candidate["metrics"]["recall_at_k"] < selected["metrics"]["recall_at_k"]:
            ranking_reason = "Average Precision tied; validation Recall@K was lower."
        else:
            ranking_reason = "Metrics tied; the deterministic run_id tie-breaker ranked it later."
        reasons = [ranking_reason, "Not frozen as the primary candidate under the AP-first policy."]
        candidate_rss = candidate["resources"].get("peak_rss_mib")
        if candidate_rss is not None and selected_rss is not None and candidate_rss < selected_rss:
            reasons.append("Used less peak RSS in the recorded run.")
        alternatives.append({**candidate, "reason_not_selected": reasons})

    cpu_metadata_recorded = any(
        key in selected["resources"] or key in selected["environment"]
        for key in ("cpu", "cpu_conditions", "cpu_model", "cpu_threads")
    )
    limitations = [
        "Scores are not guaranteed to be calibrated probabilities.",
        "Selection used validation; test remains reserved for a later final evaluation.",
        (
            f"Selected run peak RSS was {selected_rss} MiB versus "
            f"{alternative_rss} MiB for the leading alternative."
            if selected_rss is not None and alternative_rss is not None
            else "Peak RSS comparison is unavailable for at least one candidate."
        ),
    ]
    if not cpu_metadata_recorded:
        limitations.append(
            "CPU model, thread count, and utilization were not recorded in run reports."
        )

    core = {
        "selection_version": SELECTION_VERSION,
        "policy": {
            "primary_metric": "average_precision",
            "secondary_metric": "recall_at_k.recall",
            "tie_breaker": "run_id_ascending",
            "threshold_source": "validation_only",
            "test_accessed": False,
            "production_promotion": False,
        },
        "protocol": protocol,
        "selection_provenance": {
            "git": selection_git,
            "source_sha256": selection_source_sha256,
        },
        "selected": selected,
        "alternatives_not_selected": alternatives,
        "decision": {
            "summary": (
                f"Selected {selected['candidate_id']} because it has the highest validation "
                "Average Precision; Recall@K is the operational secondary metric."
            ),
            "advantages": [
                {
                    "metric": "average_precision",
                    "value": selected["metrics"]["average_precision"],
                    "delta_vs_next_candidate": ap_delta,
                },
                {
                    "metric": "recall_at_k.recall",
                    "value": selected["metrics"]["recall_at_k"],
                    "delta_vs_next_candidate": recall_delta,
                },
            ],
            "limitations": limitations,
        },
    }
    selection_id = hashlib.sha256(canonical_json(core)).hexdigest()
    return {"selection_id": selection_id, **core}


def _read_selection(path: Path, *, require_directory_match: bool = True) -> dict[str, Any]:
    try:
        document = json.loads((path / SELECTION_FILENAME).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactIntegrityError(f"Selection record is missing or invalid: {path}") from error
    if not isinstance(document, dict):
        raise ArtifactIntegrityError("Selection record must be a JSON object")
    selection_id = document.get("selection_id")
    core = {key: value for key, value in document.items() if key != "selection_id"}
    expected_id = hashlib.sha256(canonical_json(core)).hexdigest()
    if selection_id != expected_id or (require_directory_match and path.name != expected_id):
        raise ArtifactIntegrityError("Selection record hash or directory name does not match")
    return document


def verify_frozen_selection(
    selection_root: str | Path,
    selection_id: str,
    *,
    artifact_root: str | Path = "artifacts/experiments",
) -> dict[str, Any]:
    """Verify the frozen selection content and every referenced published bundle."""
    if len(selection_id) != 64 or any(char not in "0123456789abcdef" for char in selection_id):
        raise ValueError("selection_id must be a 64-character lowercase SHA-256")
    root = Path(selection_root)
    if root.is_symlink():
        raise ArtifactIntegrityError("Selection root must not be a symlink")
    path = root / selection_id
    if path.is_symlink() or not path.is_dir():
        raise ArtifactIntegrityError(f"Frozen selection does not exist: {selection_id}")
    document = _read_selection(path)
    expected_policy = {
        "primary_metric": "average_precision",
        "secondary_metric": "recall_at_k.recall",
        "tie_breaker": "run_id_ascending",
        "threshold_source": "validation_only",
        "test_accessed": False,
        "production_promotion": False,
    }
    if (
        document.get("selection_version") != SELECTION_VERSION
        or document.get("policy") != expected_policy
    ):
        raise ArtifactIntegrityError("Frozen selection uses an unsupported policy")
    referenced = [document["selected"], *document["alternatives_not_selected"]]
    current, protocol = _verified_candidates(
        artifact_root,
        [candidate["run_id"] for candidate in referenced],
    )
    if canonical_json(protocol) != canonical_json(document.get("protocol")):
        raise ArtifactIntegrityError("Frozen selection protocol differs from its run bundles")
    ordered = sorted(
        current,
        key=lambda candidate: (
            -candidate["metrics"]["average_precision"],
            -candidate["metrics"]["recall_at_k"],
            candidate["run_id"],
        ),
    )
    if len(ordered) != len(referenced):
        raise ArtifactIntegrityError("Frozen selection candidate list is incomplete")
    stored_selected = document["selected"]
    if canonical_json(stored_selected) != canonical_json(ordered[0]):
        raise ArtifactIntegrityError("Frozen selected candidate differs from verified metrics")
    stored_alternatives = document["alternatives_not_selected"]
    for candidate, stored in zip(ordered[1:], stored_alternatives, strict=True):
        candidate_record = {
            key: value for key, value in stored.items() if key != "reason_not_selected"
        }
        if canonical_json(candidate_record) != canonical_json(candidate):
            raise ArtifactIntegrityError("Frozen alternative differs from its verified run bundle")
    return document


def freeze_model_selection(
    artifact_root: str | Path,
    run_ids: list[str] | tuple[str, ...],
    *,
    selection_root: str | Path = "artifacts/selections",
) -> dict[str, Any]:
    """Select by validation metrics and atomically publish a content-addressed record."""
    candidates, protocol = _verified_candidates(artifact_root, run_ids)
    document = _selection_document(candidates, protocol)
    selection_id = document["selection_id"]

    root = Path(selection_root)
    if root.is_symlink():
        raise ArtifactIntegrityError("Selection root must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    destination = root / selection_id
    if destination.is_symlink():
        raise ArtifactIntegrityError("Frozen selection destination must not be a symlink")
    if destination.exists():
        return verify_frozen_selection(root, selection_id, artifact_root=artifact_root)

    stage = Path(tempfile.mkdtemp(prefix=f".{selection_id}-", dir=root))
    try:
        payload = json.dumps(document, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
        selection_path = stage / SELECTION_FILENAME
        with selection_path.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        _read_selection(stage, require_directory_match=False)
        # Recheck all references immediately before publication to catch concurrent tampering.
        current, current_protocol = _verified_candidates(artifact_root, run_ids)
        if canonical_json(_selection_document(current, current_protocol)) != canonical_json(
            document
        ):
            raise ArtifactIntegrityError("Candidate bundles changed during selection publication")
        try:
            os.rename(stage, destination)
        except FileExistsError:
            return verify_frozen_selection(root, selection_id, artifact_root=artifact_root)
        descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    return verify_frozen_selection(root, selection_id, artifact_root=artifact_root)
