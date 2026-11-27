from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import subprocess
from pathlib import Path

import pytest

import fraudstream_ml.experiments as experiments
from fraudstream_ml.contracts import SOURCE_COLUMNS
from fraudstream_ml.experiment_metrics import evaluate_scores
from fraudstream_ml.experiment_store import (
    REPRODUCIBILITY_FILES,
    ArtifactIntegrityError,
    PublicationConflict,
    audit_artifact_store,
    begin_staging,
    build_experiment_identity,
    git_provenance,
    list_incomplete_staging,
    publish_bundle,
    rebuild_leaderboard,
    verify_bundle,
    verify_legacy_report,
)
from fraudstream_ml.experiments import (
    MemoryBudgetRequired,
    candidate_catalog,
    load_experiment_catalog,
    register_baseline_artifact,
    run_experiment,
)
from fraudstream_ml.snapshots import create_snapshot


def _small_snapshot(directory: Path) -> Path:
    source = directory / "experiment_source.csv"
    rows = [
        (1, 10.0, 0),
        (1, 20.0, 1),
        (520, 30.0, 0),
        (520, 40.0, 1),
        (521, 50.0, 0),
        (521, 60.0, 1),
        (631, 70.0, 0),
        (631, 80.0, 1),
        (632, 100_000.0, 1),
    ]
    with source.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(SOURCE_COLUMNS)
        for index, (step, amount, fraud) in enumerate(rows):
            writer.writerow(
                [
                    step,
                    "TRANSFER" if fraud else "PAYMENT",
                    amount,
                    f"C{index}",
                    1_000_000.0,
                    1_000_000.0 - amount,
                    f"M{index}",
                    0.0,
                    amount,
                    fraud,
                    0,
                ]
            )
    return create_snapshot(source, directory / "snapshots", chunksize=3).path


def test_catalog_registers_sklearn_candidates_and_optional_extensions() -> None:
    catalog = load_experiment_catalog()

    assert catalog.version == "fraudstream_experiments_v1"
    assert set(catalog.candidates) == {
        "sgd_logistic",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
        "xgboost",
        "lightgbm",
        "catboost",
    }
    optional = {row["candidate_id"]: row for row in candidate_catalog()}
    assert optional["xgboost"]["enabled"] is False
    assert optional["lightgbm"]["enabled"] is False
    assert optional["catboost"]["enabled"] is False


def test_runner_pilot_uses_train_only_and_full_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _small_snapshot(tmp_path)
    requested_splits: list[str] = []
    original_iterator = experiments.iter_snapshot_batches

    def tracked_iterator(*args: object, **kwargs: object):
        requested_splits.append(str(kwargs["split"]))
        yield from original_iterator(*args, **kwargs)

    monkeypatch.setattr(experiments, "iter_snapshot_batches", tracked_iterator)
    report = run_experiment(
        snapshot,
        "decision_tree",
        feature_variant="without_step",
        mode="pilot_train",
        seed=17,
        pilot_train_rows=3,
        chunksize=2,
        artifact_root=tmp_path / "artifacts",
    )

    assert set(requested_splits) == {"train", "validation"}
    assert "test" not in requested_splits
    assert report["selection"]["official_comparison_eligible"] is False
    assert report["training"]["rows_available"] == 4
    assert report["training"]["rows_used"] == 3
    assert report["training"]["class_counts_used"] == {"0": 2, "1": 1}
    assert report["validation"] == {"split": "validation", "complete": True, "rows": 4}
    assert report["metrics"]["rows"] == 4
    assert report["snapshot"]["snapshot_id"] == snapshot.name
    bundle = tmp_path / "artifacts" / report["artifacts"]["bundle_path"]
    assert (bundle / "model.pkl").is_file()
    assert (bundle / "report.json").is_file()
    assert (bundle / "reproduction.json").is_file()
    assert (bundle / "manifest.json").is_file()
    assert verify_bundle(bundle)["report"]["experiment_id"] == report["experiment_id"]
    assert report["selection"]["official_comparison_eligible"] is False
    assert (
        report["reproducibility"]["reproducible_clean"]
        is report["reproducibility"]["git"]["reproducible_clean"]
    )
    assert report["reproducibility"]["git"]["commit"]
    assert set(REPRODUCIBILITY_FILES).issubset(report["reproducibility"]["source_sha256"])


def test_cli_default_relative_artifact_root_publishes_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _small_snapshot(tmp_path)
    monkeypatch.chdir(tmp_path)

    report = run_experiment(
        snapshot,
        "decision_tree",
        feature_variant="without_step",
        mode="pilot_train",
        pilot_train_rows=50_000,
        seed=42,
        chunksize=10_000,
        artifact_root=Path("artifacts/experiments"),
    )

    bundle = tmp_path / "artifacts/experiments" / "runs" / report["run_id"]
    assert report["artifacts"]["bundle_path"] == f"runs/{report['run_id']}"
    assert verify_bundle(bundle)["report"]["run_id"] == report["run_id"]


def test_relative_artifact_root_from_project_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _small_snapshot(tmp_path)
    project_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(project_root)
    relative_root = Path(os.path.relpath(tmp_path / "project-relative-store", project_root))

    report = run_experiment(
        snapshot,
        "decision_tree",
        mode="pilot_train",
        seed=43,
        pilot_train_rows=3,
        chunksize=2,
        artifact_root=relative_root,
    )

    canonical_root = (project_root / relative_root).resolve()
    bundle = canonical_root / "runs" / report["run_id"]
    assert bundle.is_dir()
    assert verify_bundle(bundle)["report"]["experiment_id"] == report["experiment_id"]


def test_full_materialized_candidate_requires_explicit_memory_budget() -> None:
    with pytest.raises(MemoryBudgetRequired, match="explicit --max-memory-mib"):
        run_experiment("snapshot-not-opened", "decision_tree", mode="full_train")


def test_shared_metrics_use_scores_and_stable_tie_order() -> None:
    metrics = evaluate_scores([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5], recall_at_k=2)

    assert metrics["average_precision"] == pytest.approx(0.5)
    assert metrics["constant_predictor_average_precision"] == pytest.approx(0.5)
    assert metrics["recall_at_k"]["positive_rows_in_top_k"] == 1
    assert metrics["recall_at_k"]["recall"] == 0.5
    assert metrics["recall_at_k"]["tie_order"] == "stable_source_order"


def test_full_incremental_scaler_is_fit_on_train_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _small_snapshot(tmp_path)
    requested_splits: list[str] = []
    original_iterator = experiments.iter_snapshot_batches

    def tracked_iterator(*args: object, **kwargs: object):
        requested_splits.append(str(kwargs["split"]))
        yield from original_iterator(*args, **kwargs)

    monkeypatch.setattr(experiments, "iter_snapshot_batches", tracked_iterator)
    report = run_experiment(
        snapshot,
        "sgd_logistic",
        feature_variant="without_step",
        mode="full_train",
        seed=17,
        chunksize=2,
        artifact_root=tmp_path / "artifacts",
    )

    assert set(requested_splits) == {"train", "validation"}
    assert "test" not in requested_splits
    assert report["training"]["rows_used"] == 4
    assert report["validation"]["complete"] is True
    assert (
        report["selection"]["official_comparison_eligible"]
        is report["reproducibility"]["reproducible_clean"]
    )
    bundle = tmp_path / "artifacts" / report["artifacts"]["bundle_path"]
    artifact = pickle.loads((bundle / "model.pkl").read_bytes())
    amount_index = artifact["feature_columns"].index("amount")
    assert artifact["scaler"].mean_[0] == pytest.approx(25.0)
    assert artifact["feature_columns"][amount_index] == "amount"


def test_pilot_size_cannot_exceed_versioned_limit() -> None:
    limit = load_experiment_catalog().pilot_train_rows
    with pytest.raises(ValueError, match="versioned limit"):
        run_experiment(
            "snapshot-not-opened",
            "decision_tree",
            mode="pilot_train",
            pilot_train_rows=limit + 1,
        )


def test_existing_baseline_import_does_not_retrain(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "artifact_format": "fraudstream_linear_baseline_v1",
                "selection": {"selected_variant": "without_step"},
                "hyperparameters": {"estimator": "SGDClassifier", "loss": "log_loss"},
                "validation": {
                    "without_step": {
                        "rows": 191147,
                        "average_precision": 0.089,
                        "recall_at_k": {"requested_k": 1000, "recall": 0.13},
                    }
                },
                "reproducibility": {
                    "snapshot_id": "abc",
                    "feature_config_sha256": "feature-hash",
                    "random_seed": 42,
                    "chunksize": 50000,
                },
                "training": {"rows_trained": 6082007},
            }
        ),
        encoding="utf-8",
    )
    leaderboard_path = tmp_path / "leaderboard.json"

    leaderboard = register_baseline_artifact(baseline_path, leaderboard_path)

    assert len(leaderboard["runs"]) == 1
    entry = leaderboard["runs"][0]
    assert entry["candidate_id"] == "sgd_logistic"
    assert entry["source"] == "imported_baseline_artifact"
    assert entry["official_comparison_eligible"] is True
    assert entry["average_precision"] == 0.089
    assert json.loads(leaderboard_path.read_text(encoding="utf-8")) == leaderboard


def test_same_experiment_creates_independent_immutable_runs(tmp_path: Path) -> None:
    snapshot = _small_snapshot(tmp_path)
    first = run_experiment(
        snapshot,
        "decision_tree",
        mode="pilot_train",
        seed=23,
        pilot_train_rows=3,
        chunksize=2,
        artifact_root=tmp_path / "artifacts",
    )
    second = run_experiment(
        snapshot,
        "decision_tree",
        mode="pilot_train",
        seed=23,
        pilot_train_rows=3,
        chunksize=2,
        artifact_root=tmp_path / "artifacts",
    )

    assert first["experiment_id"] == second["experiment_id"]
    assert first["run_id"] != second["run_id"]
    first_bundle = tmp_path / "artifacts" / first["artifacts"]["bundle_path"]
    second_bundle = tmp_path / "artifacts" / second["artifacts"]["bundle_path"]
    assert (first_bundle / "model.pkl").read_bytes() == (second_bundle / "model.pkl").read_bytes()
    leaderboard = json.loads((tmp_path / "artifacts" / "leaderboard.json").read_text())
    assert len(leaderboard["runs"]) == 2
    assert all(not row["official_comparison_eligible"] for row in leaderboard["runs"])
    rebuilt = rebuild_leaderboard(tmp_path / "artifacts")
    assert {row["run_id"] for row in rebuilt["runs"]} == {
        first["run_id"],
        second["run_id"],
    }


def _minimal_reproduction(tmp_path: Path) -> tuple[str, dict[str, object]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "code.py").write_text("v1", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("lock-v1", encoding="utf-8")
    experiment_id, reproduction = build_experiment_identity(
        {
            "candidate": "unit",
            "snapshot": {"snapshot_id": "snapshot-unit"},
            "features": {"config_sha256": "feature-hash"},
        },
        repo_root=tmp_path,
        source_paths=("code.py", "uv.lock"),
    )
    reproduction["run_id"] = "a" * 32
    return experiment_id, reproduction


def _publish_minimal_bundle(root: Path, *, run_id: str = "a" * 32) -> Path:
    experiment_id, reproduction = _minimal_reproduction(root / "identity")
    reproduction["run_id"] = run_id
    report = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "candidate": {"id": "unit", "version": "unit_v1", "parameters": {}},
        "snapshot": {"snapshot_id": "snapshot-unit"},
        "selection": {
            "feature_variant": "without_step",
            "mode": "pilot_train",
            "official_comparison_eligible": False,
        },
        "training": {"split": "train", "rows_used": 2},
        "configuration": {
            "feature_config_sha256": "feature-hash",
            "seed": 1,
            "chunksize": 1,
        },
        "validation": {"split": "validation", "complete": True},
        "metrics": {
            "rows": 1,
            "average_precision": 0.5,
            "recall_at_k": {"recall": 0.0},
        },
        "resources": {},
        "reproducibility": {
            "git": reproduction["fingerprint"]["git"],
            "reproducible_clean": reproduction["fingerprint"]["git"]["reproducible_clean"],
        },
        "artifacts": {},
    }
    return publish_bundle(
        root / "artifacts",
        run_id=run_id,
        experiment_id=experiment_id,
        model_payload=b"synthetic-model",
        report=report,
        reproduction=reproduction,
    )


def test_publication_refuses_overwrite_and_verifies_model_and_report(tmp_path: Path) -> None:
    bundle = _publish_minimal_bundle(tmp_path)
    with pytest.raises(PublicationConflict, match="already published"):
        _publish_minimal_bundle(tmp_path)

    model = bundle / "model.pkl"
    model.write_bytes(b"tampered-model")
    with pytest.raises(ArtifactIntegrityError, match="model.pkl"):
        verify_bundle(bundle)
    model.write_bytes(b"synthetic-model")
    report_path = bundle / "report.json"
    report_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="report.json"):
        verify_bundle(bundle)
    rebuilt = rebuild_leaderboard(tmp_path / "artifacts")
    assert rebuilt["runs"] == []
    assert rebuilt["invalid_runs"][0]["run_id"] == "a" * 32


def test_interrupted_staging_is_detectable_and_not_leaderboarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fraudstream_ml.experiment_store as store

    original_verify = store.verify_bundle

    def fail_validation(path: str | Path):
        if Path(path).parent.name == ".staging":
            raise ArtifactIntegrityError("synthetic interruption before publication")
        return original_verify(path)

    monkeypatch.setattr(store, "verify_bundle", fail_validation)
    with pytest.raises(ArtifactIntegrityError, match="synthetic interruption"):
        _publish_minimal_bundle(tmp_path)

    artifacts = tmp_path / "artifacts"
    assert list_incomplete_staging(artifacts)
    leaderboard = rebuild_leaderboard(artifacts)
    assert leaderboard["runs"] == []
    assert leaderboard["incomplete_staging"]


def test_interrupted_training_leaves_a_failed_attempt_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _small_snapshot(tmp_path)

    def stop_before_fit(*args: object, **kwargs: object):
        raise KeyboardInterrupt("synthetic interruption")

    monkeypatch.setattr(experiments, "_sample_train_positions", stop_before_fit)
    artifacts = tmp_path / "artifacts"
    with pytest.raises(KeyboardInterrupt):
        run_experiment(
            snapshot,
            "decision_tree",
            mode="pilot_train",
            seed=31,
            pilot_train_rows=3,
            artifact_root=artifacts,
        )

    audit = audit_artifact_store(artifacts)
    assert audit["valid_published_runs"] == []
    assert len(audit["incomplete_staging"]) == 1
    assert audit["incomplete_staging"][0]["status"] == "failed"


def test_publication_lock_rejects_concurrent_writer(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / ".publish.lock").mkdir()
    with pytest.raises(PublicationConflict, match="lock already exists"):
        _publish_minimal_bundle(tmp_path)


def test_publish_rejects_staging_from_another_artifact_root(tmp_path: Path) -> None:
    experiment_id, reproduction = _minimal_reproduction(tmp_path / "identity")
    run_id = "b" * 32
    outside_stage = begin_staging(
        tmp_path / "outside-store",
        run_id=run_id,
        experiment_id=experiment_id,
        reproduction=reproduction,
    )

    with pytest.raises(ArtifactIntegrityError, match="child of .staging"):
        publish_bundle(
            tmp_path / "intended-store",
            run_id=run_id,
            experiment_id=experiment_id,
            model_payload=b"synthetic-model",
            report={},
            reproduction=reproduction,
            staging_path=outside_stage,
        )

    assert outside_stage.is_dir()


def test_auxiliary_code_and_lock_changes_change_experiment_identity(tmp_path: Path) -> None:
    (tmp_path / "features.py").write_text("feature-v1", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("lock-v1", encoding="utf-8")
    inputs = {"candidate": "unit", "snapshot_id": "snapshot-unit"}
    paths = ("features.py", "uv.lock")
    first, _ = build_experiment_identity(inputs, repo_root=tmp_path, source_paths=paths)

    (tmp_path / "features.py").write_text("feature-v2", encoding="utf-8")
    changed_code, _ = build_experiment_identity(inputs, repo_root=tmp_path, source_paths=paths)
    (tmp_path / "features.py").write_text("feature-v1", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("lock-v2", encoding="utf-8")
    changed_lock, _ = build_experiment_identity(inputs, repo_root=tmp_path, source_paths=paths)

    assert len(first) == 64
    assert changed_code != first
    assert changed_lock != first


def test_dirty_git_state_is_never_marked_reproducible_clean(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Unit Test"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "unit@example.invalid"],
        check=True,
    )
    tracked = tmp_path / "code.py"
    tracked.write_text("committed", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "code.py"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "fixture"], check=True)
    tracked.write_text("dirty secret-like content", encoding="utf-8")

    provenance = git_provenance(tmp_path)

    assert provenance["available"] is True
    assert provenance["dirty"] is True
    assert provenance["reproducible_clean"] is False
    assert len(provenance["dirty_sha256"]) == 64
    assert "dirty secret-like content" not in str(provenance)


def test_legacy_report_verifies_without_promotion(tmp_path: Path) -> None:
    model = tmp_path / "legacy.pkl"
    model.write_bytes(b"legacy-model")
    report = tmp_path / "legacy.json"
    report.write_text(
        json.dumps(
            {
                "run_id": "old-run-id",
                "artifacts": {
                    "model_path": str(model),
                    "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                },
            }
        ),
        encoding="utf-8",
    )

    result = verify_legacy_report(report)

    assert result["verified"] is True
    assert result["legacy"] is True
    assert result["promoted"] is False
