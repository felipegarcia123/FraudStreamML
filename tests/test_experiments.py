from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import pytest

import fraudstream_ml.experiments as experiments
from fraudstream_ml.contracts import SOURCE_COLUMNS
from fraudstream_ml.experiment_metrics import evaluate_scores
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
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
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
    assert Path(report["artifacts"]["model_path"]).is_file()
    assert Path(report["artifacts"]["report_path"]).is_file()
    assert Path(report["artifacts"]["model_path"]).parent.parent.name == "models"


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
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
    )

    assert set(requested_splits) == {"train", "validation"}
    assert "test" not in requested_splits
    assert report["training"]["rows_used"] == 4
    assert report["validation"]["complete"] is True
    artifact = pickle.loads(Path(report["artifacts"]["model_path"]).read_bytes())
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
