from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

import fraudstream_ml.baseline as baseline
from fraudstream_ml.baseline import (
    _feature_matrix,
    balanced_sample_weights,
    evaluate_scores,
    train_baseline,
)
from fraudstream_ml.contracts import SOURCE_COLUMNS
from fraudstream_ml.features import iter_snapshot_batches, load_feature_config
from fraudstream_ml.snapshots import create_snapshot


def _small_snapshot(directory: Path) -> Path:
    source = directory / "baseline_source.csv"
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


def test_inverse_frequency_weights_balance_class_contributions() -> None:
    weights, class_weights, counts = balanced_sample_weights(np.asarray([0] * 9 + [1]))

    assert counts == {0: 9, 1: 1}
    assert class_weights == pytest.approx({0: 10 / 18, 1: 5.0})
    assert weights[:9].sum() == pytest.approx(weights[9])


def test_validation_metrics_use_prevalence_as_constant_predictor_ap() -> None:
    metrics = evaluate_scores(
        np.asarray([0, 1, 0, 1]),
        np.asarray([0.1, 0.8, 0.4, 0.7]),
        recall_at_k=2,
    )

    assert metrics["prevalence"] == 0.5
    assert metrics["average_precision"] > metrics["prevalence"]
    assert metrics["recall_at_k"]["k_used"] == 2
    assert metrics["recall_at_k"]["positive_rows_in_top_k"] == 2
    assert metrics["confusion_matrix"]["rows_actual_columns_predicted"] == [[2, 0], [0, 2]]


def test_without_step_matrix_excludes_step_from_with_step_batches(tmp_path: Path) -> None:
    snapshot = _small_snapshot(tmp_path)
    with_step = load_feature_config(variant="with_step")
    without_step = load_feature_config(variant="without_step")
    first_batch = next(iter_snapshot_batches(snapshot, with_step, chunksize=4, split="train"))
    scaler = StandardScaler().fit(first_batch.X[["step", "amount"]])

    matrix = _feature_matrix(first_batch, without_step, scaler)

    assert matrix.shape == (4, len(without_step.output_columns))
    assert matrix.shape[1] == len(without_step.output_columns)
    assert "step" not in without_step.output_columns
    assert matrix[:, 0].mean() == pytest.approx(0.0)


def test_train_baseline_is_deterministic_and_never_reads_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = _small_snapshot(tmp_path)
    requested_splits: list[str] = []
    original_iterator = baseline.iter_snapshot_batches

    def tracked_iterator(*args: object, **kwargs: object):
        requested_splits.append(str(kwargs["split"]))
        yield from original_iterator(*args, **kwargs)

    monkeypatch.setattr(baseline, "iter_snapshot_batches", tracked_iterator)
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"

    first = train_baseline(snapshot, first_path, chunksize=2, seed=11)
    second = train_baseline(snapshot, second_path, chunksize=2, seed=11)

    assert set(requested_splits) == {"train", "validation"}
    assert "test" not in requested_splits
    assert first == second
    assert first_path.read_bytes() == second_path.read_bytes()
    assert first["training"]["rows_trained"] == 4
    assert first["training"]["rows_for_scaler_statistics"] == 4
    assert first["training"]["scaler_statistics_source_split"] == "train"
    assert first["model"]["scaler"]["source_split"] == "train"
    assert first["reproducibility"]["test_split_requested"] is False
    assert first["baseline"]["validation_average_precision"] == pytest.approx(
        first["baseline"]["validation_prevalence"]
    )
    assert first["validation"]["with_step"]["rows"] == 4
    assert first["validation"]["without_step"]["rows"] == 4
    assert first["model"]["variant"] == first["selection"]["selected_variant"]
    assert json.loads(first_path.read_text(encoding="utf-8")) == first

    # The large test-only amount must not enter either variant's train-fitted scaler.
    assert first["model"]["scaler"]["mean"][-1] == pytest.approx(25.0)
    assert 100_000.0 not in first["model"]["scaler"]["mean"]
