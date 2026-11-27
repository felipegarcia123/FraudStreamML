from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from fraudstream_ml.contracts import FORBIDDEN_FEATURE_COLUMNS, SOURCE_COLUMNS
from fraudstream_ml.features import (
    UnknownCategoryError,
    iter_snapshot_batches,
    load_feature_config,
    split_for_step,
    transform_features,
)
from fraudstream_ml.snapshots import create_snapshot

SAMPLE_ROWS = [
    [1, "PAYMENT", 10.5, "C1", 100.0, 89.5, "M1", 0.0, 10.5, 0, 0],
    [520, "TRANSFER", 20.0, "C2", 80.0, 60.0, "C3", 2.0, 22.0, 1, 0],
    [521, "CASH_OUT", 5.25, "C4", 30.0, 24.75, "C5", 1.0, 6.25, 0, 1],
    [743, "DEBIT", 7.0, "C6", 20.0, 13.0, "M2", 0.0, 7.0, 0, 0],
]


def _sample_snapshot(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    source_path = directory / "source.csv"
    with source_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(SAMPLE_ROWS)
    return create_snapshot(source_path, directory / "snapshots", chunksize=2).path


def test_feature_variants_have_fixed_order_and_no_forbidden_fields() -> None:
    source = pd.DataFrame(
        {
            "step": [1, 2],
            "type": ["PAYMENT", "CASH_IN"],
            "amount": [1.23, 4.5],
            "isFraud": [0, 1],
            "isFlaggedFraud": [0, 0],
            "oldbalanceOrg": [10.0, 20.0],
            "nameOrig": ["C1", "C2"],
            "nameDest": ["M1", "M2"],
        }
    )
    with_step = load_feature_config(variant="with_step")
    without_step = load_feature_config(variant="without_step")

    transformed = transform_features(source, with_step)
    transformed_without_step = transform_features(source, without_step)

    assert tuple(transformed.columns) == with_step.output_columns
    assert tuple(transformed_without_step.columns) == without_step.output_columns
    assert "step" in transformed and "step" not in transformed_without_step
    assert transformed["amount"].dtype == "float64"
    assert transformed["amount"].tolist() == [1.23, 4.5]
    assert transformed["type__payment"].tolist() == [1, 0]
    assert transformed["type__cash_in"].tolist() == [0, 1]
    shared_columns = [column for column in without_step.output_columns]
    pd.testing.assert_frame_equal(
        transformed.loc[:, shared_columns],
        transformed_without_step,
        check_exact=True,
    )
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(transformed.columns)
    assert "isFraud" not in transformed and "isFlaggedFraud" not in transformed


def test_fixed_category_schema_does_not_depend_on_batch_contents() -> None:
    config = load_feature_config()
    first = transform_features(
        pd.DataFrame({"step": [1], "type": ["PAYMENT"], "amount": [3.0]}), config
    )
    second = transform_features(
        pd.DataFrame({"step": [2], "type": ["DEBIT"], "amount": [4.0]}), config
    )

    assert tuple(first.columns) == tuple(second.columns) == config.output_columns
    assert first.loc[0, "type__cash_in"] == 0
    assert second.loc[0, "type__cash_in"] == 0


def test_amount_from_postgres_decimal_matches_snapshot_float_representation() -> None:
    config = load_feature_config()
    from_snapshot = pd.DataFrame({"step": [1], "type": ["PAYMENT"], "amount": [1.23]})
    from_postgres = pd.DataFrame({"step": [1], "type": ["PAYMENT"], "amount": [Decimal("1.23")]})

    pd.testing.assert_frame_equal(
        transform_features(from_snapshot, config),
        transform_features(from_postgres, config),
        check_exact=True,
    )


def test_unknown_type_is_rejected_instead_of_silently_encoded() -> None:
    config = load_feature_config()
    source = pd.DataFrame({"step": [1], "type": ["NEW_TYPE"], "amount": [3.0]})

    with pytest.raises(UnknownCategoryError, match="NEW_TYPE"):
        transform_features(source, config)


def test_streaming_batches_keep_target_and_provenance_separate(tmp_path: Path) -> None:
    snapshot_path = _sample_snapshot(tmp_path)
    config = load_feature_config(variant="without_step")

    batches = list(
        iter_snapshot_batches(
            snapshot_path,
            config,
            chunksize=2,
            split="validation",
        )
    )

    assert len(batches) == 1
    batch = batches[0]
    assert batch.X.columns.tolist() == list(config.output_columns)
    assert "step" not in batch.X
    assert batch.y.name == "isFraud"
    assert batch.y.tolist() == [0]
    assert batch.steps.tolist() == [521]
    assert batch.source_record_numbers.tolist() == [3]
    assert batch.snapshot_id == snapshot_path.name
    assert batch.source_schema_version == "paysim_source_v1"
    assert batch.feature_version == "fraudstream_features_v1"
    assert batch.feature_config_sha256 == config.sha256
    assert batch.variant == "without_step"
    assert batch.split == "validation"


def test_config_and_transform_are_reproducible() -> None:
    source = pd.DataFrame({"step": [1], "type": ["PAYMENT"], "amount": [1.23]})
    config_one = load_feature_config(variant="with_step")
    config_two = load_feature_config(variant="with_step")

    assert config_one.sha256 == config_two.sha256
    assert config_one.temporal_partitions == (
        ("train", 1, 520),
        ("validation", 521, 631),
        ("test", 632, 743),
    )
    pd.testing.assert_frame_equal(
        transform_features(source, config_one),
        transform_features(source, config_two),
        check_exact=True,
    )


def test_temporal_partition_boundaries_are_exact_and_exclusive() -> None:
    config = load_feature_config()

    assert config.temporal_partitions == (
        ("train", 1, 520),
        ("validation", 521, 631),
        ("test", 632, 743),
    )
    assert split_for_step(520, config.temporal_partitions) == "train"
    assert split_for_step(521, config.temporal_partitions) == "validation"
    assert split_for_step(631, config.temporal_partitions) == "validation"
    assert split_for_step(632, config.temporal_partitions) == "test"
    assert split_for_step(0, config.temporal_partitions) is None
    assert split_for_step(744, config.temporal_partitions) is None


def test_temporal_batches_cover_boundary_rows_once_without_label_leakage(
    tmp_path: Path,
) -> None:
    boundary_rows = [
        [step, "PAYMENT", float(step), f"C{step}", 10.0, 10.0, f"M{step}", 0.0, 0.0, 1, 0]
        for step in (520, 521, 631, 632)
    ]
    source_path = tmp_path / "boundary_source.csv"
    with source_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(SOURCE_COLUMNS)
        writer.writerows(boundary_rows)
    snapshot_path = create_snapshot(source_path, tmp_path / "snapshots", chunksize=2).path
    config = load_feature_config(variant="without_step")

    observed: dict[str, list[tuple[int, int, int]]] = {}
    for split in ("train", "validation", "test"):
        rows: list[tuple[int, int, int]] = []
        for batch in iter_snapshot_batches(snapshot_path, config, chunksize=1, split=split):
            assert batch.snapshot_id == snapshot_path.name
            assert batch.feature_config_sha256 == config.sha256
            assert batch.split == split
            assert "isFraud" not in batch.X.columns
            rows.extend(
                zip(
                    batch.steps.tolist(),
                    batch.source_record_numbers.tolist(),
                    batch.y.tolist(),
                    strict=True,
                )
            )
        observed[split] = rows

    assert observed == {
        "train": [(520, 1, 1)],
        "validation": [(521, 2, 1), (631, 3, 1)],
        "test": [(632, 4, 1)],
    }
    all_ordinals = [record for split_rows in observed.values() for _, record, _ in split_rows]
    assert sorted(all_ordinals) == [1, 2, 3, 4]
    assert len(all_ordinals) == len(set(all_ordinals))


def test_temporal_config_rejects_gaps_and_overlaps(tmp_path: Path) -> None:
    config_path = Path(__file__).parents[1] / "src/fraudstream_ml/configs/features_v1.toml"
    original = config_path.read_text(encoding="utf-8")

    gap_path = tmp_path / "gap.toml"
    gap_path.write_text(original.replace("step_min = 521", "step_min = 522"), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous and non-overlapping"):
        load_feature_config(gap_path)

    overlap_path = tmp_path / "overlap.toml"
    overlap_path.write_text(original.replace("step_min = 521", "step_min = 520"), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous and non-overlapping"):
        load_feature_config(overlap_path)
