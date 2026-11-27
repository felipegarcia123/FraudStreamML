"""Deterministic, leakage-safe PaySim feature transforms and streaming batches."""

from __future__ import annotations

import hashlib
import math
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import pandas as pd

from fraudstream_ml.contracts import (
    FORBIDDEN_FEATURE_COLUMNS,
    INFERENCE_FEATURE_COLUMNS,
    INFERENCE_FEATURE_SCHEMA,
    SOURCE_DATASET_SCHEMA,
    SOURCE_SCHEMA_VERSION,
    TARGET_COLUMN,
    TRANSACTION_TYPES,
)
from fraudstream_ml.profiling import CSV_DTYPES, DEFAULT_CHUNK_SIZE
from fraudstream_ml.snapshots import verify_snapshot

DEFAULT_FEATURE_CHUNK_SIZE = DEFAULT_CHUNK_SIZE
VALID_SPLITS = ("train", "validation", "test")


class UnknownCategoryError(ValueError):
    """Raised instead of silently encoding an unseen transaction type as all zeros."""


@dataclass(frozen=True)
class FeatureConfig:
    feature_version: str
    source_schema_version: str
    allowed_input_columns: tuple[str, ...]
    type_categories: tuple[str, ...]
    unknown_type_policy: str
    amount_transform: str
    amount_dtype: str
    type_encoding: str
    variant: str
    include_step: bool
    temporal_partitions: tuple[tuple[str, int, int], ...]
    sha256: str

    @property
    def output_columns(self) -> tuple[str, ...]:
        prefix = ("step",) if self.include_step else ()
        type_columns = tuple(f"type__{category.lower()}" for category in self.type_categories)
        return (*prefix, "amount", *type_columns)


@dataclass(frozen=True)
class FeatureBatch:
    """One bounded batch with X, y, and source provenance kept separate."""

    X: pd.DataFrame
    y: pd.Series
    source_record_numbers: pd.Series
    steps: pd.Series
    snapshot_id: str
    source_schema_version: str
    feature_version: str
    feature_config_sha256: str
    variant: str
    split: str | None


def load_feature_config(
    config_path: str | Path | None = None,
    *,
    variant: str = "with_step",
) -> FeatureConfig:
    """Load and validate a versioned, fixed feature configuration."""
    raw_config = (
        files("fraudstream_ml").joinpath("configs", "features_v1.toml").read_bytes()
        if config_path is None
        else Path(config_path).read_bytes()
    )
    parsed = tomllib.loads(raw_config.decode("utf-8"))
    variants = parsed.get("variants", {})
    if variant not in variants:
        raise ValueError(f"Unknown feature variant {variant!r}; expected one of {sorted(variants)}")

    allowed = tuple(parsed.get("allowed_input_columns", ()))
    categories = tuple(parsed.get("type_categories", ()))
    if allowed != INFERENCE_FEATURE_COLUMNS:
        raise ValueError(
            f"Feature allowlist must remain exactly {INFERENCE_FEATURE_COLUMNS}; got {allowed}"
        )
    if len(categories) != len(set(categories)) or set(categories) != set(TRANSACTION_TYPES):
        raise ValueError("Configured type categories must contain each contract category once")
    if parsed.get("source_schema_version") != SOURCE_SCHEMA_VERSION:
        raise ValueError("Feature config source schema version does not match the data contract")
    if parsed.get("unknown_type_policy") != "error":
        raise ValueError("Unknown type values must be rejected explicitly")
    if parsed.get("type_encoding") != "fixed_one_hot":
        raise ValueError("Only fixed one-hot encoding is supported in this feature version")
    if parsed.get("amount_transform") != "identity" or parsed.get("amount_dtype") != "float64":
        raise ValueError("Feature v1 preserves amount as float64 without data-fitted scaling")

    partition_entries = parsed.get("temporal_partitions", {})
    partitions: list[tuple[str, int, int]] = []
    for split in VALID_SPLITS:
        entry = partition_entries.get(split)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing temporal partition {split!r}")
        lower = entry.get("step_min")
        upper = entry.get("step_max")
        if not isinstance(lower, int) or not isinstance(upper, int) or lower > upper:
            raise ValueError(f"Invalid step bounds for temporal partition {split!r}")
        partitions.append((split, lower, upper))
    for previous, current in zip(partitions, partitions[1:], strict=False):
        if current[1] != previous[2] + 1:
            raise ValueError("Temporal partitions must be contiguous and non-overlapping")

    include_step = variants[variant].get("include_step")
    if not isinstance(include_step, bool):
        raise ValueError(f"Variant {variant!r} must declare include_step as a boolean")

    return FeatureConfig(
        feature_version=str(parsed["feature_version"]),
        source_schema_version=SOURCE_SCHEMA_VERSION,
        allowed_input_columns=allowed,
        type_categories=categories,
        unknown_type_policy="error",
        amount_transform="identity",
        amount_dtype="float64",
        type_encoding="fixed_one_hot",
        variant=variant,
        include_step=include_step,
        temporal_partitions=tuple(partitions),
        sha256=hashlib.sha256(raw_config).hexdigest(),
    )


def split_for_step(
    step: int,
    partitions: tuple[tuple[str, int, int], ...],
) -> str | None:
    """Return the one configured temporal split containing a simulated step."""
    matches = [name for name, lower, upper in partitions if lower <= step <= upper]
    if len(matches) > 1:
        raise ValueError(f"Step {step} belongs to overlapping temporal partitions: {matches}")
    return matches[0] if matches else None


def transform_features(source: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Apply fixed transforms shared by snapshot batches and inference inputs."""
    if not source.columns.is_unique:
        raise ValueError("Input feature columns must be unique")
    missing = [column for column in config.allowed_input_columns if column not in source.columns]
    if missing:
        raise ValueError(f"Missing allowed feature columns: {missing}")

    raw_features = source.loc[:, config.allowed_input_columns].copy()
    unknown_types = sorted(
        {
            str(value)
            for value in raw_features["type"].dropna().unique()
            if value not in config.type_categories
        }
    )
    if raw_features["type"].isna().any() or unknown_types:
        raise UnknownCategoryError(
            f"Unknown or missing transaction type values: {unknown_types or ['<missing>']}"
        )

    try:
        raw_features["amount"] = pd.to_numeric(raw_features["amount"], errors="raise").astype(
            "float64"
        )
    except (TypeError, ValueError) as error:
        raise ValueError("amount must contain numeric values convertible to float64") from error
    if not raw_features["amount"].map(math.isfinite).all():
        raise ValueError("amount must contain only finite values")

    validated = INFERENCE_FEATURE_SCHEMA.validate(raw_features, lazy=True)
    output = pd.DataFrame(index=validated.index)
    if config.include_step:
        output["step"] = validated["step"].astype("int64")
    output["amount"] = validated["amount"].astype(config.amount_dtype)
    for category in config.type_categories:
        output[f"type__{category.lower()}"] = (validated["type"] == category).astype("uint8")

    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(output.columns)
    if leaked:
        raise RuntimeError(f"Forbidden features selected: {sorted(leaked)}")
    if tuple(output.columns) != config.output_columns:
        raise RuntimeError("Transformed feature columns differ from the configured schema")
    return output


def iter_snapshot_batches(
    snapshot_path: str | Path,
    config: FeatureConfig,
    *,
    chunksize: int = DEFAULT_FEATURE_CHUNK_SIZE,
    split: str | None = None,
) -> Iterator[FeatureBatch]:
    """Yield transformed snapshot batches without materializing a dataset copy.

    A split filter still uses source ``step`` for selection when the feature variant
    excludes ``step`` from X. Selecting separate splits entails one streaming pass
    per requested split; no transform is fitted on validation or test.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")
    if split is not None and split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {VALID_SPLITS}")

    manifest = verify_snapshot(snapshot_path)
    if manifest["dataset"]["schema_version"] != config.source_schema_version:
        raise ValueError("Snapshot schema version does not match the feature config")
    artifact_path = Path(snapshot_path) / manifest["artifact"]["file_name"]
    start_record_number = 1
    partition = next(
        ((lower, upper) for name, lower, upper in config.temporal_partitions if name == split),
        None,
    )

    chunks = pd.read_csv(
        artifact_path,
        compression="gzip",
        chunksize=chunksize,
        dtype=CSV_DTYPES,
    )
    for source_chunk in chunks:
        validated = SOURCE_DATASET_SCHEMA.validate(source_chunk, lazy=True)
        record_numbers = pd.Series(
            range(start_record_number, start_record_number + len(validated)),
            index=validated.index,
            name="source_record_number",
            dtype="int64",
        )
        start_record_number += len(validated)

        selected = validated
        selected_record_numbers = record_numbers
        if partition is not None:
            lower, upper = partition
            mask = validated["step"].between(lower, upper)
            selected = validated.loc[mask]
            selected_record_numbers = record_numbers.loc[mask]
        if selected.empty:
            continue

        X = transform_features(selected, config).reset_index(drop=True)
        y = selected[TARGET_COLUMN].astype("int8").rename(TARGET_COLUMN).reset_index(drop=True)
        steps = selected["step"].astype("int64").rename("step").reset_index(drop=True)
        source_ids = selected_record_numbers.reset_index(drop=True)
        yield FeatureBatch(
            X=X,
            y=y,
            source_record_numbers=source_ids,
            steps=steps,
            snapshot_id=manifest["snapshot_id"],
            source_schema_version=config.source_schema_version,
            feature_version=config.feature_version,
            feature_config_sha256=config.sha256,
            variant=config.variant,
            split=split,
        )

    actual_rows = start_record_number - 1
    if actual_rows != manifest["dataset"]["row_count"]:
        raise ValueError(
            f"Snapshot manifest declares {manifest['dataset']['row_count']} rows, "
            f"but feature reader found {actual_rows}"
        )
