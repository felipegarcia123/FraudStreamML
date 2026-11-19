import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from fraudstream_ml.contracts import (
    BALANCE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    INFERENCE_FEATURE_COLUMNS,
    INFERENCE_FEATURE_SCHEMA,
    SOURCE_COLUMNS,
    SOURCE_DATASET_SCHEMA,
    TARGET_COLUMN,
    select_inference_features,
)


@pytest.fixture
def source_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": pd.Series([1, 2], dtype="int64"),
            "type": ["PAYMENT", "TRANSFER"],
            "amount": pd.Series([10.5, 20.0], dtype="float64"),
            "nameOrig": ["C1", "C2"],
            "oldbalanceOrg": pd.Series([100.0, 80.0], dtype="float64"),
            "newbalanceOrig": pd.Series([89.5, 60.0], dtype="float64"),
            "nameDest": ["M1", "C3"],
            "oldbalanceDest": pd.Series([0.0, 2.0], dtype="float64"),
            "newbalanceDest": pd.Series([0.0, 22.0], dtype="float64"),
            "isFraud": pd.Series([0, 1], dtype="int64"),
            "isFlaggedFraud": pd.Series([0, 0], dtype="int64"),
        }
    )


def test_source_schema_accepts_all_eleven_columns(source_frame: pd.DataFrame) -> None:
    validated = SOURCE_DATASET_SCHEMA.validate(source_frame)

    assert tuple(validated.columns) == SOURCE_COLUMNS
    assert len(validated.columns) == 11


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("step", [0, 2]),
        ("type", ["PAYMENT", "UNKNOWN"]),
        ("amount", [10.5, -1.0]),
        ("amount", [10.5, None]),
        ("isFraud", [0, 2]),
        ("isFlaggedFraud", [0, -1]),
        ("nameOrig", ["", "C2"]),
    ],
)
def test_source_schema_rejects_invalid_values(
    source_frame: pd.DataFrame, column: str, values: list[object]
) -> None:
    source_frame[column] = values

    with pytest.raises(SchemaError):
        SOURCE_DATASET_SCHEMA.validate(source_frame)


def test_source_schema_rejects_missing_or_extra_columns(source_frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaError):
        SOURCE_DATASET_SCHEMA.validate(source_frame.drop(columns="nameDest"))

    source_frame["unexpected"] = 1
    with pytest.raises(SchemaErrors):
        SOURCE_DATASET_SCHEMA.validate(source_frame)


def test_inference_features_exclude_target_balances_and_policy(
    source_frame: pd.DataFrame,
) -> None:
    features = select_inference_features(source_frame)

    assert tuple(features.columns) == INFERENCE_FEATURE_COLUMNS
    assert TARGET_COLUMN not in features
    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(features.columns)
    assert set(BALANCE_COLUMNS).isdisjoint(features.columns)
    assert tuple(INFERENCE_FEATURE_SCHEMA.columns) == INFERENCE_FEATURE_COLUMNS


def test_feature_selector_requires_the_allowlisted_fields() -> None:
    with pytest.raises(ValueError, match="Missing inference feature columns"):
        select_inference_features(pd.DataFrame({"step": [1], "amount": [2.0]}))
