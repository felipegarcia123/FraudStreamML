"""Data contracts for the PaySim source file and inference inputs."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

SOURCE_COLUMNS = (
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
)
SOURCE_SCHEMA_VERSION = "paysim_source_v1"

TRANSACTION_TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN")
BALANCE_COLUMNS = (
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)
TARGET_COLUMN = "isFraud"
POLICY_SIGNAL_COLUMN = "isFlaggedFraud"

# Conservative initial inference allowlist. Identifiers, balances, labels, and
# policy outputs stay outside the feature contract pending separate review.
INFERENCE_FEATURE_COLUMNS = ("step", "type", "amount")
FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {TARGET_COLUMN, POLICY_SIGNAL_COLUMN, *BALANCE_COLUMNS, "nameOrig", "nameDest"}
)

_NON_EMPTY_STRING = pa.Check(lambda values: values.str.len() > 0)

SOURCE_DATASET_SCHEMA = pa.DataFrameSchema(
    {
        "step": pa.Column(int, pa.Check.ge(1), nullable=False),
        "type": pa.Column(str, pa.Check.isin(TRANSACTION_TYPES), nullable=False),
        "amount": pa.Column(float, pa.Check.ge(0), nullable=False),
        "nameOrig": pa.Column(str, _NON_EMPTY_STRING, nullable=False),
        "oldbalanceOrg": pa.Column(float, pa.Check.ge(0), nullable=False),
        "newbalanceOrig": pa.Column(float, pa.Check.ge(0), nullable=False),
        "nameDest": pa.Column(str, _NON_EMPTY_STRING, nullable=False),
        "oldbalanceDest": pa.Column(float, pa.Check.ge(0), nullable=False),
        "newbalanceDest": pa.Column(float, pa.Check.ge(0), nullable=False),
        TARGET_COLUMN: pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        POLICY_SIGNAL_COLUMN: pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,
    ordered=True,
    unique_column_names=True,
    name=SOURCE_SCHEMA_VERSION,
)

INFERENCE_FEATURE_SCHEMA = pa.DataFrameSchema(
    {
        "step": pa.Column(int, pa.Check.ge(1), nullable=False),
        "type": pa.Column(str, pa.Check.isin(TRANSACTION_TYPES), nullable=False),
        "amount": pa.Column(float, pa.Check.ge(0), nullable=False),
    },
    strict=True,
    ordered=True,
    unique_column_names=True,
    name="paysim_inference_features_v1",
)


def select_inference_features(source: pd.DataFrame) -> pd.DataFrame:
    """Return only the allowlisted inference columns and validate their contract."""
    missing = [column for column in INFERENCE_FEATURE_COLUMNS if column not in source.columns]
    if missing:
        raise ValueError(f"Missing inference feature columns: {missing}")

    features = source.loc[:, INFERENCE_FEATURE_COLUMNS].copy()
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(features.columns)
    if leaked:  # Guard the allowlist if it is changed in a future edit.
        raise ValueError(f"Forbidden inference columns selected: {sorted(leaked)}")

    return INFERENCE_FEATURE_SCHEMA.validate(features, lazy=True)
