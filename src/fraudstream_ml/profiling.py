"""Chunked profiling of the PaySim source CSV."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from fraudstream_ml.contracts import SOURCE_COLUMNS, SOURCE_DATASET_SCHEMA, TRANSACTION_TYPES

DEFAULT_CHUNK_SIZE = 100_000
CSV_DTYPES = {
    "step": "int64",
    "type": "object",
    "amount": "float64",
    "nameOrig": "object",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "object",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int64",
    "isFlaggedFraud": "int64",
}


def profile_csv(path: str | Path, chunksize: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    """Validate and summarize a CSV one chunk at a time.

    The returned dictionary contains only aggregate statistics and per-step
    counts; transaction rows are not retained between chunks.
    """
    source_path = Path(path)
    if chunksize < 1:
        raise ValueError("chunksize must be greater than zero")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    row_count = 0
    amount_sum = 0.0
    amount_min: float | None = None
    amount_max: float | None = None
    missing_values = Counter({column: 0 for column in SOURCE_COLUMNS})
    fraud_counts = Counter({0: 0, 1: 0})
    policy_counts = Counter({0: 0, 1: 0})
    fraud_policy_crosstab = Counter({(fraud, policy): 0 for fraud in (0, 1) for policy in (0, 1)})
    type_counts = Counter({transaction_type: 0 for transaction_type in TRANSACTION_TYPES})
    step_counts: Counter[int] = Counter()
    fraud_by_step: Counter[int] = Counter()
    source_dtypes: dict[str, str] | None = None

    chunks = pd.read_csv(source_path, chunksize=chunksize, dtype=CSV_DTYPES)
    for chunk in chunks:
        if tuple(chunk.columns) != SOURCE_COLUMNS:
            # The schema also checks this, with a Pandera error that includes details.
            SOURCE_DATASET_SCHEMA.validate(chunk, lazy=True)
        missing_values.update(chunk.isna().sum().astype(int).to_dict())
        validated = SOURCE_DATASET_SCHEMA.validate(chunk, lazy=True)

        if source_dtypes is None:
            source_dtypes = {column: str(dtype) for column, dtype in validated.dtypes.items()}

        row_count += len(validated)
        amount_min_chunk = float(validated["amount"].min())
        amount_max_chunk = float(validated["amount"].max())
        amount_min = amount_min_chunk if amount_min is None else min(amount_min, amount_min_chunk)
        amount_max = amount_max_chunk if amount_max is None else max(amount_max, amount_max_chunk)
        amount_sum += float(validated["amount"].sum())

        fraud_counts.update(validated["isFraud"].value_counts().astype(int).to_dict())
        policy_counts.update(validated["isFlaggedFraud"].value_counts().astype(int).to_dict())
        crosstab = pd.crosstab(validated["isFraud"], validated["isFlaggedFraud"])
        for fraud in (0, 1):
            for policy in (0, 1):
                fraud_policy_crosstab[(fraud, policy)] += int(
                    crosstab.at[fraud, policy]
                    if fraud in crosstab.index and policy in crosstab.columns
                    else 0
                )

        type_counts.update(validated["type"].value_counts().astype(int).to_dict())
        grouped_steps = validated.groupby("step")["isFraud"].agg(
            transaction_count="size", fraud_count="sum"
        )
        for step, counts in grouped_steps.iterrows():
            step_number = int(step)
            step_counts[step_number] += int(counts["transaction_count"])
            fraud_by_step[step_number] += int(counts["fraud_count"])

    if row_count == 0 or source_dtypes is None:
        raise ValueError("The CSV contains no transaction rows")

    step_min = min(step_counts)
    step_max = max(step_counts)
    per_step = [
        {
            "step": step,
            "transaction_count": step_counts[step],
            "fraud_count": fraud_by_step[step],
            "fraud_rate": fraud_by_step[step] / step_counts[step],
        }
        for step in sorted(step_counts)
    ]

    return {
        "source_file": source_path.name,
        "source_size_bytes": source_path.stat().st_size,
        "contract": "paysim_source_v1",
        "chunksize": chunksize,
        "row_count": row_count,
        "column_count": len(SOURCE_COLUMNS),
        "columns": list(SOURCE_COLUMNS),
        "dtypes": source_dtypes,
        "missing_values_by_column": dict(missing_values),
        "missing_value_count": sum(missing_values.values()),
        "isFraud": {
            "counts": {str(label): fraud_counts[label] for label in (0, 1)},
            "fraud_rate": fraud_counts[1] / row_count,
        },
        "isFlaggedFraud": {
            "counts": {str(label): policy_counts[label] for label in (0, 1)},
            "fraud_policy_crosstab": {
                f"isFraud={fraud},isFlaggedFraud={policy}": fraud_policy_crosstab[(fraud, policy)]
                for fraud in (0, 1)
                for policy in (0, 1)
            },
        },
        "transaction_type_counts": dict(type_counts),
        "amount": {
            "min": amount_min,
            "max": amount_max,
            "mean": amount_sum / row_count,
        },
        "step_coverage": {
            "min": step_min,
            "max": step_max,
            "distinct_steps": len(step_counts),
            "missing_steps": [
                step for step in range(step_min, step_max + 1) if step not in step_counts
            ],
            "distribution": per_step,
        },
    }
