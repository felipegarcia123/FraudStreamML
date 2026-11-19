import csv
from pathlib import Path

import pytest
from pandera.errors import SchemaErrors

from fraudstream_ml.profiling import profile_csv

CSV_COLUMNS = [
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
]


def write_sample_csv(path: Path) -> None:
    rows = [
        [1, "PAYMENT", 10.5, "C1", 100.0, 89.5, "M1", 0.0, 0.0, 0, 0],
        [1, "TRANSFER", 20.0, "C2", 80.0, 60.0, "C3", 2.0, 22.0, 1, 0],
        [2, "CASH_OUT", 5.0, "C4", 10.0, 5.0, "C5", 1.0, 6.0, 0, 0],
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)


def test_profile_csv_aggregates_across_chunks(tmp_path: Path) -> None:
    source = tmp_path / "sample.csv"
    write_sample_csv(source)

    report = profile_csv(source, chunksize=1)

    assert report["row_count"] == 3
    assert report["column_count"] == 11
    assert report["missing_value_count"] == 0
    assert report["isFraud"]["counts"] == {"0": 2, "1": 1}
    assert report["transaction_type_counts"]["TRANSFER"] == 1
    assert report["amount"] == {"min": 5.0, "max": 20.0, "mean": pytest.approx(35.5 / 3)}
    assert report["step_coverage"]["min"] == 1
    assert report["step_coverage"]["max"] == 2
    assert report["step_coverage"]["distinct_steps"] == 2
    assert report["step_coverage"]["distribution"] == [
        {"step": 1, "transaction_count": 2, "fraud_count": 1, "fraud_rate": 0.5},
        {"step": 2, "transaction_count": 1, "fraud_count": 0, "fraud_rate": 0.0},
    ]


def test_profile_rejects_non_positive_chunk_size(tmp_path: Path) -> None:
    source = tmp_path / "sample.csv"
    write_sample_csv(source)

    with pytest.raises(ValueError, match="chunksize"):
        profile_csv(source, chunksize=0)


def test_profile_fails_on_invalid_source_rows(tmp_path: Path) -> None:
    source = tmp_path / "invalid.csv"
    write_sample_csv(source)
    content = source.read_text(encoding="utf-8").replace(",TRANSFER,", ",UNKNOWN,")
    source.write_text(content, encoding="utf-8")

    with pytest.raises(SchemaErrors):
        profile_csv(source, chunksize=2)
