from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import fraudstream_ml.batch_scoring as batch_scoring
import fraudstream_ml.serving as serving
from fraudstream_ml.api import create_app
from fraudstream_ml.batch_cli import main as batch_cli_main
from fraudstream_ml.batch_scoring import (
    BatchInputError,
    audit_batch_root,
    run_batch,
    verify_batch,
)
from fraudstream_ml.experiment_store import ArtifactIntegrityError
from fraudstream_ml.features import load_feature_config


class SyntheticScaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values / 100.0


class SyntheticEstimator:
    classes_ = np.asarray([0, 1], dtype=np.int8)

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        score = np.clip(0.2 + matrix[:, 0] * 0.1 + matrix[:, 1] * 0.05, 0.0, 1.0)
        return np.column_stack((1.0 - score, score))


@pytest.fixture
def batch_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    config = load_feature_config(variant="without_step")
    settings = serving.ServingSettings(
        selection_id=serving.EXPECTED_SELECTION_ID,
        artifact_root=tmp_path / "artifacts",
        selection_root=tmp_path / "selections",
    )
    selection_dir = settings.selection_root / settings.selection_id
    selection_dir.mkdir(parents=True)
    (selection_dir / "selection.json").write_text('{"synthetic":true}\n', encoding="utf-8")
    model = serving.FrozenModel(
        estimator=SyntheticEstimator(),
        scaler=SyntheticScaler(),
        feature_config=config,
        threshold=serving.EXPECTED_THRESHOLD,
        selection_id=serving.EXPECTED_SELECTION_ID,
        run_id=serving.EXPECTED_RUN_ID,
        experiment_id="synthetic-experiment-id",
        model_sha256="a" * 64,
    )
    monkeypatch.setattr(batch_scoring, "load_verified_model", lambda _: model)
    return {"settings": settings, "model": model, "tmp_path": tmp_path}


def _write_csv(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(batch_scoring.INPUT_COLUMNS)
        writer.writerows(rows)
    return path


def test_synthetic_example_csv_scores_and_publishes(batch_setup: dict[str, Any]) -> None:
    source = Path("examples/batch/scoring_input_v1.csv")
    result = run_batch(
        source,
        batch_setup["tmp_path"] / "out",
        chunksize=2,
        settings=batch_setup["settings"],
    )

    assert result.rows_scored == 5
    assert not result.reused
    manifest = verify_batch(batch_setup["tmp_path"] / "out", result.batch_id)
    assert manifest["identity"]["input_sha256"] == manifest["input"]["sha256"]
    assert manifest["model"]["selection_id"] == serving.EXPECTED_SELECTION_ID
    assert manifest["model"]["sha256"] == "a" * 64
    assert manifest["features"]["variant"] == "without_step"
    assert manifest["execution"]["chunksize"] == 2
    assert manifest["files"]["predictions.csv"]["sha256"] == result.output_sha256
    with result.output_path.open(encoding="utf-8", newline="") as source_file:
        rows = list(csv.DictReader(source_file))
    assert [row["row_number"] for row in rows] == ["1", "2", "3", "4", "5"]
    assert [row["record_id"] for row in rows] == [f"synthetic-{i:04}" for i in range(1, 6)]
    assert all(row["model_run_id"] == serving.EXPECTED_RUN_ID for row in rows)
    assert all(row["selection_id"] == serving.EXPECTED_SELECTION_ID for row in rows)
    assert "calibrated_probability" not in rows[0]


@pytest.mark.parametrize("content", [b"", b"record_id,type,amount\n"])
def test_empty_csv_is_rejected_and_retained_as_failed_attempt(
    batch_setup: dict[str, Any],
    content: bytes,
) -> None:
    source = batch_setup["tmp_path"] / "empty.csv"
    source.write_bytes(content)
    output_root = batch_setup["tmp_path"] / "empty-out"
    with pytest.raises(BatchInputError):
        run_batch(source, output_root, settings=batch_setup["settings"])
    audit = audit_batch_root(output_root)
    assert audit["published"] == []
    assert audit["staging_attempts"][0]["status"] == "failed"


@pytest.mark.parametrize(
    "rows",
    [
        [("id-1", "UNKNOWN", "1.0")],
        [("id-1", "TRANSFER", "nan")],
        [("id-1", "TRANSFER", "inf")],
        [("id-1", "TRANSFER", "-2.0")],
        [("id-1", "TRANSFER", "not-a-number")],
        [("id-1", "TRANSFER", "1.0"), ("id-1", "PAYMENT", "2.0")],
    ],
)
def test_invalid_transaction_or_duplicate_record_id_is_rejected(
    batch_setup: dict[str, Any],
    rows: list[tuple[str, str, str]],
) -> None:
    source = _write_csv(batch_setup["tmp_path"] / "invalid.csv", rows)
    with pytest.raises(BatchInputError):
        run_batch(
            source,
            batch_setup["tmp_path"] / "invalid-out",
            chunksize=1,
            settings=batch_setup["settings"],
        )


def test_strict_input_schema_rejects_labels_and_policy_signals(batch_setup: dict[str, Any]) -> None:
    source = batch_setup["tmp_path"] / "with-label.csv"
    source.write_text(
        "record_id,type,amount,isFraud,isFlaggedFraud\nid-1,TRANSFER,1.0,1,1\n",
        encoding="utf-8",
    )
    with pytest.raises(BatchInputError, match="header"):
        run_batch(source, batch_setup["tmp_path"] / "label-out", settings=batch_setup["settings"])


def test_different_chunk_sizes_produce_identical_rows_and_distinct_execution_ids(
    batch_setup: dict[str, Any],
) -> None:
    source = _write_csv(
        batch_setup["tmp_path"] / "chunked.csv",
        [(f"id-{i}", "TRANSFER", f"{i + 0.5}") for i in range(17)],
    )
    first = run_batch(
        source,
        batch_setup["tmp_path"] / "chunk-out-2",
        chunksize=2,
        settings=batch_setup["settings"],
    )
    second = run_batch(
        source,
        batch_setup["tmp_path"] / "chunk-out-7",
        chunksize=7,
        settings=batch_setup["settings"],
    )
    assert first.batch_id == second.batch_id
    assert first.execution_id != second.execution_id
    assert first.output_sha256 == second.output_sha256
    assert first.output_path.read_bytes() == second.output_path.read_bytes()


def test_batch_scores_match_http_and_direct_serving(batch_setup: dict[str, Any]) -> None:
    model = batch_setup["model"]
    source = _write_csv(
        batch_setup["tmp_path"] / "http.csv",
        [("id-1", "TRANSFER", "150000.0"), ("id-2", "CASH_OUT", "275.5")],
    )
    output = run_batch(
        source,
        batch_setup["tmp_path"] / "http-out",
        chunksize=2,
        settings=batch_setup["settings"],
    )
    with output.output_path.open(encoding="utf-8", newline="") as result_file:
        batch_rows = list(csv.DictReader(result_file))

    app = create_app(settings=batch_setup["settings"], model_loader=lambda _: model)
    with TestClient(app) as client:
        http_rows = [
            client.post("/v1/score", json={"type": row["type"], "amount": float(row["amount"])})
            for row in batch_rows
        ]
    assert [response.status_code for response in http_rows] == [200, 200]
    for row, response in zip(batch_rows, http_rows, strict=True):
        assert float(row["risk_score"]) == response.json()["risk_score"]
        assert float(row["threshold"]) == serving.EXPECTED_THRESHOLD
        assert row["is_flagged"] == str(response.json()["is_flagged"]).lower()


def test_retry_reuses_verified_publication_without_rescoring(
    batch_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_csv(batch_setup["tmp_path"] / "retry.csv", [("id-1", "PAYMENT", "3.0")])
    output_root = batch_setup["tmp_path"] / "retry-out"
    original = batch_scoring.score_transactions
    calls = 0

    def counting_score(rows: Any, model: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        return original(rows, model)

    monkeypatch.setattr(batch_scoring, "score_transactions", counting_score)
    first = run_batch(source, output_root, settings=batch_setup["settings"])
    first_calls = calls
    second = run_batch(source, output_root, settings=batch_setup["settings"])
    assert second.reused
    assert second.batch_id == first.batch_id
    assert second.execution_id == first.execution_id
    assert calls == first_calls


def test_cli_run_verify_and_audit_commands(
    batch_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _write_csv(batch_setup["tmp_path"] / "cli.csv", [("id-1", "PAYMENT", "3.0")])
    output_root = batch_setup["tmp_path"] / "cli-out"
    monkeypatch.setattr(
        serving.ServingSettings,
        "from_environment",
        classmethod(lambda cls: batch_setup["settings"]),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["run_batch_scoring.py", "run", str(source), str(output_root), "--chunksize", "1"],
    )
    assert batch_cli_main() == 0
    run_result = json.loads(capsys.readouterr().out)
    assert run_result["rows_scored"] == 1
    assert run_result["reused"] is False

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_batch_scoring.py",
            "verify",
            str(output_root),
            run_result["batch_id"],
            "--input-csv",
            str(source),
        ],
    )
    assert batch_cli_main() == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    monkeypatch.setattr("sys.argv", ["run_batch_scoring.py", "audit", str(output_root)])
    assert batch_cli_main() == 0
    audit = json.loads(capsys.readouterr().out)
    assert len(audit["published"]) == 1
    assert audit["staging_attempts"] == []


def test_output_or_manifest_alteration_is_detected(batch_setup: dict[str, Any]) -> None:
    source = _write_csv(batch_setup["tmp_path"] / "alter.csv", [("id-1", "DEBIT", "6.0")])
    output_root = batch_setup["tmp_path"] / "alter-out"
    result = run_batch(source, output_root, settings=batch_setup["settings"])
    result.output_path.write_bytes(result.output_path.read_bytes() + b"tampered\n")
    with pytest.raises(ArtifactIntegrityError):
        verify_batch(output_root, result.batch_id)

    other_root = batch_setup["tmp_path"] / "manifest-out"
    other = run_batch(source, other_root, settings=batch_setup["settings"])
    manifest_path = other.output_path.parent / "manifest.json"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        verify_batch(other_root, other.batch_id)


def test_interrupted_execution_is_identifiable_and_never_published(
    batch_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_csv(batch_setup["tmp_path"] / "interrupt.csv", [("id-1", "CASH_IN", "1.0")])
    output_root = batch_setup["tmp_path"] / "interrupt-out"

    def interrupt(*args: Any, **kwargs: Any) -> list[Any]:
        raise OSError("synthetic interruption")

    monkeypatch.setattr(batch_scoring, "score_transactions", interrupt)
    with pytest.raises(OSError):
        run_batch(source, output_root, settings=batch_setup["settings"])
    audit = audit_batch_root(output_root)
    assert audit["published"] == []
    assert audit["staging_attempts"][0]["status"] == "failed"
    assert audit["publication_locks"] == []


def test_abruptly_interrupted_staging_is_reported_as_running(
    batch_setup: dict[str, Any],
) -> None:
    output_root = batch_setup["tmp_path"] / "abrupt-out"
    stage = output_root / ".staging" / "incomplete-run"
    (output_root / ".staging").mkdir(parents=True)
    (output_root / ".locks").mkdir()
    (output_root / "batches").mkdir()
    stage.mkdir()
    (stage / "attempt.json").write_text(
        '{"execution_id":"interrupted","status":"running"}\n',
        encoding="utf-8",
    )
    audit = audit_batch_root(output_root)
    assert audit["published"] == []
    assert audit["staging_attempts"] == [{"name": "incomplete-run", "status": "running"}]


def test_chunk_buffer_never_exceeds_configured_size(
    batch_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_csv(
        batch_setup["tmp_path"] / "bounded.csv",
        [(f"id-{i}", "TRANSFER", f"{i + 1}.0") for i in range(31)],
    )
    original = batch_scoring.score_transactions
    batch_sizes: list[int] = []

    def observe(rows: Any, model: Any) -> list[Any]:
        batch_sizes.append(len(rows))
        return original(rows, model)

    monkeypatch.setattr(batch_scoring, "score_transactions", observe)
    result = run_batch(
        source,
        batch_setup["tmp_path"] / "bounded-out",
        chunksize=6,
        settings=batch_setup["settings"],
    )
    assert result.rows_scored == 31
    assert max(batch_sizes) == 6
    assert sum(batch_sizes) == 31
