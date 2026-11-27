from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import fraudstream_ml.batch_scoring as batch_scoring
import fraudstream_ml.monitoring as monitoring
import fraudstream_ml.serving as serving
from fraudstream_ml.batch_scoring import run_batch
from fraudstream_ml.experiment_store import ArtifactIntegrityError
from fraudstream_ml.features import load_feature_config
from fraudstream_ml.monitoring import (
    audit_monitor_reports,
    audit_references,
    build_reference,
    monitor_batch,
    verify_monitor_report,
    verify_reference,
)
from fraudstream_ml.monitoring_cli import main as monitoring_cli_main
from fraudstream_ml.snapshots import create_snapshot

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
TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN")


class SyntheticScaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values / 100.0


class SyntheticEstimator:
    classes_ = np.asarray([0, 1], dtype=np.int8)

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        score = np.clip(0.15 + matrix[:, 0] * 0.1, 0.0, 0.99)
        return np.column_stack((1.0 - score, score))


def _write_source(path: Path, rows: list[tuple[str, float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(SOURCE_COLUMNS)
        for index, (transaction_type, amount) in enumerate(rows):
            writer.writerow(
                [
                    1,
                    transaction_type,
                    amount,
                    f"C{index}",
                    1000.0,
                    1000.0 - amount,
                    f"M{index}",
                    0.0,
                    amount,
                    index % 2,
                    0,
                ]
            )
    return path


def _write_batch_input(path: Path, rows: list[tuple[str, float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(batch_scoring.INPUT_COLUMNS)
        for index, (transaction_type, amount) in enumerate(rows):
            writer.writerow([f"synthetic-{index:06}", transaction_type, amount])
    return path


def _monitor_config(path: Path, *, minimum_rows: int = 20) -> Path:
    raw = Path("src/fraudstream_ml/configs/monitoring_v1.toml").read_text(encoding="utf-8")
    return (
        path.write_text(
            raw.replace("minimum_batch_rows = 1000", f"minimum_batch_rows = {minimum_rows}"),
            encoding="utf-8",
        )
        and path
    )


@pytest.fixture
def monitor_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    feature_config = load_feature_config(variant="without_step")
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
        feature_config=feature_config,
        threshold=serving.EXPECTED_THRESHOLD,
        selection_id=serving.EXPECTED_SELECTION_ID,
        run_id=serving.EXPECTED_RUN_ID,
        experiment_id="synthetic-monitor-experiment",
        model_sha256="b" * 64,
    )
    monkeypatch.setattr(monitoring, "load_verified_model", lambda _: model)
    monkeypatch.setattr(batch_scoring, "load_verified_model", lambda _: model)
    baseline_rows = [(TYPES[index % len(TYPES)], float(index % 5 + 1)) for index in range(50)]
    source = _write_source(tmp_path / "train_source.csv", baseline_rows)
    snapshot = create_snapshot(source, tmp_path / "snapshots", chunksize=11)
    config_path = _monitor_config(tmp_path / "monitoring_test.toml")
    reference_root = tmp_path / "reference-store"
    reference = build_reference(
        snapshot.path,
        reference_root,
        chunksize=9,
        sample_size=50,
        settings=settings,
        config_path=config_path,
    )
    return {
        "tmp_path": tmp_path,
        "settings": settings,
        "model": model,
        "baseline_rows": baseline_rows,
        "snapshot": snapshot,
        "reference": reference,
        "reference_root": reference_root,
        "config_path": config_path,
    }


def _publish_batch(
    setup: dict[str, Any],
    name: str,
    rows: list[tuple[str, float]],
) -> tuple[Path, str]:
    source = _write_batch_input(setup["tmp_path"] / f"{name}.csv", rows)
    root = setup["tmp_path"] / f"batch-{name}"
    result = run_batch(source, root, chunksize=7, settings=setup["settings"])
    return root, result.batch_id


def _monitor(
    setup: dict[str, Any],
    name: str,
    rows: list[tuple[str, float]],
    *,
    report_root: Path | None = None,
) -> monitoring.MonitorRun:
    batch_root, batch_id = _publish_batch(setup, name, rows)
    return monitor_batch(
        batch_root,
        batch_id,
        setup["reference_root"],
        setup["reference"].reference_id,
        report_root or setup["tmp_path"] / f"reports-{name}",
        settings=setup["settings"],
        config_path=setup["config_path"],
    )


def test_train_only_reference_and_identical_batch_have_no_drift(
    monitor_setup: dict[str, Any],
) -> None:
    reference = verify_reference(
        monitor_setup["reference_root"], monitor_setup["reference"].reference_id
    )
    assert reference["identity"]["split"] == "train"
    assert reference["identity"]["labels_used"] is False
    assert reference["statistics"]["train_rows_scanned"] == 50
    assert reference["statistics"]["type"]["sample_rows"] == 50
    assert reference["statistics"]["risk_score"]["sample_rows"] == 50
    assert reference["interpretation"]["risk_score_reference_is_in_sample"] is True

    result = _monitor(monitor_setup, "same", monitor_setup["baseline_rows"])
    report = verify_monitor_report(monitor_setup["tmp_path"] / "reports-same", result.monitor_id)
    assert result.status == "ok"
    assert result.rows_monitored == 50
    assert report["assessment"]["signals"] == []
    assert report["assessment"]["metrics"]["amount_psi"]["value"] == 0
    assert report["assessment"]["metrics"]["risk_score_psi"]["value"] == 0


def test_reference_statistics_request_train_and_never_read_batch_labels(
    monitor_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_iterator = monitoring.iter_snapshot_batches

    class LabelsForbidden:
        def __init__(self, batch: Any) -> None:
            self.X = batch.X
            self.variant = batch.variant

        @property
        def y(self) -> Any:
            raise AssertionError("Reference statistics must not access labels")

    def guarded_iterator(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("split") == "train"
        for batch in original_iterator(*args, **kwargs):
            yield LabelsForbidden(batch)

    monkeypatch.setattr(monitoring, "iter_snapshot_batches", guarded_iterator)
    statistics = monitoring._train_statistics(
        monitor_setup["snapshot"].path,
        monitor_setup["model"],
        monitoring.load_monitoring_config(monitor_setup["config_path"]),
        chunksize=10,
        sample_size=17,
    )
    assert statistics["train_rows_scanned"] == 50
    assert statistics["risk_score"]["sample_rows"] == 17


def test_detects_numeric_drift(monitor_setup: dict[str, Any]) -> None:
    shifted = [(TYPES[index % 5], 5_000_000.0) for index in range(50)]
    result = _monitor(monitor_setup, "amount-shift", shifted)
    report = verify_monitor_report(
        monitor_setup["tmp_path"] / "reports-amount-shift", result.monitor_id
    )
    metric = report["assessment"]["metrics"]["amount_psi"]
    assert metric["value"] > 0.25
    assert metric["level"] == "alert"
    assert report["assessment"]["status"] == "alert"


def test_detects_categorical_drift_and_keeps_absent_categories(
    monitor_setup: dict[str, Any],
) -> None:
    shifted = [("TRANSFER", 2.0) for _ in range(50)]
    result = _monitor(monitor_setup, "type-shift", shifted)
    report = verify_monitor_report(
        monitor_setup["tmp_path"] / "reports-type-shift", result.monitor_id
    )
    metric = report["assessment"]["metrics"]["type_total_variation"]
    assert metric["value"] > 0.25
    assert metric["observed_counts"]["CASH_IN"] == 0
    assert metric["observed_counts"]["TRANSFER"] == 50
    assert metric["level"] == "alert"


def test_detects_risk_score_and_flag_rate_drift(monitor_setup: dict[str, Any]) -> None:
    shifted = [(TYPES[index % 5], 100_000.0) for index in range(50)]
    result = _monitor(monitor_setup, "score-shift", shifted)
    report = verify_monitor_report(
        monitor_setup["tmp_path"] / "reports-score-shift", result.monitor_id
    )
    metrics = report["assessment"]["metrics"]
    assert metrics["risk_score_psi"]["level"] == "alert"
    assert metrics["flag_rate_delta"]["level"] == "alert"
    assert metrics["flag_rate_delta"]["observed_rate"] == 1.0


def test_small_batches_are_explicitly_insufficient_for_conclusions(
    monitor_setup: dict[str, Any],
) -> None:
    result = _monitor(monitor_setup, "small", [("TRANSFER", 5_000_000.0)] * 3)
    report = verify_monitor_report(monitor_setup["tmp_path"] / "reports-small", result.monitor_id)
    assert report["assessment"]["status"] == "insufficient_sample"
    assert report["assessment"]["sample_warning"] is True
    assert report["batch"]["rows_monitored"] == 3


def test_batch_and_reference_tampering_are_rejected(monitor_setup: dict[str, Any]) -> None:
    batch_root, batch_id = _publish_batch(
        monitor_setup, "tampered-batch", monitor_setup["baseline_rows"]
    )
    predictions = batch_root / "batches" / batch_id / "predictions.csv"
    predictions.write_bytes(predictions.read_bytes() + b"tampered\n")
    with pytest.raises(ArtifactIntegrityError):
        monitor_batch(
            batch_root,
            batch_id,
            monitor_setup["reference_root"],
            monitor_setup["reference"].reference_id,
            monitor_setup["tmp_path"] / "tamper-report",
            settings=monitor_setup["settings"],
            config_path=monitor_setup["config_path"],
        )

    ref_path = (
        monitor_setup["reference_root"]
        / "references"
        / monitor_setup["reference"].reference_id
        / "reference.json"
    )
    ref_path.write_bytes(ref_path.read_bytes() + b" ")
    with pytest.raises(ArtifactIntegrityError):
        verify_reference(monitor_setup["reference_root"], monitor_setup["reference"].reference_id)


def test_model_integrity_failure_prevents_reference_work(
    monitor_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_model(_: Any) -> Any:
        raise ArtifactIntegrityError("synthetic model integrity rejection")

    monkeypatch.setattr(monitoring, "load_verified_model", reject_model)
    with pytest.raises(ArtifactIntegrityError):
        build_reference(
            monitor_setup["snapshot"].path,
            monitor_setup["tmp_path"] / "rejected-reference",
            settings=monitor_setup["settings"],
            config_path=monitor_setup["config_path"],
        )


def test_reference_and_report_retries_are_idempotent_and_report_is_reproducible(
    monitor_setup: dict[str, Any],
) -> None:
    repeated_reference = build_reference(
        monitor_setup["snapshot"].path,
        monitor_setup["reference_root"],
        chunksize=9,
        sample_size=50,
        settings=monitor_setup["settings"],
        config_path=monitor_setup["config_path"],
    )
    assert repeated_reference.reused
    first = _monitor(monitor_setup, "repeat", monitor_setup["baseline_rows"])
    first_bytes = first.report_path.read_bytes()
    repeated = monitor_batch(
        monitor_setup["tmp_path"] / "batch-repeat",
        first.batch_id,
        monitor_setup["reference_root"],
        monitor_setup["reference"].reference_id,
        monitor_setup["tmp_path"] / "reports-repeat",
        settings=monitor_setup["settings"],
        config_path=monitor_setup["config_path"],
    )
    assert repeated.reused
    assert repeated.monitor_id == first.monitor_id
    assert repeated.report_path.read_bytes() == first_bytes

    independent = monitor_batch(
        monitor_setup["tmp_path"] / "batch-repeat",
        first.batch_id,
        monitor_setup["reference_root"],
        monitor_setup["reference"].reference_id,
        monitor_setup["tmp_path"] / "reports-independent",
        settings=monitor_setup["settings"],
        config_path=monitor_setup["config_path"],
    )
    assert independent.report_path.read_bytes() == first_bytes


def test_interrupted_monitoring_is_auditable_and_report_is_immutable(
    monitor_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch_root, batch_id = _publish_batch(
        monitor_setup, "interrupted", monitor_setup["baseline_rows"]
    )
    report_root = monitor_setup["tmp_path"] / "reports-interrupted"

    def fail_compute(*args: Any, **kwargs: Any) -> Any:
        raise OSError("synthetic interruption")

    original_compute = monitoring._read_batch_statistics
    monkeypatch.setattr(monitoring, "_read_batch_statistics", fail_compute)
    with pytest.raises(OSError):
        monitor_batch(
            batch_root,
            batch_id,
            monitor_setup["reference_root"],
            monitor_setup["reference"].reference_id,
            report_root,
            settings=monitor_setup["settings"],
            config_path=monitor_setup["config_path"],
        )
    audit = audit_monitor_reports(report_root)
    assert audit["published"] == []
    assert audit["staging_attempts"][0]["status"] == "failed"
    assert audit["publication_locks"] == []

    monkeypatch.setattr(monitoring, "_read_batch_statistics", original_compute)
    result = monitor_batch(
        batch_root,
        batch_id,
        monitor_setup["reference_root"],
        monitor_setup["reference"].reference_id,
        report_root,
        settings=monitor_setup["settings"],
        config_path=monitor_setup["config_path"],
    )
    result.report_path.write_bytes(result.report_path.read_bytes() + b"altered")
    with pytest.raises(ArtifactIntegrityError):
        verify_monitor_report(report_root, result.monitor_id)


def test_reference_build_and_audit_cli_commands(
    monitor_setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        serving.ServingSettings,
        "from_environment",
        classmethod(lambda cls: monitor_setup["settings"]),
    )
    root = monitor_setup["tmp_path"] / "cli-reference"
    monkeypatch.setattr(
        "sys.argv",
        [
            "monitor_drift.py",
            "build-reference",
            str(monitor_setup["snapshot"].path),
            str(root),
            "--chunksize",
            "8",
            "--sample-size",
            "20",
            "--config",
            str(monitor_setup["config_path"]),
        ],
    )
    assert monitoring_cli_main() == 0
    response = json.loads(capsys.readouterr().out)
    assert response["train_rows"] == 50
    assert response["score_sample_rows"] == 20

    monkeypatch.setattr(
        "sys.argv",
        ["monitor_drift.py", "verify-reference", str(root), response["reference_id"]],
    )
    assert monitoring_cli_main() == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    monkeypatch.setattr("sys.argv", ["monitor_drift.py", "audit-references", str(root)])
    assert monitoring_cli_main() == 0
    assert len(json.loads(capsys.readouterr().out)["published"]) == 1
    assert audit_references(root)["invalid_published"] == []

    batch_root = monitor_setup["tmp_path"] / "cli-batch"
    batch_input = _write_batch_input(
        monitor_setup["tmp_path"] / "cli-batch.csv", monitor_setup["baseline_rows"]
    )
    batch_result = run_batch(
        batch_input,
        batch_root,
        settings=monitor_setup["settings"],
    )
    report_root = monitor_setup["tmp_path"] / "cli-reports"
    monkeypatch.setattr(
        "sys.argv",
        [
            "monitor_drift.py",
            "monitor",
            str(batch_root),
            batch_result.batch_id,
            str(root),
            response["reference_id"],
            str(report_root),
            "--config",
            str(monitor_setup["config_path"]),
        ],
    )
    assert monitoring_cli_main() == 0
    report_summary = json.loads(capsys.readouterr().out)
    assert report_summary["rows_monitored"] == 50
    monkeypatch.setattr(
        "sys.argv",
        ["monitor_drift.py", "verify-report", str(report_root), report_summary["monitor_id"]],
    )
    assert monitoring_cli_main() == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    monkeypatch.setattr("sys.argv", ["monitor_drift.py", "audit-reports", str(report_root)])
    assert monitoring_cli_main() == 0
    assert len(json.loads(capsys.readouterr().out)["published"]) == 1
    assert audit_monitor_reports(report_root)["invalid_published"] == []
