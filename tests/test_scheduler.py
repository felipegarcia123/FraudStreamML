from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import fraudstream_ml.scheduler as scheduler
from fraudstream_ml.scheduler import SchedulerAlreadyRunning, SchedulerConfig


def _config(root: Path, *, monitor_interval_hours: float = 24) -> SchedulerConfig:
    return SchedulerConfig(
        inbox=root / "inbox",
        batch_root=root / "batches",
        reference_root=root / "references",
        reference_id="c" * 64,
        report_root=root / "reports",
        state_path=root / "scheduler" / "state.json",
        events_path=root / "scheduler" / "events.jsonl",
        monitor_interval_hours=monitor_interval_hours,
        chunksize=2,
    )


def _set_integration_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "FRAUDSTREAM_TEST_DATABASE_URL",
        "postgresql://user:pass@localhost:54329/fraudstreamml_integration_test",
    )


def test_scheduler_discovers_synthetic_input_persists_and_monitors_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_integration_url(monkeypatch)
    config = _config(tmp_path)
    config.inbox.mkdir(parents=True)
    csv_path = config.inbox / "new.synthetic.csv"
    csv_path.write_text("record_id,type,amount\nsynthetic-id,TRANSFER,42\n", encoding="utf-8")
    (config.inbox / "unfinished.csv.tmp").write_text("partial", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_cli(arguments: list[str], *, env: dict[str, str] | None = None) -> dict:
        del env
        calls.append(arguments)
        if arguments[:3] == ["scripts/run_batch_scoring.py", "run", str(csv_path)]:
            config.batch_root.mkdir(parents=True, exist_ok=True)
            return {"batch_id": "a" * 64, "rows_scored": 1}
        if arguments[1:2] == ["verify"]:
            return {"verified": True}
        if arguments[0] == "scripts/store_predictions.py":
            return {"rows_seen": 1, "rows_inserted": 1, "rows_reused": 0}
        if arguments[1:2] == ["audit"]:
            return {"published": [{"batch_id": "a" * 64, "rows_scored": 1}]}
        if arguments[0] == "scripts/monitor_drift.py":
            return {"monitor_id": "b" * 64}
        raise AssertionError(arguments)

    monkeypatch.setattr(scheduler, "_run_cli", fake_cli)
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    first = scheduler.run_cycle(config, now=now)
    second = scheduler.run_cycle(config, now=now + timedelta(hours=1))

    assert first == {
        "status": "complete",
        "inputs_seen": 1,
        "inputs_processed": 1,
        "inputs_skipped": 0,
        "monitoring": {"status": "complete", "reports": 1},
    }
    assert second["inputs_skipped"] == 1
    assert second["inputs_processed"] == 0
    assert second["monitoring"]["status"] == "not_due"
    assert sum(call[1:2] == ["run"] for call in calls) == 1
    assert sum(call[0] == "scripts/store_predictions.py" for call in calls) == 1
    events = [json.loads(line) for line in config.events_path.read_text().splitlines()]
    assert [event["event"] for event in events] == ["score_and_persist", "daily_monitor"]
    assert "42" not in config.events_path.read_text()
    state = json.loads(config.state_path.read_text())
    assert (
        state["inputs"][csv_path.name]["input_sha256"]
        == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    )


def test_failed_persist_retries_without_marking_input_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_integration_url(monkeypatch)
    config = _config(tmp_path)
    config.inbox.mkdir(parents=True)
    csv_path = config.inbox / "retry.synthetic.csv"
    csv_path.write_text("record_id,type,amount\nsynthetic-id,PAYMENT,8\n", encoding="utf-8")
    store_attempts = 0

    def fake_cli(arguments: list[str], *, env: dict[str, str] | None = None) -> dict:
        nonlocal store_attempts
        del env
        if arguments[1:2] == ["run"]:
            config.batch_root.mkdir(parents=True, exist_ok=True)
            return {"batch_id": "d" * 64, "rows_scored": 1}
        if arguments[1:2] == ["verify"]:
            return {"verified": True}
        if arguments[0] == "scripts/store_predictions.py":
            store_attempts += 1
            if store_attempts == 1:
                raise scheduler.SchedulerError("synthetic failure")
            return {"rows_seen": 1, "rows_inserted": 0, "rows_reused": 1}
        if arguments[1:2] == ["audit"]:
            return {"published": []}
        raise AssertionError(arguments)

    monkeypatch.setattr(scheduler, "_run_cli", fake_cli)
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)
    first = scheduler.run_cycle(config, now=now)
    assert first["status"] == "failed"
    assert json.loads(config.state_path.read_text())["inputs"] == {}

    second = scheduler.run_cycle(config, now=now + timedelta(hours=1))
    assert second["status"] == "complete"
    assert second["inputs_processed"] == 1
    assert store_attempts == 2
    events = [json.loads(line) for line in config.events_path.read_text().splitlines()]
    assert events[0]["status"] == "failed"
    assert events[0]["error_type"] == "SchedulerError"


def test_scheduler_lock_rejects_overlapping_processes(tmp_path: Path) -> None:
    lock = tmp_path / "scheduler.lock"
    with scheduler.scheduler_lock(lock):
        with pytest.raises(SchedulerAlreadyRunning):
            with scheduler.scheduler_lock(lock):
                pass


def test_scheduler_refuses_main_database_before_running_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "FRAUDSTREAM_TEST_DATABASE_URL",
        "postgresql://user:pass@localhost:54329/fraudstream",
    )
    monkeypatch.setattr(
        scheduler,
        "_run_cli",
        lambda *_args, **_kwargs: pytest.fail("pipeline command must not run"),
    )
    with pytest.raises(scheduler.SchedulerError, match="local integration database"):
        scheduler.run_cycle(_config(tmp_path))
