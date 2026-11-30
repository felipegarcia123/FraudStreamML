"""Small local scheduler for synthetic batch scoring and daily drift reports."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from psycopg.conninfo import conninfo_to_dict

from fraudstream_ml.prediction_store import (
    PredictionStoreError,
    validate_local_integration_conninfo,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_VERSION = 1


class SchedulerError(RuntimeError):
    """Scheduler configuration or state could not be used safely."""


class SchedulerAlreadyRunning(SchedulerError):
    """Another scheduler process already owns the configured lock."""


@dataclass(frozen=True)
class SchedulerConfig:
    inbox: Path
    batch_root: Path
    reference_root: Path
    reference_id: str
    report_root: Path
    state_path: Path
    events_path: Path
    monitor_interval_hours: float = 24.0
    chunksize: int = 10_000

    @property
    def lock_path(self) -> Path:
        return self.state_path.with_suffix(self.state_path.suffix + ".lock")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds")


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": STATE_VERSION, "inputs": {}, "last_monitor_at": None}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SchedulerError("Scheduler state is unreadable; preserve it for inspection") from error
    if (
        not isinstance(state, dict)
        or state.get("version") != STATE_VERSION
        or not isinstance(state.get("inputs"), dict)
    ):
        raise SchedulerError("Scheduler state has an unsupported schema")
    return state


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(state, sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, line.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def scheduler_lock(path: Path) -> Iterator[None]:
    """Hold a process lock; the operating system releases it after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SchedulerAlreadyRunning("Another scheduler process is already active") from error
        yield
    finally:
        os.close(descriptor)


def _run_cli(arguments: list[str], *, env: dict[str, str] | None = None) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )
    if result.returncode != 0:
        raise SchedulerError(f"Pipeline command exited with status {result.returncode}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise SchedulerError("Pipeline command returned an invalid response") from error
    if not isinstance(payload, dict):
        raise SchedulerError("Pipeline command returned an invalid response")
    return payload


def _candidate_inputs(inbox: Path) -> list[tuple[Path, str]]:
    if inbox.is_symlink() or not inbox.is_dir():
        raise SchedulerError("Scheduler inbox must be an existing regular directory")
    candidates: list[tuple[Path, str]] = []
    for path in sorted(inbox.glob("*.synthetic.csv")):
        if path.is_symlink() or not path.is_file():
            continue
        before = path.stat()
        digest = _sha256_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            continue
        candidates.append((path, digest))
    return candidates


def _validate_integration_target() -> None:
    conninfo = os.environ.get("FRAUDSTREAM_TEST_DATABASE_URL", "")
    if not conninfo.strip():
        raise SchedulerError("FRAUDSTREAM_TEST_DATABASE_URL must target an isolated integration DB")
    try:
        validate_local_integration_conninfo(conninfo)
    except PredictionStoreError as error:
        raise SchedulerError("Scheduler requires a local integration database") from error
    database = conninfo_to_dict(conninfo).get("dbname", "")
    if not any(marker in database.lower() for marker in ("test", "integration")):
        raise SchedulerError("Scheduler requires a database named for tests or integration")


def _process_input(
    path: Path,
    input_sha256: str,
    config: SchedulerConfig,
    state: dict[str, Any],
    now: datetime,
) -> dict[str, Any]:
    relative_name = path.name
    prior = state["inputs"].get(relative_name, {})
    if prior.get("input_sha256") == input_sha256 and prior.get("status") == "complete":
        return {"status": "skipped", "input_sha256": input_sha256}

    try:
        scored = _run_cli(
            [
                "scripts/run_batch_scoring.py",
                "run",
                str(path),
                str(config.batch_root),
                "--chunksize",
                str(config.chunksize),
            ]
        )
        batch_id = scored.get("batch_id")
        if not isinstance(batch_id, str) or len(batch_id) != 64:
            raise SchedulerError("Batch CLI did not return a valid batch identifier")
        verified = _run_cli(
            ["scripts/run_batch_scoring.py", "verify", str(config.batch_root), batch_id]
        )
        if verified.get("verified") is not True:
            raise SchedulerError("Published batch did not pass verification")
        if scored.get("input_sha256") not in (None, input_sha256):
            raise SchedulerError("Input changed while batch scoring was running")
        persisted = _run_cli(
            [
                "scripts/store_predictions.py",
                "persist",
                str(config.batch_root),
                batch_id,
                "--chunksize",
                str(config.chunksize),
            ]
        )
        if persisted.get("rows_seen", 0) < 1:
            raise SchedulerError("Prediction Store did not confirm any rows")
        if _sha256_file(path) != input_sha256:
            raise SchedulerError("Input changed while scheduler processing was in progress")
    except Exception as error:
        _append_event(
            config.events_path,
            {
                "at": _timestamp(now),
                "event": "score_and_persist",
                "status": "failed",
                "input_sha256": input_sha256,
                "error_type": type(error).__name__,
            },
        )
        return {"status": "failed", "input_sha256": input_sha256}

    state["inputs"][relative_name] = {
        "input_sha256": input_sha256,
        "batch_id": batch_id,
        "rows_scored": scored.get("rows_scored"),
        "completed_at": _timestamp(now),
        "status": "complete",
    }
    _save_state(config.state_path, state)
    _append_event(
        config.events_path,
        {
            "at": _timestamp(now),
            "event": "score_and_persist",
            "status": "complete",
            "input_sha256": input_sha256,
            "batch_id": batch_id,
            "rows_seen": persisted.get("rows_seen"),
            "rows_inserted": persisted.get("rows_inserted"),
            "rows_reused": persisted.get("rows_reused"),
        },
    )
    return {"status": "complete", "batch_id": batch_id, "rows_scored": scored.get("rows_scored")}


def _monitor_if_due(
    config: SchedulerConfig,
    state: dict[str, Any],
    now: datetime,
) -> dict[str, Any]:
    last_value = state.get("last_monitor_at")
    if last_value:
        try:
            last = datetime.fromisoformat(last_value)
        except (TypeError, ValueError) as error:
            raise SchedulerError("Scheduler monitoring timestamp is invalid") from error
        if now - last < timedelta(hours=config.monitor_interval_hours):
            return {"status": "not_due", "reports": 0}

    try:
        if not config.batch_root.exists():
            monitor_ids: list[str] = []
        else:
            audit = _run_cli(["scripts/run_batch_scoring.py", "audit", str(config.batch_root)])
            published = audit.get("published", [])
            if not isinstance(published, list):
                raise SchedulerError("Batch audit returned an invalid publication list")
            monitor_ids = []
            for record in published:
                batch_id = record.get("batch_id") if isinstance(record, dict) else None
                if not isinstance(batch_id, str):
                    raise SchedulerError("Batch audit returned an invalid batch identifier")
                result = _run_cli(
                    [
                        "scripts/monitor_drift.py",
                        "monitor",
                        str(config.batch_root),
                        batch_id,
                        str(config.reference_root),
                        config.reference_id,
                        str(config.report_root),
                    ]
                )
                monitor_id = result.get("monitor_id")
                if not isinstance(monitor_id, str):
                    raise SchedulerError("Monitor CLI did not return a report identifier")
                monitor_ids.append(monitor_id)
    except Exception as error:
        _append_event(
            config.events_path,
            {
                "at": _timestamp(now),
                "event": "daily_monitor",
                "status": "failed",
                "error_type": type(error).__name__,
            },
        )
        return {"status": "failed", "reports": 0}

    state["last_monitor_at"] = _timestamp(now)
    _save_state(config.state_path, state)
    _append_event(
        config.events_path,
        {
            "at": _timestamp(now),
            "event": "daily_monitor",
            "status": "complete",
            "reports": len(monitor_ids),
        },
    )
    return {"status": "complete", "reports": len(monitor_ids)}


def run_cycle(config: SchedulerConfig, *, now: datetime | None = None) -> dict[str, Any]:
    """Process pending synthetic inputs, persist scores, and run monitoring when due."""
    _validate_integration_target()
    current = (now or _utc_now()).astimezone(UTC)
    config.inbox.mkdir(parents=True, exist_ok=True)
    state = _load_state(config.state_path)
    input_results = [
        _process_input(path, digest, config, state, current)
        for path, digest in _candidate_inputs(config.inbox)
    ]
    monitoring = _monitor_if_due(config, state, current)
    failed = any(item["status"] == "failed" for item in input_results) or monitoring["status"] == (
        "failed"
    )
    return {
        "status": "failed" if failed else "complete",
        "inputs_seen": len(input_results),
        "inputs_processed": sum(item["status"] == "complete" for item in input_results),
        "inputs_skipped": sum(item["status"] == "skipped" for item in input_results),
        "monitoring": monitoring,
    }


def run_scheduler(
    config: SchedulerConfig,
    *,
    interval_seconds: float = 3600,
    once: bool = False,
) -> int:
    if interval_seconds <= 0 or config.monitor_interval_hours <= 0:
        raise SchedulerError("Scheduler intervals must be positive")
    _validate_integration_target()
    with scheduler_lock(config.lock_path):
        while True:
            result = run_cycle(config)
            print(json.dumps(result, sort_keys=True), flush=True)
            if result["status"] == "failed" and once:
                return 1
            if once:
                return 0
            time.sleep(interval_seconds)
