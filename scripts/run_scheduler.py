#!/usr/bin/env python3
"""Run the local synthetic batch scoring and daily monitoring scheduler."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fraudstream_ml.scheduler import SchedulerConfig, SchedulerError, run_scheduler


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Poll synthetic CSV inputs, persist verified scores, and monitor batches"
    )
    parser.add_argument("--inbox", type=Path, default=Path("runtime/scheduler/inbox"))
    parser.add_argument("--batch-root", type=Path, default=Path("runtime/batches"))
    parser.add_argument("--reference-root", type=Path, default=Path("runtime/drift-reference"))
    parser.add_argument("--reference-id", required=True)
    parser.add_argument("--report-root", type=Path, default=Path("runtime/drift-reports"))
    parser.add_argument("--state-path", type=Path, default=Path("runtime/scheduler/state.json"))
    parser.add_argument("--events-path", type=Path, default=Path("runtime/scheduler/events.jsonl"))
    parser.add_argument("--interval-seconds", type=float, default=3600)
    parser.add_argument("--monitor-interval-hours", type=float, default=24)
    parser.add_argument("--chunksize", type=int, default=10_000)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one immediate cycle and exit (also useful for manual demonstrations)",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.chunksize < 1:
        print("scheduler configuration is invalid", file=sys.stderr)
        return 2
    config = SchedulerConfig(
        inbox=args.inbox,
        batch_root=args.batch_root,
        reference_root=args.reference_root,
        reference_id=args.reference_id,
        report_root=args.report_root,
        state_path=args.state_path,
        events_path=args.events_path,
        monitor_interval_hours=args.monitor_interval_hours,
        chunksize=args.chunksize,
    )
    try:
        return run_scheduler(config, interval_seconds=args.interval_seconds, once=args.once)
    except (SchedulerError, OSError, ValueError) as error:
        print(f"scheduler stopped ({type(error).__name__})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
