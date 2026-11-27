"""Command-line interface for train-only references and batch drift reports."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fraudstream_ml.experiment_store import ArtifactIntegrityError
from fraudstream_ml.monitoring import (
    MonitoringError,
    audit_monitor_reports,
    audit_references,
    build_reference,
    monitor_batch,
    verify_monitor_report,
    verify_reference,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and audit FraudStream drift monitoring")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-reference", help="Build distributions using train only")
    build.add_argument("snapshot_path", type=Path)
    build.add_argument("reference_root", type=Path)
    build.add_argument("--chunksize", type=int, default=100_000)
    build.add_argument("--sample-size", type=int)
    build.add_argument("--config", type=Path)

    verify_ref = commands.add_parser("verify-reference", help="Verify a train reference bundle")
    verify_ref.add_argument("reference_root", type=Path)
    verify_ref.add_argument("reference_id")

    monitor = commands.add_parser("monitor", help="Compare one verified batch with a reference")
    monitor.add_argument("batch_root", type=Path)
    monitor.add_argument("batch_id")
    monitor.add_argument("reference_root", type=Path)
    monitor.add_argument("reference_id")
    monitor.add_argument("report_root", type=Path)
    monitor.add_argument("--config", type=Path)

    verify_report = commands.add_parser("verify-report", help="Verify a published drift report")
    verify_report.add_argument("report_root", type=Path)
    verify_report.add_argument("monitor_id")

    audit_ref = commands.add_parser("audit-references", help="Audit reference bundles and staging")
    audit_ref.add_argument("reference_root", type=Path)
    audit_report = commands.add_parser("audit-reports", help="Audit reports and staging")
    audit_report.add_argument("report_root", type=Path)
    return parser


def _print_json(value: Any) -> None:
    print(json.dumps(value, sort_keys=True, indent=2))


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "build-reference":
            result = build_reference(
                args.snapshot_path,
                args.reference_root,
                chunksize=args.chunksize,
                sample_size=args.sample_size,
                config_path=args.config,
            )
            _print_json(asdict(result) | {"reference_path": str(result.reference_path)})
            return 0
        if args.command == "verify-reference":
            reference = verify_reference(args.reference_root, args.reference_id)
            _print_json(
                {
                    "reference_id": reference["reference_id"],
                    "content_sha256": reference["content_sha256"],
                    "train_rows_scanned": reference["statistics"]["train_rows_scanned"],
                    "verified": True,
                }
            )
            return 0
        if args.command == "monitor":
            result = monitor_batch(
                args.batch_root,
                args.batch_id,
                args.reference_root,
                args.reference_id,
                args.report_root,
                config_path=args.config,
            )
            _print_json(asdict(result) | {"report_path": str(result.report_path)})
            return 0
        if args.command == "verify-report":
            report = verify_monitor_report(args.report_root, args.monitor_id)
            _print_json(
                {
                    "monitor_id": report["monitor_id"],
                    "batch_id": report["batch"]["batch_id"],
                    "status": report["assessment"]["status"],
                    "content_sha256": report["content_sha256"],
                    "verified": True,
                }
            )
            return 0
        if args.command == "audit-references":
            _print_json(audit_references(args.reference_root))
            return 0
        _print_json(audit_monitor_reports(args.report_root))
        return 0
    except (MonitoringError, ArtifactIntegrityError, OSError, ValueError) as error:
        print(f"monitoring command failed: {error}", file=sys.stderr)
        return 2
