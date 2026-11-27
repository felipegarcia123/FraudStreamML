"""Command-line interface for immutable batch scoring."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fraudstream_ml.batch_scoring import (
    BatchScoringError,
    audit_batch_root,
    run_batch,
    verify_batch,
)
from fraudstream_ml.experiment_store import ArtifactIntegrityError, file_sha256


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or verify immutable FraudStream batch scores")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Score a strict CSV in bounded chunks")
    run.add_argument("input_csv", type=Path)
    run.add_argument("output_root", type=Path)
    run.add_argument("--chunksize", type=int, default=10_000)

    verify = commands.add_parser("verify", help="Verify an already published batch")
    verify.add_argument("output_root", type=Path)
    verify.add_argument("batch_id")
    verify.add_argument("--input-csv", type=Path)

    audit = commands.add_parser("audit", help="List verified publications and incomplete attempts")
    audit.add_argument("output_root", type=Path)
    return parser


def _safe_json(value: Any) -> None:
    print(json.dumps(value, sort_keys=True, indent=2))


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "run":
            result = run_batch(args.input_csv, args.output_root, chunksize=args.chunksize)
            _safe_json(asdict(result) | {"output_path": str(result.output_path)})
            return 0
        if args.command == "verify":
            manifest = verify_batch(args.output_root, args.batch_id)
            if args.input_csv is not None:
                if file_sha256(args.input_csv) != manifest["identity"]["input_sha256"]:
                    raise ArtifactIntegrityError(
                        "Provided input CSV differs from the published batch"
                    )
            _safe_json(
                {
                    "batch_id": manifest["batch_id"],
                    "execution_id": manifest["execution_id"],
                    "rows_scored": manifest["rows_scored"],
                    "output_sha256": manifest["files"]["predictions.csv"]["sha256"],
                    "verified": True,
                }
            )
            return 0
        _safe_json(audit_batch_root(args.output_root))
        return 0
    except (BatchScoringError, ArtifactIntegrityError, OSError, ValueError) as error:
        print(f"batch command failed: {error}", file=sys.stderr)
        return 2
