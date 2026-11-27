"""Preflight or explicitly authorize one immutable frozen-model test evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudstream_ml.test_evaluation import (
    DEFAULT_MAX_MEMORY_MIB,
    evaluate_frozen_test,
    verify_evaluation_preparation,
    verify_published_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--preflight", action="store_true")
    operation.add_argument("--evaluate-final-test", action="store_true")
    operation.add_argument("--verify-evaluation")
    parser.add_argument("--selection-id")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--selection-root", type=Path, default=Path("artifacts/selections"))
    parser.add_argument("--evaluation-root", type=Path, default=Path("artifacts/test_evaluations"))
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--max-memory-mib", type=int, default=DEFAULT_MAX_MEMORY_MIB)
    parser.add_argument("--authorize-final-test-evaluation", action="store_true")
    parser.add_argument("--authorization-token")
    args = parser.parse_args()

    if args.verify_evaluation:
        verified = verify_published_evaluation(
            args.evaluation_root,
            args.verify_evaluation,
            selection_root=args.selection_root,
            artifact_root=args.artifact_root,
        )
        print(
            json.dumps(
                {
                    "evaluation_id": verified["manifest"]["evaluation_id"],
                    "selection_id": verified["manifest"]["selection_id"],
                    "test_snapshot_id": verified["manifest"]["test_snapshot_id"],
                    "verified": True,
                },
                sort_keys=True,
            )
        )
        return

    if not args.selection_id or args.snapshot is None:
        parser.error("--selection-id and --snapshot are required for preflight/evaluation")
    if args.preflight:
        result = verify_evaluation_preparation(
            selection_root=args.selection_root,
            artifact_root=args.artifact_root,
            selection_id=args.selection_id,
            snapshot_path=args.snapshot,
            max_memory_mib=args.max_memory_mib,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    if not args.authorize_final_test_evaluation or not args.authorization_token:
        parser.error(
            "Evaluation requires both --authorize-final-test-evaluation and "
            "--authorization-token bound to this selection and snapshot"
        )
    result = evaluate_frozen_test(
        selection_root=args.selection_root,
        artifact_root=args.artifact_root,
        selection_id=args.selection_id,
        snapshot_path=args.snapshot,
        authorization_token=args.authorization_token,
        confirm_final_test_evaluation=args.authorize_final_test_evaluation,
        evaluation_root=args.evaluation_root,
        chunksize=args.chunksize,
        max_memory_mib=args.max_memory_mib,
    )
    print(
        json.dumps(
            {
                "evaluation_id": result["manifest"]["evaluation_id"],
                "selection_id": result["manifest"]["selection_id"],
                "test_snapshot_id": result["manifest"]["test_snapshot_id"],
                "report": str(
                    args.evaluation_root / result["manifest"]["evaluation_id"] / "evaluation.json"
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
