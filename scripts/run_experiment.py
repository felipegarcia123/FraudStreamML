"""Run one explicitly selected FraudStream experiment or list registered candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudstream_ml.experiments import (
    candidate_catalog,
    register_baseline_artifact,
    run_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", nargs="?", type=Path)
    parser.add_argument("--candidate", choices=None)
    parser.add_argument("--variant", choices=("with_step", "without_step"), default="without_step")
    parser.add_argument("--mode", choices=("pilot_train", "full_train"), default="pilot_train")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--chunksize", type=int)
    parser.add_argument("--pilot-train-rows", type=int)
    parser.add_argument("--max-memory-mib", type=int)
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/experiments"))
    parser.add_argument("--list-candidates", action="store_true")
    parser.add_argument("--import-baseline", type=Path)
    args = parser.parse_args()

    if args.list_candidates:
        print(json.dumps(candidate_catalog(), indent=2, sort_keys=True))
        return
    if args.import_baseline:
        result = register_baseline_artifact(
            args.import_baseline,
            args.reports_dir / "leaderboard.json",
        )
        print(
            json.dumps(
                {"leaderboard_runs": len(result["runs"]), "imported": str(args.import_baseline)}
            )
        )
        return
    if args.snapshot is None or args.candidate is None:
        parser.error(
            "snapshot and --candidate are required unless listing or importing the baseline"
        )

    report = run_experiment(
        args.snapshot,
        args.candidate,
        feature_variant=args.variant,
        mode=args.mode,
        seed=args.seed,
        chunksize=args.chunksize,
        pilot_train_rows=args.pilot_train_rows,
        max_memory_mib=args.max_memory_mib,
        model_dir=args.models_dir,
        report_dir=args.reports_dir,
    )
    print(
        json.dumps(
            {
                "run_id": report["run_id"],
                "candidate": report["candidate"]["id"],
                "mode": report["selection"]["mode"],
                "variant": report["selection"]["feature_variant"],
                "validation_average_precision": report["metrics"]["average_precision"],
                "validation_rows": report["validation"]["rows"],
                "report": report["artifacts"]["report_path"],
                "model": report["artifacts"]["model_path"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
