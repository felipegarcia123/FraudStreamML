"""Run one explicitly selected FraudStream experiment or list registered candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudstream_ml.experiment_store import (
    audit_artifact_store,
    rebuild_leaderboard,
    verify_legacy_report,
    verify_published_run,
)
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
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/experiments"))
    parser.add_argument("--list-candidates", action="store_true")
    parser.add_argument("--import-baseline", type=Path)
    parser.add_argument("--verify-legacy-report", type=Path)
    parser.add_argument("--verify-run")
    parser.add_argument("--rebuild-leaderboard", action="store_true")
    parser.add_argument("--audit-store", action="store_true")
    args = parser.parse_args()

    if args.list_candidates:
        print(json.dumps(candidate_catalog(), indent=2, sort_keys=True))
        return
    if args.verify_legacy_report:
        print(json.dumps(verify_legacy_report(args.verify_legacy_report), indent=2, sort_keys=True))
        return
    if args.verify_run:
        verified = verify_published_run(args.artifacts_dir, args.verify_run)
        print(
            json.dumps(
                {
                    "run_id": verified["manifest"]["run_id"],
                    "experiment_id": verified["manifest"]["experiment_id"],
                    "verified": True,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.rebuild_leaderboard:
        print(json.dumps(rebuild_leaderboard(args.artifacts_dir), indent=2, sort_keys=True))
        return
    if args.audit_store:
        print(json.dumps(audit_artifact_store(args.artifacts_dir), indent=2, sort_keys=True))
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
        artifact_root=args.artifacts_dir,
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
                "experiment_id": report["experiment_id"],
                "bundle": report["artifacts"]["bundle_path"],
                "report": str(
                    args.artifacts_dir / report["artifacts"]["bundle_path"] / "report.json"
                ),
                "model": str(args.artifacts_dir / report["artifacts"]["bundle_path"] / "model.pkl"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
