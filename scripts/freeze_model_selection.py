"""Compare eligible full-train runs and freeze a content-addressed selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudstream_ml.model_selection import freeze_model_selection, verify_frozen_selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument(
        "--run-id",
        action="append",
        help="Published run to compare; pass once for each candidate.",
    )
    operation.add_argument(
        "--verify-selection",
        help="Verify a frozen selection ID and all referenced bundles.",
    )
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--selection-root", type=Path, default=Path("artifacts/selections"))
    args = parser.parse_args()

    if args.verify_selection:
        selection = verify_frozen_selection(
            args.selection_root,
            args.verify_selection,
            artifact_root=args.artifact_root,
        )
        print(
            json.dumps(
                {
                    "selection_id": selection["selection_id"],
                    "selected_run_id": selection["selected"]["run_id"],
                    "selected_candidate": selection["selected"]["candidate_id"],
                    "verified": True,
                },
                sort_keys=True,
            )
        )
        return

    selection = freeze_model_selection(
        args.artifact_root,
        args.run_id,
        selection_root=args.selection_root,
    )
    print(
        json.dumps(
            {
                "selection_id": selection["selection_id"],
                "selected_run_id": selection["selected"]["run_id"],
                "selected_candidate": selection["selected"]["candidate_id"],
                "path": str(args.selection_root / selection["selection_id"] / "selection.json"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
