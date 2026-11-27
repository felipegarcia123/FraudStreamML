"""Train the streaming Sprint 02 logistic baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fraudstream_ml.baseline import load_baseline_config, train_baseline


def main() -> None:
    config, _ = load_baseline_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Path to the immutable snapshot directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/baseline_model.json"),
        help="Small JSON model and validation report (default: reports/baseline_model.json)",
    )
    parser.add_argument("--chunksize", type=int, default=config["chunksize"])
    parser.add_argument("--seed", type=int, default=config["random_seed"])
    args = parser.parse_args()

    result = train_baseline(
        args.snapshot,
        args.output,
        chunksize=args.chunksize,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "snapshot_id": result["reproducibility"]["snapshot_id"],
                "selected_variant": result["selection"]["selected_variant"],
                "validation_average_precision": result["validation"][
                    result["selection"]["selected_variant"]
                ]["average_precision"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
