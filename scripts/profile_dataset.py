#!/usr/bin/env python3
"""Validate and write a deterministic PaySim data profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fraudstream_ml.profiling import DEFAULT_CHUNK_SIZE, profile_csv

DEFAULT_DATASET = Path("data/PS_20174392719_1491204439457_log.csv")
DEFAULT_REPORT = Path("reports/paysim_profile.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"rows per in-memory chunk (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_REPORT),
        help=f"JSON report path, or '-' for stdout (default: {DEFAULT_REPORT})",
    )
    args = parser.parse_args()

    report = profile_csv(args.dataset, chunksize=args.chunksize)
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output == "-":
        sys.stdout.write(serialized)
        return

    report_path = Path(args.output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(serialized, encoding="utf-8")
    print(f"Wrote profile report: {report_path}")


if __name__ == "__main__":
    main()
