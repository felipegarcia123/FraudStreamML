#!/usr/bin/env python3
"""Create a content-addressed materialized PaySim snapshot."""

from __future__ import annotations

import argparse
import json

from fraudstream_ml.profiling import DEFAULT_CHUNK_SIZE
from fraudstream_ml.snapshots import DEFAULT_SNAPSHOT_ROOT, create_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="path to the original PaySim CSV")
    parser.add_argument(
        "--snapshot-dir",
        default=str(DEFAULT_SNAPSHOT_ROOT),
        help=f"snapshot root directory (default: {DEFAULT_SNAPSHOT_ROOT})",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"rows per Pandera validation block (default: {DEFAULT_CHUNK_SIZE})",
    )
    args = parser.parse_args()

    result = create_snapshot(args.source, args.snapshot_dir, chunksize=args.chunksize)
    print(
        json.dumps(
            {
                "snapshot_id": result.snapshot_id,
                "path": str(result.path),
                "created": result.created,
                "manifest": result.manifest,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
