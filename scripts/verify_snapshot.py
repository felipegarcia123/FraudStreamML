#!/usr/bin/env python3
"""Verify a snapshot manifest, compressed artifact, and source-content hash."""

from __future__ import annotations

import argparse
import json

from fraudstream_ml.snapshots import verify_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", help="path to a snapshot directory")
    args = parser.parse_args()

    manifest = verify_snapshot(args.snapshot)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
