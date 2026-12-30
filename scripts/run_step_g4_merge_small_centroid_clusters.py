"""Run Step G4 small-cluster merging and final centroid consolidation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prompt2pages.data.step_g4_merge_small_centroid_clusters import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = run(args.root, args.output_dir)
    print(json.dumps({"status": result["status"], "manifest": str(result["outputs"]["manifest"])}, sort_keys=True))


if __name__ == "__main__":
    main()
