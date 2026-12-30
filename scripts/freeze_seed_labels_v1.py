"""Freeze seed_labels_v1 from the validated Step E and E4 artifacts."""

from pathlib import Path
import argparse

from prompt2pages.data.seed_labels_v1 import freeze

ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = ROOT / "data/processed/seed_step_e/step-e-batches-r1-20261226"
PILOT_DIR = ROOT / "data/processed/seed_step_e/step-e-pilot-r1-20261225"
E4_DIR = ROOT / "data/processed/seed_step_e/step-e-e4-coverage-r1-20261228"
OUTPUT_DIR = ROOT / "data/processed/seed_step_e/seed-labels-v1-r1-20261228"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--e4-dir", type=Path, default=E4_DIR)
    parser.add_argument("--master", type=Path, default=ROOT / "data/processed/seed_step_e/step_e_final_master_labels_550.csv")
    parser.add_argument("--annotation", type=Path, action="append", dest="annotation_paths", default=None)
    args = parser.parse_args()
    annotations = args.annotation_paths or [*(BATCH_DIR / f"step_e_batch_{i:02d}.csv" for i in range(1, 6)), PILOT_DIR / "step_e_pilot_final_adjudicated_v1.csv"]
    manifest = freeze(annotations, args.e4_dir, args.output_dir, args.master)
    print(f"seed_labels_v1 frozen: {manifest['eligible_chunk_count']} records; sha256={manifest['output_file']['sha256']}")


if __name__ == "__main__":
    main()
