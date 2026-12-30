"""Run the Step E4 class and source coverage analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from prompt2pages.data.step_e4_coverage import run


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MASTER = ROOT / "data/processed/seed_step_e/step_e_final_master_labels_550.csv"
DEFAULT_BATCH_DIR = ROOT / "data/processed/seed_step_e/step-e-batches-r1-20261226"
DEFAULT_BATCHES = [DEFAULT_BATCH_DIR / f"step_e_batch_{index:02d}.csv" for index in range(1, 6)]
DEFAULT_PILOT = ROOT / "data/processed/seed_step_e/step-e-pilot-r1-20261225/step_e_pilot_final_adjudicated_v1.csv"
DEFAULT_ADJUDICATION_LOG = ROOT / "data/processed/seed_step_e/step-e-pilot-r1-20261225/step_e_pilot_adjudication_log_v1.csv"
DEFAULT_BATCH_METADATA = ROOT / "data/processed/seed_step_e/step-e-batches-r1-20261226/step_e_batches_provenance.parquet"
DEFAULT_PILOT_METADATA = ROOT / "data/processed/seed_step_e/step-e-pilot-r1-20261225/step_e_provenance.parquet"
DEFAULT_OUTPUT = ROOT / "data/processed/seed_step_e/step-e-e4-coverage-r1-20261228"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--batch", type=Path, action="append", dest="batch_paths", default=None,
                        help="One of exactly five supplied main batch CSVs; repeat five times.")
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--pilot-adjudication-log", type=Path, default=DEFAULT_ADJUDICATION_LOG)
    parser.add_argument("--approved-teaches", type=int, default=88,
                        help="Explicit approved final teaches count for the current E4 decision.")
    parser.add_argument("--metadata", type=Path, action="append", dest="metadata_paths", default=None,
                        help="Explicit provenance Parquet; repeat for batch and pilot metadata.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    metadata_paths = args.metadata_paths or [DEFAULT_BATCH_METADATA, DEFAULT_PILOT_METADATA]
    result = run(args.master, metadata_paths, args.output_dir,
                 batch_paths=args.batch_paths or DEFAULT_BATCHES,
                 pilot_path=args.pilot,
                 adjudication_log_path=args.pilot_adjudication_log,
                 approved_teaches=args.approved_teaches)
    print(f"E4 complete: {result['record_count']} records; outputs={args.output_dir}")


if __name__ == "__main__":
    main()
