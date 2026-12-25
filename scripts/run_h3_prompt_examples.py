"""CLI entry point for the frozen H3 prompt corpus transformation."""

from __future__ import annotations

import json
from pathlib import Path

from prompt2pages.data.prompt_examples_h3 import run_h3


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config_path = ROOT / "configs/step-h3-normalization-dedup.yaml"
    # The configuration is intentionally JSON-compatible YAML so the runner has
    # no dependency on parsing untrusted dataset content.
    config = json.loads((ROOT / "configs/step-h3-normalization-dedup.json").read_text(encoding="utf-8"))
    result = run_h3(
        input_path=ROOT / config["input_path"],
        canonical_path=ROOT / config["canonical_output_path"],
        duplicate_path=ROOT / config["duplicate_output_path"],
        manifest_path=ROOT / config["manifest_output_path"],
        report_path=ROOT / config["report_output_path"],
        config=config,
    )
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()

