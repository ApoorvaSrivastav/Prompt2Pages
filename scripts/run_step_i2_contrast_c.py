"""Run revised Step I2.1 Contrast C only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt2pages.data.step_i2_contrast_c import run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    print(json.dumps({key: str(value) for key, value in run(ROOT / "configs/step-i2-contrast-c.json", ROOT).items()}, sort_keys=True))
