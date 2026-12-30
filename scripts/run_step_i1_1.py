"""Run the additive revised Step I1.1 unrelated lexical addendum."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt2pages.data.step_i1_1 import run  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    result = run(ROOT / "configs/step-i1-1-unrelated.json", ROOT)
    print(json.dumps({key: str(value) for key, value in result.items()}, sort_keys=True))
