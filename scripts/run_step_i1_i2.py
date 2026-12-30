"""Execute Step I1 text processing and I2 lexical contrasts."""

from pathlib import Path
import json

from prompt2pages.data.step_i import run


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    result = run(ROOT / "configs/step-i1-i2.json", ROOT)
    print(json.dumps({
        "processed_rows": len(result["processed"]),
        "candidate_rows": len(result["candidate"]),
        "processed_sha256": result["processed_hash"],
        "candidate_sha256": result["candidate_hash"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
