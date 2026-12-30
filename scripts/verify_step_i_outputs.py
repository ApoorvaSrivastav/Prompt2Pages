"""Validate completed Step I artifacts without recomputing or overwriting them."""

from pathlib import Path
import hashlib
import json

import pandas as pd

from prompt2pages.data.step_i import REQUIRED_OUTPUT_COLUMNS, stable_term_id


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "data/lexicon/i1_input_manifest.json").read_text())
    processed_path = ROOT / "data/lexicon/i1_processed_records.parquet"
    candidate_path = ROOT / "data/lexicon/lexicon_candidates.parquet"
    processed = pd.read_parquet(processed_path)
    candidate = pd.read_parquet(candidate_path)
    assert list(processed.columns) == REQUIRED_OUTPUT_COLUMNS
    assert len(processed) == 138936
    assert processed.record_id.is_unique
    assert processed.source_category.value_counts().to_dict() == {"prompt": 133559, "fineweb": 5000, "discusses": 289, "teaches": 88}
    assert candidate.term_id.is_unique
    assert len(candidate) == 2179249
    expected_ids = [stable_term_id(term, unit) for term, unit in zip(candidate.normalized_term, candidate.unit_type)]
    assert candidate.term_id.tolist() == expected_ids
    assert manifest["inputs"]["step_a2_fineweb_seed_5k"]["rows"] == 5000
    assert "fineweb-eval" not in manifest["inputs"]["step_a2_fineweb_seed_5k"]["path"]
    print(json.dumps({
        "processed_rows": len(processed),
        "candidate_rows": len(candidate),
        "processed_sha256": sha256(processed_path),
        "candidate_sha256": sha256(candidate_path),
        "unique_processed_ids": int(processed.record_id.nunique()),
        "unique_term_ids": int(candidate.term_id.nunique()),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
