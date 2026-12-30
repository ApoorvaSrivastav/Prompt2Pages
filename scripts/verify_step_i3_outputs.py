"""Validate I3 coverage and evidence preservation without changing artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from prompt2pages.data.step_i3 import DECISIONS, GROUPS, parse_source_examples


ROOT = Path(__file__).resolve().parents[1]
I1 = ROOT / "data/lexicon/i1_processed_records.parquet"
I2 = ROOT / "data/lexicon/lexicon_candidates.parquet"
I3 = ROOT / "data/lexicon/i3_candidate_review.parquet"
EXPECTED = {
    I1: "bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283",
    I2: "0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    assert all(sha256(path) == expected for path, expected in EXPECTED.items())
    source_ids = set()
    for batch in pq.ParquetFile(I1).iter_batches(batch_size=8192, columns=["record_id", "source_category"]):
        for row in batch.to_pylist():
            assert row["source_category"] in {"teaches", "discusses", "prompt", "fineweb"}
            source_ids.add(row["record_id"])

    candidate_batches = pq.ParquetFile(I2).iter_batches(batch_size=8192)
    review_batches = pq.ParquetFile(I3).iter_batches(batch_size=8192)
    candidate_schema = pq.ParquetFile(I2).schema_arrow.names
    review_schema = pq.ParquetFile(I3).schema_arrow.names
    assert review_schema[:len(candidate_schema)] == candidate_schema
    i2_count = i3_count = 0
    seen_terms = set()
    decisions = {key: 0 for key in DECISIONS}
    for candidate_batch, review_batch in zip(candidate_batches, review_batches):
        candidate_rows = candidate_batch.to_pylist()
        review_rows = review_batch.to_pylist()
        assert len(candidate_rows) == len(review_rows)
        for original, reviewed in zip(candidate_rows, review_rows):
            assert all(reviewed[field] == original[field] for field in candidate_schema)
            assert reviewed["term_id"] not in seen_terms
            seen_terms.add(reviewed["term_id"])
            assert reviewed["candidate_group"] in GROUPS
            assert reviewed["proposed_decision"] in DECISIONS
            assert reviewed["decision_reason"]
            decisions[reviewed["proposed_decision"]] += 1
            for example in parse_source_examples(reviewed["source_example_ids"]):
                _, _, record_id = example.partition(":")
                assert record_id in source_ids
            if original["contrast_a_score"] is not None:
                assert reviewed["contrast_a_rank"] is not None
            if original["contrast_b_score"] is not None:
                assert reviewed["contrast_b_rank"] is not None
        i2_count += len(candidate_rows)
        i3_count += len(review_rows)
    assert i2_count == i3_count == len(seen_terms)
    assert i3_count == 2179249
    print(json.dumps({"i2_count": i2_count, "i3_count": i3_count, "unique_term_ids": len(seen_terms), "decisions": decisions, "frozen_hashes_unchanged": True}, sort_keys=True))


if __name__ == "__main__":
    main()
