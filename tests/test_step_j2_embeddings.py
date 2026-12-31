from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from prompt2pages.data.step_j2_embeddings import (
    EMBEDDING_DIMENSION,
    FrozenCentroids,
    J2Config,
    J2Error,
    embedding_cache_key,
    load_frozen_centroids,
    process_j2,
)


class SimpleTokenizer:
    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        import re

        matches = list(re.finditer(r"\S+", text))
        result = {
            "input_ids": list(range(len(matches) + (2 if add_special_tokens else 0)))
        }
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (match.start(), match.end()) for match in matches
            ]
        return result


def _complete_token_count(text):
    tokenizer = SimpleTokenizer()
    return len(
        tokenizer(
            f"passage: {text}",
            add_special_tokens=True,
        )["input_ids"]
    )


class MockModel:
    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            vector = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
            vector[0] = 1.0 if "related" in text else 0.5
            vector[1] = 0.5 if "unrelated" in text else 0.0
            rows.append(vector)
        return np.vstack(rows)


def _centroids() -> FrozenCentroids:
    related = np.zeros((2, EMBEDDING_DIMENSION), dtype=np.float32)
    related[0, 0] = 1.0
    related[1, 1] = 1.0
    unrelated = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    unrelated[0, 1] = 1.0
    return FrozenCentroids(
        related=related,
        unrelated=unrelated,
        manifest_path="synthetic-manifest.json",
        manifest_version="test-v1",
        manifest_sha256="manifest-hash",
        related_sha256="related-hash",
        unrelated_sha256="unrelated-hash",
        assignments_sha256="assignments-hash",
    )


def _j1(doc_id, *, passed=True, failed=False):
    return {
        "doc_id": doc_id,
        "status": "failed" if failed else "success",
        "lexicon_version": "lexicon_v1",
        "lexicon_sha256": "lex-hash",
        "normalization_version": "sha256-normalized-term-unit-v1",
        "lex_hits": None if failed else (2 if passed else 0),
        "lex_score": None if failed else (2.0 if passed else 0.0),
        "matched_entry_ids": None if failed else [],
        "stage1_pass": None if failed else passed,
        "error_code": "upstream" if failed else None,
        "error_message": "upstream failure" if failed else None,
    }


def test_eligibility_lineage_and_similarity_outputs():
    results = [_j1("pass"), _j1("reject", passed=False), _j1("failed", failed=True)]
    sources = [
        {
            "doc_id": "pass",
            "text": "related text",
            "text_hash": hashlib.sha256(b"related text").hexdigest(),
        },
        {"doc_id": "reject", "text": "related text"},
        {"doc_id": "failed", "text": "related text"},
    ]
    output = process_j2(
        results,
        sources,
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )
    assert [row["j2_status"] for row in output.document_status] == [
        "success",
        "not_eligible_stage1_rejected",
        "not_eligible_j1_failed",
    ]
    assert len(output.chunk_records) == 1
    chunk = output.chunk_records[0]
    assert len(chunk["related_centroid_similarities"]) == 2
    assert len(chunk["unrelated_centroid_similarities"]) == 1
    assert chunk["centroid_margin"] == pytest.approx(
        chunk["rel_max"] - chunk["unrel_max"]
    )
    assert output.embeddings.shape == (1, EMBEDDING_DIMENSION)
    assert np.linalg.norm(output.embeddings[0]) == pytest.approx(1.0)


def test_missing_and_duplicate_source_ids_are_explicit_failures():
    results = [_j1("missing"), _j1("duplicate")]
    sources = [
        {"doc_id": "duplicate", "text": "x"},
        {"doc_id": "duplicate", "text": "y"},
    ]
    output = process_j2(
        results,
        sources,
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )
    assert output.document_status[0]["j2_error_code"] == "SOURCE_NOT_FOUND"
    assert output.document_status[1]["j2_error_code"] == "DUPLICATE_SOURCE_ID"


def test_chunking_is_deterministic_and_uses_dynamic_centroid_counts():
    results = [_j1("doc")]
    sources = [{"doc_id": "doc", "text": " ".join(["related"] * 80)}]
    first = process_j2(
        results,
        sources,
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )
    second = process_j2(
        results,
        sources,
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )
    assert first.document_status == second.document_status
    assert first.chunk_records == second.chunk_records
    assert first.embeddings.tobytes() == second.embeddings.tobytes()
    assert len(first.chunk_records) == 1
    assert _complete_token_count(first.chunk_records[0]["chunk_text"]) <= 512
    assert all(
        len(row["related_centroid_similarities"]) == 2 for row in first.chunk_records
    )


def test_long_input_chunks_with_budget_and_overlap():
    results = [_j1("long-doc")]
    sources = [{"doc_id": "long-doc", "text": " ".join(["related"] * 1200)}]
    first = process_j2(
        results,
        sources,
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )
    second = process_j2(
        results,
        sources,
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )

    chunks = first.chunk_records
    assert len(chunks) > 1
    assert all(_complete_token_count(row["chunk_text"]) <= 512 for row in chunks)
    assert [row["chunk_index"] for row in chunks] == list(range(len(chunks)))
    assert [row["chunk_id"] for row in chunks] == [
        row["chunk_id"] for row in second.chunk_records
    ]
    for previous, current in itertools.pairwise(chunks):
        assert current["token_start"] == previous["token_end"] - 64


def test_source_hash_mismatch_is_explicit():
    output = process_j2(
        [_j1("doc")],
        [{"doc_id": "doc", "text": "x", "text_hash": "wrong"}],
        tokenizer=SimpleTokenizer(),
        model=MockModel(),
        centroids=_centroids(),
    )
    assert output.document_status[0]["j2_status"] == "failed_source_lookup"
    assert output.document_status[0]["j2_error_code"] == "SOURCE_TEXT_HASH_MISMATCH"
    assert not output.chunk_records


def test_invalid_embedding_dimension_is_explicit():
    class BadModel:
        def encode(self, texts, **kwargs):
            return np.zeros((len(texts), 3), dtype=np.float32)

    output = process_j2(
        [_j1("doc")],
        [{"doc_id": "doc", "text": "text"}],
        tokenizer=SimpleTokenizer(),
        model=BadModel(),
        centroids=_centroids(),
    )
    assert output.document_status[0]["j2_status"] == "failed_embedding"
    assert output.chunk_records[0]["embedding_status"] == "failed"
    assert output.embeddings.shape == (0, EMBEDDING_DIMENSION)


def test_cache_identity_changes_with_text_and_revision():
    config = J2Config()
    key = embedding_cache_key(
        source_text_sha256="a", chunk_text_sha256="b", chunk_id="c", config=config
    )
    changed = embedding_cache_key(
        source_text_sha256="a",
        chunk_text_sha256="b",
        chunk_id="c",
        config=J2Config(chunking_version="other"),
    )
    assert key == embedding_cache_key(
        source_text_sha256="a", chunk_text_sha256="b", chunk_id="c", config=config
    )
    assert key != changed


def test_config_rejects_historical_500_token_contract():
    with pytest.raises(J2Error, match="512-token"):
        J2Config(max_complete_input_tokens=500).validate()


def test_centroid_loader_uses_manifest_counts_and_hashes(tmp_path: Path):
    related = np.zeros((2, EMBEDDING_DIMENSION), dtype=np.float32)
    related[0, 0] = 1.0
    related[1, 1] = 1.0
    unrelated = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    unrelated[0, 0] = 1.0
    related_path = tmp_path / "related.npy"
    unrelated_path = tmp_path / "unrelated.npy"
    assignments_path = tmp_path / "assignments.parquet"
    np.save(related_path, related)
    np.save(unrelated_path, unrelated)
    assignments_path.write_bytes(b"synthetic assignments")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "step": "G7",
        "version": "v2",
        "status": "completed",
        "output_paths": {
            "related_centroids": "related.npy",
            "unrelated_centroids": "unrelated.npy",
            "assignments": "assignments.parquet",
        },
        "output_sha256": {
            "related_centroids": digest(related_path),
            "unrelated_centroids": digest(unrelated_path),
            "assignments": digest(assignments_path),
        },
        "final_cluster_counts": {"related": 2, "unrelated": 1},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_frozen_centroids(tmp_path, manifest_path)
    assert loaded.related_count == 2
    assert loaded.unrelated_count == 1
    assert loaded.related_sha256 == digest(related_path)
