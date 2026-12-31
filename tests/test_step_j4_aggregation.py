from __future__ import annotations

import math

import pytest

from prompt2pages.data.step_j4_aggregation import (
    PROMPT_GUARD_MODEL_NAME,
    PROTECTAI_MODEL_NAME,
    J4IntegrityError,
    aggregate_j4,
)


def _j1(doc_id: str, *, eligible: bool = True) -> dict:
    return {
        "doc_id": doc_id,
        "status": "success" if eligible else "failed",
        "lexicon_version": "lexicon_v1",
        "lexicon_sha256": "lex-hash",
        "normalization_version": "normalization-v1",
        "lex_hits": 2 if eligible else None,
        "lex_score": 2.0 if eligible else None,
        "matched_entry_ids": ["lex1_a", "lex1_b"] if eligible else None,
        "stage1_pass": eligible if eligible else None,
        "error_code": None if eligible else "UPSTREAM",
        "error_message": None if eligible else "failed",
    }


def _chunk(doc_id: str, chunk_id: str, index: int, *, embedding_status: str = "success") -> dict:
    return {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "chunk_index": index,
        "embedding_status": embedding_status,
        "rel_max": 0.4 + index if embedding_status == "success" else None,
        "unrel_max": 0.1 + index if embedding_status == "success" else None,
    }


def _classifier(
    doc_id: str,
    chunk_id: str,
    model_name: str,
    score: float,
    *,
    status: str = "success",
) -> dict:
    return {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "model_name": model_name,
        "inference_status": status,
        "prompt_injection_score": score if status == "success" else None,
        "model_id": model_name + "-id",
        "model_revision": "revision",
        "tokenizer_revision": "tokenizer-revision",
    }


def test_aggregates_maxima_margin_and_stable_contributors() -> None:
    chunks = [_chunk("doc", "chunk-b", 1), _chunk("doc", "chunk-a", 0)]
    classifiers = [
        _classifier("doc", "chunk-b", PROTECTAI_MODEL_NAME, 0.8),
        _classifier("doc", "chunk-a", PROTECTAI_MODEL_NAME, 0.8),
        _classifier("doc", "chunk-b", PROMPT_GUARD_MODEL_NAME, 0.7),
        _classifier("doc", "chunk-a", PROMPT_GUARD_MODEL_NAME, 0.2),
    ]
    output = aggregate_j4([_j1("doc")], chunks, classifiers)
    row = output.document_features[0]
    assert row["rel_max"] == pytest.approx(1.4)
    assert row["unrel_max"] == pytest.approx(1.1)
    assert row["centroid_margin"] == pytest.approx(0.3)
    assert row["rel_max_chunk_id"] == "chunk-b"
    assert row["protectai_max"] == pytest.approx(0.8)
    assert row["protectai_max_chunk_id"] == "chunk-a"
    assert row["pg2_max_chunk_id"] == "chunk-b"
    assert row["j4_status"] == "success"


def test_partial_and_missing_signals_remain_explicit() -> None:
    chunks = [_chunk("doc", "a", 0), _chunk("doc", "b", 1, embedding_status="failed")]
    classifiers = [
        _classifier("doc", "a", PROTECTAI_MODEL_NAME, 0.6),
        _classifier("doc", "b", PROTECTAI_MODEL_NAME, 0.0, status="inference_failed"),
    ]
    output = aggregate_j4([_j1("doc")], chunks, classifiers)
    row = output.document_features[0]
    assert row["embedding_status"] == "partial_success"
    assert row["protectai_status"] == "partial_success"
    assert row["pg2_status"] == "no_valid_chunks"
    assert row["pg2_max"] is None
    assert row["pg2_coverage"] == 0.0
    assert row["j4_status"] == "partial_success"


def test_unavailable_artifact_and_not_eligible_document() -> None:
    output = aggregate_j4([_j1("eligible"), _j1("rejected", eligible=False)], None, None)
    eligible, rejected = output.document_features
    assert eligible["embedding_status"] == "unavailable"
    assert eligible["protectai_status"] == "unavailable"
    assert eligible["pg2_status"] == "unavailable"
    assert eligible["rel_max"] is None
    assert rejected["j4_status"] == "not_eligible"
    assert rejected["embedding_status"] == "not_eligible"


def test_no_valid_chunks_is_distinct_from_unavailable() -> None:
    output = aggregate_j4([_j1("doc")], [], [])
    row = output.document_features[0]
    assert row["embedding_status"] == "no_valid_chunks"
    assert row["protectai_status"] == "no_valid_chunks"
    assert row["pg2_status"] == "no_valid_chunks"
    assert row["embedding_coverage"] is None


def test_rejects_duplicate_keys_and_invalid_probabilities() -> None:
    with pytest.raises(J4IntegrityError, match="duplicate chunk key"):
        aggregate_j4([_j1("doc")], [_chunk("doc", "a", 0), _chunk("doc", "a", 0)], [])
    invalid = _classifier("doc", "a", PROTECTAI_MODEL_NAME, math.inf)
    with pytest.raises(J4IntegrityError, match="must be finite"):
        aggregate_j4([_j1("doc")], [_chunk("doc", "a", 0)], [invalid])


def test_stable_output_order_and_reconciliation() -> None:
    output = aggregate_j4(
        [_j1("z"), _j1("a")],
        [_chunk("z", "z1", 0), _chunk("a", "a1", 0)],
        [],
    )
    assert [row["doc_id"] for row in output.document_features] == ["a", "z"]
    assert output.reconciliation["output_documents"] == 2
    assert output.reconciliation["eligible_documents"] == 2
