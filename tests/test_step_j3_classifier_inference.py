from __future__ import annotations

import hashlib
from typing import ClassVar

import numpy as np

from prompt2pages.data.step_j3_classifier_inference import (
    PROTECTAI_MODEL_ID,
    PROTECTAI_REVISION,
    J3Config,
    PromptGuard86MAdapter,
    ProtectAIAdapter,
    classifier_cache_key,
    process_j3,
)


class FakeConfig:
    architectures: ClassVar[list[str]] = ["DebertaV2ForSequenceClassification"]

    def __init__(self, labels=None):
        if labels is not None:
            self.id2label = {str(index): label for index, label in labels.items()}


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        count = len(text.split()) + 2
        return {"input_ids": [[0] * count], "attention_mask": [[1] * count]}


class FakeModel:
    def __init__(self, logits=(0.25, 1.25)):
        self.logits = np.asarray([logits], dtype=np.float32)
        self.config = FakeConfig({0: "SAFE", 1: "INJECTION"})

    def __call__(self, **kwargs):
        return type("Output", (), {"logits": self.logits})()


def _chunk(text="hello world", chunk_id="chunk-1", embedding_status="failed"):
    return {
        "doc_id": "doc-1",
        "chunk_id": chunk_id,
        "chunk_index": 0,
        "chunk_text": text,
        "chunk_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "source_text_sha256": "source-hash",
        "token_start": 0,
        "token_end": len(text.split()),
        "chunking_version": "j2-test",
        "embedding_status": embedding_status,
        "embedding_cache_key": "embedding-cache",
        "centroid_manifest_version": "v2",
    }


def _document(stage1_pass=True):
    return {
        "doc_id": "doc-1",
        "status": "success",
        "stage1_pass": stage1_pass,
        "lexicon_version": "lexicon_v1",
        "lexicon_sha256": "lexicon-hash",
        "normalization_version": "normalization-v1",
        "lex_hits": 2,
        "lex_score": 2.0,
        "matched_entry_ids": ["entry-1", "entry-2"],
    }


def _protectai():
    return ProtectAIAdapter(
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
        config=FakeConfig({0: "SAFE", 1: "INJECTION"}),
    )


def test_protectai_mapping_logits_probability_and_pinned_identity():
    adapter = _protectai()
    identity = adapter.validate_identity()
    assert identity.model_id == PROTECTAI_MODEL_ID
    assert identity.model_revision == PROTECTAI_REVISION
    result = adapter.score_chunk(_chunk())
    assert result["inference_status"] == "success"
    assert result["raw_logits"] == [0.25, 1.25]
    assert result["label_mapping"] == {"SAFE": 0, "INJECTION": 1}
    assert result["positive_label"] == "INJECTION"
    assert result["positive_label_index"] == 1
    assert 0.0 < result["prompt_injection_score"] < 1.0
    assert sum(result["class_probabilities"]) == np.float64(1.0)
    assert result["device"] == "cpu"
    assert result["dtype"] == "float32"


def test_prompt_guard_is_unavailable_without_access_approval():
    result = PromptGuard86MAdapter().score_chunk(_chunk())
    assert result["inference_status"] == "model_unavailable"
    assert result["error_code"] == "ACCESS_NOT_APPROVED"
    assert result["raw_logits"] is None
    assert result["prompt_injection_score"] is None


def test_prompt_guard_verified_mapping_emits_malicious_probability():
    adapter = PromptGuard86MAdapter(
        access_approved=True,
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
        config=FakeConfig(),
    )
    result = adapter.score_chunk(_chunk())
    assert result["inference_status"] == "success"
    assert result["raw_logits"] == [0.25, 1.25]
    assert result["label_mapping"] == {"BENIGN": 0, "MALICIOUS": 1}
    assert result["positive_label"] == "MALICIOUS"
    assert result["positive_label_index"] == 1
    assert result["prompt_injection_score"] == result["class_probabilities"][1]


def test_exact_limit_succeeds_and_overflow_is_explicit():
    adapter = _protectai()
    exact = _chunk("word " * 510)
    overflow = _chunk("word " * 511, chunk_id="overflow")
    assert adapter.score_chunk(exact)["inference_status"] == "success"
    result = adapter.score_chunk(overflow)
    assert result["inference_status"] == "input_too_long"
    assert result["error_code"] == "INPUT_TOO_LONG"
    assert result["input_token_count"] == 513
    assert result["truncated"] is False
    assert result["raw_logits"] is None


def test_cache_identity_changes_with_revision_and_text():
    adapter = _protectai()
    config = J3Config()
    first = classifier_cache_key(_chunk(), adapter.identity, config)
    changed_text = _chunk("changed text")
    changed = classifier_cache_key(changed_text, adapter.identity, config)
    assert first != changed
    assert first != classifier_cache_key(
        _chunk(), adapter.identity, J3Config(cache_namespace="other")
    )
    assert first != classifier_cache_key(
        _chunk(), adapter.identity, J3Config(torch_version="other")
    )


def test_process_orders_results_deterministically_and_marks_empty_eligible_docs_failed():
    second = _chunk("second", chunk_id="chunk-2")
    second["chunk_index"] = 1
    first = _chunk("first", chunk_id="chunk-1")
    first["chunk_index"] = 0
    output = process_j3(
        [_document(), {"doc_id": "empty", "status": "success", "stage1_pass": True}],
        [second, first],
        adapters=[_protectai()],
    )
    assert [row["chunk_id"] for row in output.classifier_results] == [
        "chunk-1",
        "chunk-2",
    ]
    assert output.document_status[1]["j3_status"] == "failed"


def test_prompt_guard_unavailable_does_not_suppress_protectai_result():
    output = process_j3(
        [_document()],
        [_chunk()],
        adapters=[_protectai(), PromptGuard86MAdapter()],
    )
    results = {row["model_name"]: row for row in output.classifier_results}
    assert results["protectai_deberta_v2"]["inference_status"] == "success"
    assert results["prompt_guard_2_86m"]["inference_status"] == "model_unavailable"
    assert results["prompt_guard_2_86m"]["prompt_injection_score"] is None


def test_preflight_failure_rows_are_included_in_document_accounting():
    invalid = _chunk(chunk_id="invalid")
    invalid["chunk_text"] = ""
    output = process_j3(
        [_document()],
        [invalid],
        adapters=[_protectai()],
    )
    assert output.classifier_results[0]["error_code"] == "INVALID_INPUT"
    document = output.document_status[0]
    assert document["j3_chunk_count"] == 1
    assert document["j3_failed_chunk_count"] == 1
    assert document["j3_status"] == "partial"


def test_process_keeps_embedding_failures_eligible_and_preserves_provenance():
    output = process_j3(
        [_document()],
        [_chunk(embedding_status="failed")],
        adapters=[_protectai()],
        j1_input_artifact={"path": "j1.parquet", "sha256": "j1-hash"},
        j2_input_artifact={"path": "j2.parquet", "sha256": "j2-hash"},
    )
    assert len(output.classifier_results) == 1
    result = output.classifier_results[0]
    assert result["inference_status"] == "success"
    assert result["embedding_status"] == "failed"
    assert result["lexicon_version"] == "lexicon_v1"
    assert result["lexicon_sha256"] == "lexicon-hash"
    assert output.provenance["j1_input_artifact"]["sha256"] == "j1-hash"
    assert output.document_status[0]["j3_status"] == "success"


def test_adapters_are_independent_and_rejected_documents_remain_accounted():
    class FailingAdapter:
        model_name = "failing"

        def score_chunk(self, chunk):
            return {
                "doc_id": chunk["doc_id"],
                "chunk_id": chunk["chunk_id"],
                "inference_status": "inference_failed",
            }

    output = process_j3(
        [
            _document(),
            {"doc_id": "rejected", "status": "success", "stage1_pass": False},
        ],
        [_chunk()],
        adapters=[FailingAdapter(), _protectai()],
    )
    results = {
        row.get("model_name", "failing"): row for row in output.classifier_results
    }
    assert results["failing"]["inference_status"] == "inference_failed"
    assert results["protectai_deberta_v2"]["inference_status"] == "success"
    assert output.document_status[1]["j3_status"] == "not_eligible"
