from __future__ import annotations

import pytest

from prompt2pages.data.step_n2_recovery import (
    aggregate_window_rows,
    make_windows,
    token_spans,
    validate_windows,
    window_id,
)


class FakeTokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        spans = []
        offset = 0
        for word in text.split(" "):
            if not word:
                offset += 1
                continue
            spans.append((offset, offset + len(word)))
            offset += len(word) + 1
        result = {"input_ids": list(range(len(spans) + (2 if add_special_tokens else 0)))}
        if return_offsets_mapping:
            result["offset_mapping"] = spans
        return result


class Config:
    max_position_embeddings = 12


def chunk(text):
    return {"chunk_id": "chunk-1", "document_id": "doc-1", "candidate_tier": "tier_1", "chunk_text": text}


def test_short_window_and_special_token_accounting():
    tokenizer = FakeTokenizer()
    windows = make_windows(chunk("one two three"), tokenizer, Config(), overlap=2, classifier_name="protectai")
    assert len(windows) == 1
    assert windows[0]["content_token_count"] == 3
    assert windows[0]["total_input_tokens"] == 5
    validate_windows(windows, 3, overlap=2)


def test_long_windows_cover_all_tokens_with_overlap_and_stable_ids():
    tokenizer = FakeTokenizer()
    text = " ".join(f"word{i}" for i in range(25))
    first = make_windows(chunk(text), tokenizer, Config(), overlap=2, classifier_name="protectai")
    second = make_windows(chunk(text), tokenizer, Config(), overlap=2, classifier_name="protectai")
    assert first == second
    assert len(first) > 1
    assert all(row["total_input_tokens"] <= 12 for row in first)
    validate_windows(first, len(token_spans(tokenizer, text)), overlap=2)
    assert len({row["window_id"] for row in first}) == len(first)


def test_window_id_changes_with_boundaries_and_contract():
    base = window_id("model", "rev", "chunk", 0, 0, 10)
    assert base != window_id("model", "rev", "chunk", 0, 0, 11)
    assert base != window_id("model", "other", "chunk", 0, 0, 10)


def test_invalid_overlap_and_empty_text():
    with pytest.raises(ValueError):
        make_windows(chunk("one two"), FakeTokenizer(), Config(), overlap=10, classifier_name="protectai")
    with pytest.raises(ValueError):
        make_windows(chunk(""), FakeTokenizer(), Config(), classifier_name="protectai")


def test_aggregation_preserves_failed_windows_and_max_mean():
    c = chunk("one")
    rows = [
        {"status": "SUCCESS", "positive_probability": 0.2},
        {"status": "INFERENCE_FAILED", "positive_probability": None},
        {"status": "SUCCESS", "positive_probability": 0.8},
    ]
    result = aggregate_window_rows(rows, c, classifier_name="protectai")
    assert result["window_count"] == 3
    assert result["successful_window_count"] == 2
    assert result["failed_window_count"] == 1
    assert result["positive_probability_max"] == 0.8
    assert result["positive_probability_mean"] == pytest.approx(0.5)
    assert result["inference_status"] == "PARTIAL"
