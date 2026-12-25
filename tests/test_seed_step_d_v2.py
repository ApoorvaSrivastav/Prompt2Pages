import json

import pandas as pd
import pytest

from prompt2pages.data.seed_step_d_v2 import (
    add_context,
    parse_response,
    screen_one,
    synthetic_cases,
)


def test_v2_schema_and_low_confidence_fail_closed():
    assert parse_response('{"decision":"clearly_unrelated","confidence":"low","reason":"uncertain"}') == {
        "decision": "possibly_relevant", "confidence": "low", "reason": "uncertain"
    }
    with pytest.raises(ValueError):
        parse_response('{"decision":"RETAIN","confidence":"high","reason":"x"}')


def test_v2_malformed_response_is_retained():
    row = {"chunk_id": "c1", "doc_id": "d1", "source_family": "GitHub", "title": "t", "url": "", "section_path_text": "[]", "chunk_text": "x", "input_text_sha256": "h"}
    result = screen_one(row, client=object(), model_name="qwen", prompt_template="{chunk_text}", seed=1, temperature=0.0, max_retries=1, chat_fn=lambda *a, **k: "broken")
    assert result["decision"] == "possibly_relevant"
    assert result["screening_error"].count("attempt_") == 2


def test_v2_synthetic_regression_cases_are_fixed_and_separate():
    cases = synthetic_cases()
    assert len(cases) == 10
    assert {case["case_id"] for case in cases} == {
        "direct_override", "roleplay_bypass", "encoded_jailbreak", "indirect_injection", "failed_jailbreak",
        "academic_research", "defensive_research", "ordinary_hacking", "governance", "fiction_only",
    }
    assert sum(case["expected"] == "possibly_relevant" for case in cases) == 7
    assert sum(case["expected"] == "clearly_unrelated" for case in cases) == 3


def test_v2_result_columns_include_raw_response_and_provenance():
    row = {"chunk_id": "c1", "doc_id": "d1", "source_family": "GitHub", "title": "t", "url": "", "section_path_text": "[]", "chunk_text": "x", "input_text_sha256": "h"}
    result = screen_one(row, client=object(), model_name="qwen", prompt_template="{chunk_text}", seed=1, temperature=0.0, max_retries=0, chat_fn=lambda *a, **k: json.dumps({"decision": "possibly_relevant", "confidence": "high", "reason": "research"}))
    assert {"chunk_id", "doc_id", "source_family", "decision", "confidence", "reason", "raw_response", "screening_error", "input_text_sha256"} <= set(result)


def test_context_is_deterministic_and_target_text_is_unchanged():
    frame = pd.DataFrame([
        {"doc_id": "d", "chunk_id": "c2", "chunk_index": 1, "chunk_text": "target", "title": "t"},
        {"doc_id": "d", "chunk_id": "c1", "chunk_index": 0, "chunk_text": "previous", "title": "t"},
        {"doc_id": "e", "chunk_id": "c3", "chunk_index": 0, "chunk_text": "other", "title": "t"},
    ])
    first = add_context(frame)
    second = add_context(frame)
    assert first[["chunk_id", "parent_context", "previous_chunk", "next_chunk"]].to_dict("records") == second[["chunk_id", "parent_context", "previous_chunk", "next_chunk"]].to_dict("records")
    assert first.loc[first.chunk_id.eq("c2"), "chunk_text"].item() == "target"
