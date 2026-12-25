import json

import pandas as pd
import pytest

from prompt2pages.data.seed_step_d import (
    _annotation_export,
    _load_batch_cache,
    _write_batch_cache,
    parse_screening_response,
    resolve_ollama_model,
    screen_batch,
)


def test_schema_validation_forces_low_confidence_retain():
    assert parse_screening_response('{"decision":"DISCARD","confidence":"low","reason":"uncertain"}')["decision"] == "RETAIN"
    with pytest.raises(ValueError):
        parse_screening_response('{"decision":"MAYBE","confidence":"high","reason":"x"}')


def test_malformed_model_output_is_retained():
    rows = [{"chunk_id": "c1", "doc_id": "d1", "title": "Title", "source_family": "GitHub", "url": "url", "section_path_text": "[]", "chunk_text": "content", "input_text_sha256": "hash"}]
    calls = {"count": 0}

    def broken(*args, **kwargs):
        calls["count"] += 1
        return "not json"

    result = screen_batch(rows, client=object(), model_name="qwen", seed=1, temperature=0.0, max_retries=1, chat_fn=broken)
    assert calls["count"] == 2
    assert result[0]["decision"] == "RETAIN"
    assert result[0]["confidence"] == "low"


def test_valid_screening_result_is_structured():
    rows = [{"chunk_id": "c1", "doc_id": "d1", "title": "Title", "source_family": "GitHub", "url": "url", "section_path_text": "[]", "chunk_text": "content", "input_text_sha256": "hash"}]
    result = screen_batch(rows, client=object(), model_name="qwen", seed=1, temperature=0.0, max_retries=0, chat_fn=lambda *args, **kwargs: json.dumps({"decision": "DISCARD", "confidence": "high", "reason": "Clearly unrelated."}))
    assert result[0]["decision"] == "DISCARD"


def test_model_digest_falls_back_to_ollama_list():
    class FakeClient:
        def show(self, model):
            return {"details": {}}

        def list(self):
            return {"models": [{"model": "qwen2.5:7b", "digest": "sha256:test-digest"}]}

    assert resolve_ollama_model(FakeClient(), "qwen2.5:7b")["model_revision"] == "sha256:test-digest"


def test_batch_cache_and_annotation_sampling_are_deterministic(tmp_path):
    batch_path = tmp_path / "batch.parquet"
    frame = pd.DataFrame([{"chunk_id": "c1"}, {"chunk_id": "c2"}])
    _write_batch_cache(batch_path, frame, "identity")
    cached = _load_batch_cache(batch_path, "identity")
    assert cached is not None and cached["chunk_id"].tolist() == ["c1", "c2"]
    survivors = pd.DataFrame({"chunk_id": ["c1", "c2", "c3"], "doc_id": ["d1", "d2", "d3"], "source_family": ["GitHub"] * 3, "source_id": ["u1", "u2", "u3"], "title": ["t"] * 3, "url": ["u"] * 3, "section_path_text": ["[]"] * 3, "chunk_text": ["x"] * 3})
    first = _annotation_export(survivors, 17)["chunk_id"].tolist()
    second = _annotation_export(survivors, 17)["chunk_id"].tolist()
    assert first == second
