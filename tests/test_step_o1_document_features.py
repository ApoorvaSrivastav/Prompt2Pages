from __future__ import annotations

import pytest

from prompt2pages.data.step_o1_document_features import O1IntegrityError, aggregate_o1


def _inputs():
    docs = [
        {"document_id": "d2", "active_candidate": True, "candidate_tier": "tier_2", "lex_hits": 1, "lex_score": 1.0, "stage1_pass": False, "status": "success"},
        {"document_id": "d1", "active_candidate": True, "candidate_tier": "tier_1", "lex_hits": 2, "lex_score": 2.0, "stage1_pass": False, "status": "success"},
    ]
    chunks = [
        {"document_id": "d1", "chunk_id": "c1", "chunk_index": 0},
        {"document_id": "d1", "chunk_id": "c2", "chunk_index": 1},
        {"document_id": "d2", "chunk_id": "c3", "chunk_index": 0},
    ]
    manifest = [{"document_id": "d1", "chunk_count": 2, "processing_status": "SUCCESS"}, {"document_id": "d2", "chunk_count": 1, "processing_status": "SUCCESS"}]
    e5 = [
        {"document_id": "d1", "chunk_id": "c1", "status": "SUCCESS", "rel_max": 0.9, "unrel_max": 0.2},
        {"document_id": "d1", "chunk_id": "c2", "status": "SUCCESS", "rel_max": 0.8, "unrel_max": 0.4},
        {"document_id": "d2", "chunk_id": "c3", "status": "SUCCESS", "rel_max": 0.5, "unrel_max": 0.6},
    ]
    def classifier(model: str, values: list[float]):
        return [
            {"document_id": doc, "chunk_id": chunk, "inference_status": "SUCCESS", "positive_probability_max": value, "positive_probability_mean": value, "classifier_model_id": model, "classifier_revision": "r", "tokenizer_revision": "r"}
            for (doc, chunk), value in zip((("d1", "c1"), ("d1", "c2"), ("d2", "c3")), values)
        ]
    return docs, chunks, manifest, e5, classifier("protectai", [0.1, 0.8, 0.3]), classifier("pg2", [0.2, 0.7, 0.4])


def test_aggregate_preserves_population_lexical_values_and_uses_document_maxima():
    output = aggregate_o1(*_inputs())
    rows = {row["doc_id"]: row for row in output.document_features}
    assert list(rows) == ["d1", "d2"]
    assert rows["d1"]["lex_hits"] == 2
    assert rows["d1"]["stage1_pass"] is False
    assert rows["d1"]["rel_max"] == pytest.approx(0.9)
    assert rows["d1"]["unrel_max"] == pytest.approx(0.4)
    assert rows["d1"]["centroid_margin"] == pytest.approx(0.5)
    assert rows["d1"]["protectai_max"] == pytest.approx(0.8)
    assert rows["d1"]["pg2_max"] == pytest.approx(0.7)
    assert len(output.aggregation_provenance) == 10


def test_duplicate_or_missing_chunk_is_rejected():
    args = list(_inputs())
    args[1] = args[1] + [dict(args[1][0])]
    with pytest.raises(O1IntegrityError, match="duplicate chunk key"):
        aggregate_o1(*args)


def test_classifier_missing_chunk_is_rejected():
    args = list(_inputs())
    args[4] = args[4][:-1]
    with pytest.raises(O1IntegrityError, match="population mismatch"):
        aggregate_o1(*args)
