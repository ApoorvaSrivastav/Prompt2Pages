from __future__ import annotations

import pytest

from prompt2pages.data.step_o2_independent_verification import (
    O2IntegrityError,
    assign_bands_independently,
    compare_features,
    reconstruct_expected_features,
)


def _inputs():
    docs = [{"document_id": "d1", "active_candidate": True, "candidate_tier": "tier_1", "lex_hits": 2, "lex_score": 2.0, "stage1_pass": False}, {"document_id": "d2", "active_candidate": True, "candidate_tier": "tier_2", "lex_hits": 1, "lex_score": 1.0, "stage1_pass": False}]
    chunks = [{"document_id": "d1", "chunk_id": "c1", "chunk_index": 0}, {"document_id": "d1", "chunk_id": "c2", "chunk_index": 1}, {"document_id": "d2", "chunk_id": "c3", "chunk_index": 0}]
    manifest = [{"document_id": "d1", "chunk_count": 2}, {"document_id": "d2", "chunk_count": 1}]
    e5 = [{"document_id": "d1", "chunk_id": "c1", "status": "SUCCESS", "rel_max": 0.9, "unrel_max": 0.2}, {"document_id": "d1", "chunk_id": "c2", "status": "SUCCESS", "rel_max": 0.8, "unrel_max": 0.4}, {"document_id": "d2", "chunk_id": "c3", "status": "SUCCESS", "rel_max": 0.5, "unrel_max": 0.6}]
    def classifier(values):
        return [{"document_id": doc, "chunk_id": chunk, "inference_status": "SUCCESS", "positive_probability_max": value, "positive_probability_mean": value} for (doc, chunk), value in zip((("d1", "c1"), ("d1", "c2"), ("d2", "c3")), values)]
    return docs, chunks, manifest, e5, classifier([0.1, 0.8, 0.3]), classifier([0.2, 0.7, 0.4])


def test_independent_feature_reconstruction_uses_document_maxima():
    rows, diagnostics = reconstruct_expected_features(*_inputs())
    d1 = rows[0]
    assert d1["rel_max"] == pytest.approx(0.9)
    assert d1["unrel_max"] == pytest.approx(0.4)
    assert d1["centroid_margin"] == pytest.approx(0.5)
    assert d1["centroid_margin"] != pytest.approx(0.7)
    assert diagnostics["chunks"] == 3


def test_duplicate_chunk_detection_and_feature_mismatch():
    args = list(_inputs())
    args[1] = args[1] + [dict(args[1][0])]
    with pytest.raises(O2IntegrityError, match="duplicate chunk"):
        reconstruct_expected_features(*args)
    expected = [{"doc_id": "d", "lex_hits": 1, "lex_score": 1.0, "rel_max": 0.5, "unrel_max": 0.2, "centroid_margin": 0.3, "protectai_max": 0.4, "pg2_max": 0.5}]
    observed = [dict(expected[0], pg2_max=0.6)]
    assert compare_features(expected, observed)["pg2_max"]["mismatches"] == 1


def test_independent_j5_quantiles_and_ties():
    rows = [{"doc_id": str(i), "centroid_margin": float(i), "rel_max": float(i) + 1, "unrel_max": 1.0} for i in range(10)]
    boundaries, assignments, counts = assign_bands_independently(rows)
    assert boundaries["centroid_margin"] == pytest.approx((1.8, 3.6, 5.4, 7.2))
    assert len(assignments) == 10
    assert sum(counts.values()) == 10
