from __future__ import annotations

import json

import numpy as np
import pandas as pd

from prompt2pages.data.step_i3_clusters import (
    add_review_fields, attach_contexts, cluster_embeddings, load_contexts,
    mean_normalize_context_embeddings, select_representatives, summarize_clusters,
    validate_outputs,
)


def _frame() -> pd.DataFrame:
    rows = []
    for index, (group, unit) in enumerate([("strong_dual_contrast", "unigram"), ("strong_dual_contrast", "unigram"), ("contrast_a_only", "unigram"), ("contrast_a_only", "bigram")]):
        rows.append({"term_id": f"t{index}", "normalized_term": f"term {index}", "unit_type": unit, "candidate_group": group, "proposed_decision": "HUMAN_REVIEW", "contrast_a_score": float(index), "contrast_b_score": float(index), "teaches_doc_freq": 2, "discusses_doc_freq": 2, "prompt_doc_freq": 3, "fineweb_doc_freq": 3, "source_example_ids": json.dumps([f"teaches:r{index}"]), "source_contexts": json.dumps([{"record_id": f"r{index}", "text": f"context {index}", "missing": False}]), "missing_context_count": 0})
    return pd.DataFrame(rows)


def test_mean_context_vectors_are_l2_normalized():
    result = mean_normalize_context_embeddings([np.array([[3.0, 0.0], [0.0, 4.0]], dtype="float32")])
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    assert result.shape == (1, 2)


def test_clustering_never_crosses_group_or_unit():
    frame = _frame()
    embeddings = np.array([[1, 0], [0.99, 0.01], [1, 0], [1, 0]], dtype="float32")
    result = cluster_embeddings(frame, embeddings, eps=0.1, min_samples=2)
    assert not result.groupby("cluster_id")["candidate_group"].nunique().gt(1).any()
    assert not result.groupby("cluster_id")["unit_type"].nunique().gt(1).any()


def test_representatives_are_deterministic_and_review_fields_blank():
    frame = _frame()
    embeddings = np.array([[1, 0], [0.99, 0.01], [1, 0], [1, 0]], dtype="float32")
    clustered = cluster_embeddings(frame, embeddings, eps=0.1, min_samples=2)
    first = select_representatives(clustered, embeddings, seed=7)
    second = select_representatives(clustered, embeddings, seed=7)
    assert first.to_dict("records") == second.to_dict("records")
    review = add_review_fields(clustered, first)
    assert set(review["review_status"]) == {"NOT_REVIEWED"}
    assert set(review["reviewer_final_label"]) == {""}


def test_validation_rejects_missing_source_reference():
    frame = _frame()
    embeddings = np.array([[1, 0], [0.99, 0.01], [1, 0], [1, 0]], dtype="float32")
    clustered = cluster_embeddings(frame, embeddings, eps=0.1, min_samples=2)
    representatives = select_representatives(clustered, embeddings, seed=7)
    review = add_review_fields(clustered, representatives)
    try:
        validate_outputs(clustered, representatives, review, len(frame), {"other"}, "bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283", "0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c")
    except ValueError as exc:
        assert "invalid source reference" in str(exc)
    else:
        raise AssertionError("validation accepted an invalid source reference")


def test_summary_has_one_row_per_cluster():
    frame = _frame()
    embeddings = np.array([[1, 0], [0.99, 0.01], [1, 0], [1, 0]], dtype="float32")
    clustered = cluster_embeddings(frame, embeddings, eps=0.1, min_samples=2)
    reps = select_representatives(clustered, embeddings, seed=7)
    review = add_review_fields(clustered, reps)
    summary = summarize_clusters(review, reps)
    assert set(summary["cluster_id"]) == set(clustered["cluster_id"])
