from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_g4_merge_small_centroid_clusters import (
    G4ValidationError,
    MIN_CLUSTER_SIZE,
    cosine_similarity,
    merge_small_clusters,
)


def _fixture(class_name: str = "related", sizes: tuple[int, ...] = (15, 16, 17, 18)) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(12)
    rows = sum(sizes)
    embeddings = rng.normal(size=(rows, 384)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    centroids = embeddings[: len(sizes)].copy()
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    records = []
    for label, size in enumerate(sizes):
        for _ in range(size):
            records.append({
                "chunk_id": f"{class_name}-{len(records)}", "doc_id": f"doc-{len(records) // 2}",
                "human_final_label": "unrelated" if class_name == "unrelated" else "discusses",
                "source": "GitHub", "cluster_label": label, "cluster_id": f"{class_name}_c{label + 1:02d}",
            })
    return centroids, pd.DataFrame(records), embeddings


def test_cosine_similarity_and_no_merge_actual_threshold() -> None:
    assert cosine_similarity(np.array([[1, 0]], dtype=np.float32), np.array([[1, 0], [0, 1]], dtype=np.float32)).tolist() == [[1.0, 0.0]]
    centroids, assignments, embeddings = _fixture(sizes=(15, 16, 17, 18))
    final, result, metadata = merge_small_clusters(centroids, assignments, embeddings, class_name="related", expected_k=4)
    np.testing.assert_array_equal(final, centroids)
    pd.testing.assert_frame_equal(result, assignments)
    assert metadata["merge_count"] == 0
    assert min(metadata["final_cluster_sizes"].values()) >= MIN_CLUSTER_SIZE


def test_synthetic_related_merge_recomputes_and_normalizes() -> None:
    centroids, assignments, embeddings = _fixture(sizes=(2, 16, 17, 18))
    final, result, metadata = merge_small_clusters(centroids, assignments, embeddings, class_name="related", expected_k=4)
    assert metadata["merge_count"] == 1
    assert metadata["merge_history"][0]["source_cluster_id"] == "related_c01"
    assert "related_c01" not in set(result.cluster_id)
    assert np.isclose(np.linalg.norm(final[1]), 1.0, atol=1e-6)
    assert len(result) == len(assignments) and result.chunk_id.is_unique
    assert set(result.initial_cluster_id) == set(assignments.cluster_id)


def test_synthetic_unrelated_merge_and_no_cross_class_records() -> None:
    centroids, assignments, embeddings = _fixture("unrelated", (3, 16, 17))
    final, result, metadata = merge_small_clusters(centroids, assignments, embeddings, class_name="unrelated", expected_k=3)
    assert metadata["merge_count"] == 1
    assert set(result.human_final_label) == {"unrelated"}
    assert all(str(value).startswith("unrelated_") for value in result.cluster_id)
    assert final.shape == (2, 384)


def test_nearest_recipient_uses_deterministic_tie_break() -> None:
    centroids, assignments, embeddings = _fixture(sizes=(2, 16, 17, 18))
    centroids[0] = centroids[1]
    final, result, metadata = merge_small_clusters(centroids, assignments, embeddings, class_name="related", expected_k=4)
    assert metadata["merge_history"][0]["recipient_cluster_id"] == "related_c02"
    assert result.cluster_id.eq("related_c02").sum() == 18
    assert np.isfinite(final).all()


def test_multiple_small_clusters_are_processed_deterministically() -> None:
    centroids, assignments, embeddings = _fixture(sizes=(2, 3, 17, 18))
    first = merge_small_clusters(centroids, assignments, embeddings, class_name="related", expected_k=4)
    second = merge_small_clusters(centroids, assignments, embeddings, class_name="related", expected_k=4)
    np.testing.assert_array_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert first[2]["merge_count"] == 2


def test_no_retained_centroid_fails_closed() -> None:
    centroids, assignments, embeddings = _fixture(sizes=(2, 3, 4, 5))
    with pytest.raises(G4ValidationError, match="no retained"):
        merge_small_clusters(centroids, assignments, embeddings, class_name="related", expected_k=4)


def test_bad_cross_class_shape_or_labels_rejected() -> None:
    centroids, assignments, embeddings = _fixture("unrelated", (15, 16, 17))
    assignments.loc[0, "human_final_label"] = "teaches"
    with pytest.raises(G4ValidationError):
        merge_small_clusters(centroids, assignments, embeddings, class_name="unrelated", expected_k=3)
