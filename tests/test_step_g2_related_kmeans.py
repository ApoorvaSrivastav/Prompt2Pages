from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_g2_related_kmeans import (
    EXPECTED_DIMENSION,
    G2ValidationError,
    cluster_related,
)


def _fixtures() -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(377, EXPECTED_DIMENSION)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    index = pd.DataFrame({
        "chunk_id": [f"chunk-{i}" for i in range(377)],
        "doc_id": [f"doc-{i // 2}" for i in range(377)],
        "human_final_label": ["teaches"] * 88 + ["discusses"] * 289,
        "source": ["GitHub", "LessWrong", "arXiv"] * 125 + ["GitHub", "LessWrong"],
        "original_f7_vector_row": np.arange(377),
    })
    return matrix, index


def test_exact_k4_complete_assignments_and_provenance() -> None:
    matrix, index = _fixtures()
    centroids, assignments, diagnostics = cluster_related(matrix, index)
    assert centroids.shape == (4, 384)
    assert len(assignments) == 377
    assert assignments.cluster_id.notna().all()
    assert assignments.chunk_id.tolist() == index.chunk_id.tolist()
    assert assignments.doc_id.tolist() == index.doc_id.tolist()
    assert assignments.human_final_label.tolist() == index.human_final_label.tolist()
    assert set(assignments.cluster_id) == {"related_c01", "related_c02", "related_c03", "related_c04"}
    assert sum(diagnostics["cluster_sizes"]) == 377


def test_centroids_are_finite_and_l2_normalized() -> None:
    matrix, index = _fixtures()
    centroids, _, _ = cluster_related(matrix, index)
    assert centroids.dtype == np.float32
    assert np.isfinite(centroids).all()
    np.testing.assert_allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-6)


def test_execution_is_deterministic() -> None:
    matrix, index = _fixtures()
    first = cluster_related(matrix, index)
    second = cluster_related(matrix, index)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1].cluster_label, second[1].cluster_label)


def test_no_unrelated_records_and_input_immutability() -> None:
    matrix, index = _fixtures()
    original_matrix = matrix.copy()
    original_index = index.copy(deep=True)
    _, assignments, _ = cluster_related(matrix, index)
    assert "unrelated" not in set(assignments.human_final_label)
    np.testing.assert_array_equal(matrix, original_matrix)
    pd.testing.assert_frame_equal(index, original_index)


def test_bad_dimension_rejected() -> None:
    matrix, index = _fixtures()
    with pytest.raises(G2ValidationError, match="shape"):
        cluster_related(matrix[:, :10], index)


def test_nonfinite_and_unnormalized_inputs_rejected() -> None:
    matrix, index = _fixtures()
    bad = matrix.copy()
    bad[0, 0] = np.nan
    with pytest.raises(G2ValidationError, match="NaN"):
        cluster_related(bad, index)
    bad = matrix.copy()
    bad[0] *= 2
    with pytest.raises(G2ValidationError, match="normalized"):
        cluster_related(bad, index)


def test_duplicate_chunk_ids_rejected() -> None:
    matrix, index = _fixtures()
    index.loc[1, "chunk_id"] = index.loc[0, "chunk_id"]
    with pytest.raises(G2ValidationError, match="unique"):
        cluster_related(matrix, index)
