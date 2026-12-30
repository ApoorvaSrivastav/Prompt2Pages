from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_f_embeddings import sha256_text
from scripts.seeds.inspect_seed_embeddings import (
    InspectionError,
    build_nearest_neighbours,
    compute_pca,
    cosine_similarity_matrix,
    duplicate_diagnostics,
    sample_indices,
    validate_inputs,
)


def _fixture() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    embeddings = np.asarray([[1, 0, 0, 0], [0.99, 0.1, 0, 0], [0, 1, 0, 0], [0.1, 0.99, 0, 0]], dtype="float32")
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    f2 = pd.DataFrame({"chunk_id": ["a", "b", "c", "d"], "human_label": ["teaches", "teaches", "discusses", "discusses"], "chunk_text": ["teach one", "teach two", "discuss one", "discuss two"], "source": ["A", "A", "B", "B"], "source_id": ["a", "a", "b", "b"], "document_id": ["da", "da", "db", "db"]})
    index = f2.drop(columns=["chunk_text"]).copy()
    index["chunk_text_sha256"] = f2.chunk_text.map(sha256_text)
    index["vector_row"] = range(4)
    return embeddings, index, f2


def test_input_validation_and_mapping() -> None:
    embeddings, index, f2 = _fixture()
    validate_inputs(embeddings, index, f2, expected_count=4, expected_dimension=4, expected_label_counts={"teaches": 2, "discusses": 2})
    assert sample_indices(index.human_label, sample_size=1) == [0, 3]


def test_input_validation_rejects_duplicate_ids() -> None:
    embeddings, index, f2 = _fixture()
    f2.loc[1, "chunk_id"] = "a"
    with pytest.raises(InspectionError):
        validate_inputs(embeddings, index, f2)


def test_pca_is_reproducible() -> None:
    embeddings, _, _ = _fixture()
    first, variance = compute_pca(embeddings)
    second, second_variance = compute_pca(embeddings)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(variance, second_variance)


def test_cosine_and_neighbour_mapping() -> None:
    embeddings, index, f2 = _fixture()
    metadata = index.merge(f2[["chunk_id", "chunk_text"]], on="chunk_id")
    similarities = cosine_similarity_matrix(embeddings)
    assert similarities.shape == (4, 4)
    assert similarities[0, 1] > similarities[0, 2]
    neighbours, same, opposite = build_nearest_neighbours(embeddings, metadata, sample_size=1, neighbour_count=1)
    assert len(neighbours) == 4
    assert set(same.neighbour_chunk_id).issubset(set(index.chunk_id))
    assert set(opposite.neighbour_chunk_id).issubset(set(index.chunk_id))


def test_duplicate_and_isolation_outputs_are_deterministic() -> None:
    embeddings, index, f2 = _fixture()
    metadata = index.merge(f2[["chunk_id", "chunk_text", "source"]], on="chunk_id")
    exact, near, isolated = duplicate_diagnostics(metadata, embeddings)
    assert exact.empty
    assert len(near) == 2
    assert near.equals(duplicate_diagnostics(metadata, embeddings)[1])
    assert set(isolated.columns) >= {"chunk_id", "nearest_similarity", "isolation_threshold"}
