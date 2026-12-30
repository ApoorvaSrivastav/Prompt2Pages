from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.seeds.analyze_step_f5_directions import (
    F5Error,
    _bootstrap_direction,
    bootstrap_results,
    cosine,
    document_label_representations,
    pairwise_direction_results,
    source_centroids_and_directions,
    unit_normalize,
    validate_f3_manifest_hash,
)


def _fixture() -> tuple[np.ndarray, pd.DataFrame]:
    vectors = np.asarray([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [1, 0.05], [0.05, 1], [1, 0.02], [0.02, 1]], dtype="float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = pd.DataFrame({"chunk_id": list("abcdefgh"), "document_id": ["d1", "d1", "d2", "d2", "d3", "d4", "d5", "d6"], "source": ["GitHub"] * 4 + ["LessWrong", "LessWrong", "arXiv", "arXiv"], "human_label": ["teaches", "teaches", "discusses", "discusses", "teaches", "discusses", "teaches", "discusses"], "vector_row": range(8), "chunk_text_sha256": [str(i) for i in range(8)]})
    return vectors, index


def test_document_balanced_representations_and_direction() -> None:
    vectors, index = _fixture()
    document_vectors = document_label_representations(vectors, index)
    assert len(document_vectors) == 6
    _, direction_index, centroids, directions = source_centroids_and_directions(document_vectors)
    assert centroids.shape == (6, 2)
    assert directions.shape == (3, 2)
    assert direction_index.loc[direction_index.source == "GitHub", "teaches_parent_documents"].item() == 1
    assert np.allclose(np.linalg.norm(directions, axis=1), 1)


def test_cosine_and_pairwise_results() -> None:
    left, _ = unit_normalize(np.asarray([1.0, 0.0]))
    right, _ = unit_normalize(np.asarray([0.0, 1.0]))
    assert cosine(left, right) == 0.0
    frame, matrix = pairwise_direction_results(np.asarray([left, right, left]))
    assert len(frame) == 3
    assert matrix[0, 1] == 0.0
    assert matrix[0, 2] == 1.0


def test_bootstrap_preserves_parent_document_label_relationship() -> None:
    vectors, index = _fixture()
    document_vectors = document_label_representations(vectors, index)
    sampled = _bootstrap_direction(document_vectors[document_vectors.source == "GitHub"], ["d1", "d2"])
    assert sampled is not None
    assert sampled[1] > 0


def test_bootstrap_is_deterministic_and_records_invalid_replicates() -> None:
    vectors, index = _fixture()
    document_vectors = document_label_representations(vectors, index)
    _, _, _, directions = source_centroids_and_directions(document_vectors)
    first, first_summary = bootstrap_results(document_vectors, directions, replicates=20, seed=42)
    second, second_summary = bootstrap_results(document_vectors, directions, replicates=20, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert first_summary == second_summary
    assert first_summary["invalid_direction_replicates_by_source"]["GitHub"] >= 0


def test_validation_rejects_manifest_embedding_hash_mismatch() -> None:
    manifest = {"output_sha256": {"embeddings": "not-the-current-hash"}}
    with pytest.raises(F5Error, match="manifest hash"):
        validate_f3_manifest_hash(manifest, "current-hash")
