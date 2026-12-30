from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_g3_unrelated_kmeans import (
    EXPECTED_DIMENSION,
    G3ValidationError,
    _validate_inputs,
    cluster_unrelated,
)


ROOT = Path(__file__).resolve().parents[1]


def _fixtures() -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(173, EXPECTED_DIMENSION)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    index = pd.DataFrame({
        "chunk_id": [f"chunk-{i}" for i in range(173)],
        "doc_id": [f"doc-{i // 2}" for i in range(173)],
        "human_final_label": ["unrelated"] * 173,
        "source": ["GitHub", "LessWrong", "arXiv"] * 57 + ["GitHub", "LessWrong"],
        "original_f7_vector_row": np.arange(377, 550),
    })
    return matrix, index


def test_exact_k3_complete_assignments_and_provenance() -> None:
    matrix, index = _fixtures()
    centroids, assignments, diagnostics = cluster_unrelated(matrix, index)
    assert centroids.shape == (3, 384)
    assert len(assignments) == 173
    assert assignments.cluster_id.notna().all()
    assert assignments.chunk_id.tolist() == index.chunk_id.tolist()
    assert assignments.doc_id.tolist() == index.doc_id.tolist()
    assert assignments.source.tolist() == index.source.tolist()
    assert set(assignments.human_final_label) == {"unrelated"}
    assert set(assignments.cluster_id) == {"unrelated_c01", "unrelated_c02", "unrelated_c03"}
    assert sum(diagnostics["cluster_sizes"]) == 173


def test_centroids_are_finite_and_normalized() -> None:
    matrix, index = _fixtures()
    centroids, _, _ = cluster_unrelated(matrix, index)
    assert centroids.dtype == np.float32
    assert np.isfinite(centroids).all()
    np.testing.assert_allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-6)


def test_execution_is_deterministic() -> None:
    matrix, index = _fixtures()
    first = cluster_unrelated(matrix, index)
    second = cluster_unrelated(matrix, index)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1].cluster_label, second[1].cluster_label)


def test_no_related_records_and_input_immutability() -> None:
    matrix, index = _fixtures()
    original_matrix = matrix.copy()
    original_index = index.copy(deep=True)
    _, assignments, _ = cluster_unrelated(matrix, index)
    assert not set(assignments.human_final_label).intersection({"teaches", "discusses"})
    np.testing.assert_array_equal(matrix, original_matrix)
    pd.testing.assert_frame_equal(index, original_index)


def test_invalid_membership_and_shape_rejected() -> None:
    matrix, index = _fixtures()
    index.loc[0, "human_final_label"] = "teaches"
    with pytest.raises(G3ValidationError, match="related"):
        cluster_unrelated(matrix, index)
    with pytest.raises(G3ValidationError, match="shape"):
        cluster_unrelated(matrix[:, :10], _fixtures()[1])


def test_manifest_hashes_and_real_input_contract() -> None:
    matrix, index, _, hashes = _validate_inputs(ROOT)
    manifest = json.loads((ROOT / "data/embeddings/step_g1_inputs_v1/step_g1_input_manifest_v1.json").read_text())
    assert matrix.shape == (173, 384)
    assert index.human_final_label.eq("unrelated").all()
    assert hashes["matrix"] == manifest["output_sha256"]["unrelated_embeddings"]
    assert hashes["index"] == manifest["output_sha256"]["unrelated_index"]
    assert hashlib.sha256((ROOT / "data/embeddings/step_g1_inputs_v1/X_unrelated_v1.npy").read_bytes()).hexdigest() == hashes["matrix"]
