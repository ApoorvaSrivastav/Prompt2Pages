from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_g5_centroid_similarities import (
    G5ValidationError,
    calculate_seed_similarities,
    compute_cosine_similarities,
)


def _fixture() -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    related = np.eye(4, 384, dtype=np.float32)
    unrelated = np.eye(3, 384, dtype=np.float32)
    related_matrix = np.vstack([related, np.roll(related, 1, axis=1)]).astype(np.float32)
    unrelated_matrix = np.vstack([unrelated, np.roll(unrelated, 1, axis=1)]).astype(np.float32)

    def records(prefix: str, labels: list[str], k: int) -> pd.DataFrame:
        return pd.DataFrame({
            "chunk_id": [f"{prefix}-{i}" for i in range(len(labels))],
            "doc_id": [f"doc-{i}" for i in range(len(labels))],
            "human_final_label": labels,
            "source": ["GitHub"] * len(labels),
            "original_f7_vector_row": np.arange(len(labels)),
            "cluster_id": [f"{prefix}_c{(i % k) + 1:02d}" for i in range(len(labels))],
            "cluster_label": [i % k for i in range(len(labels))],
            "provenance": [f"p-{i}" for i in range(len(labels))],
        })

    related_labels = ["teaches", "discusses", "teaches", "discusses", "teaches", "discusses", "teaches", "discusses"]
    unrelated_labels = ["unrelated"] * 6
    related_index = records("r", related_labels, 4)
    unrelated_index = records("u", unrelated_labels, 3)
    return related_matrix, unrelated_matrix, related_index, unrelated_index, related_index.copy(), unrelated_index.copy(), related, unrelated


def test_related_and_unrelated_maxima_and_margin() -> None:
    related_matrix, unrelated_matrix, related_index, unrelated_index, related_assignments, unrelated_assignments, related, unrelated = _fixture()
    output = calculate_seed_similarities(related_matrix, unrelated_matrix, related_index, unrelated_index, related_assignments, unrelated_assignments, related, unrelated)
    assert len(output) == 14
    assert output.loc[0, "rel_max"] == pytest.approx(1.0)
    assert output.loc[0, "unrel_max"] == pytest.approx(1.0)
    assert output.loc[0, "centroid_margin"] == pytest.approx(0.0)
    np.testing.assert_allclose(output.centroid_margin, output.rel_max - output.unrel_max, atol=1e-12)


def test_cosine_computation_is_numerically_stable_and_bounded() -> None:
    embeddings = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    result = compute_cosine_similarities(embeddings, centroids)
    np.testing.assert_allclose(result, [[1.0, 0.0], [-1.0, 0.0]], atol=1e-12)
    assert np.isfinite(result).all()
    assert (result <= 1.0).all() and (result >= -1.0).all()


def test_provenance_alignment_and_input_immutability() -> None:
    fixture = _fixture()
    related_matrix, unrelated_matrix, related_index, unrelated_index, related_assignments, unrelated_assignments, related, unrelated = fixture
    related_before = related_matrix.copy()
    unrelated_before = unrelated_matrix.copy()
    output = calculate_seed_similarities(related_matrix, unrelated_matrix, related_index, unrelated_index, related_assignments, unrelated_assignments, related, unrelated)
    assert output.chunk_id.tolist() == related_index.chunk_id.tolist() + unrelated_index.chunk_id.tolist()
    assert output.provenance.tolist() == related_index.provenance.tolist() + unrelated_index.provenance.tolist()
    np.testing.assert_array_equal(related_matrix, related_before)
    np.testing.assert_array_equal(unrelated_matrix, unrelated_before)


def test_duplicate_chunk_ids_rejected() -> None:
    fixture = list(_fixture())
    fixture[2].loc[1, "chunk_id"] = fixture[2].loc[0, "chunk_id"]
    with pytest.raises(G5ValidationError, match="aligned"):
        calculate_seed_similarities(*fixture)


def test_missing_assignment_rejected() -> None:
    fixture = list(_fixture())
    fixture[4] = fixture[4].iloc[:-1].copy()
    with pytest.raises(G5ValidationError, match="Missing G4 assignment"):
        calculate_seed_similarities(*fixture)


def test_deterministic_repeated_output_and_no_cross_class_records() -> None:
    fixture = _fixture()
    first = calculate_seed_similarities(*fixture)
    second = calculate_seed_similarities(*fixture)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.loc[first.input_class == "related", "human_final_label"]) == {"teaches", "discusses"}
    assert set(first.loc[first.input_class == "unrelated", "human_final_label"]) == {"unrelated"}
