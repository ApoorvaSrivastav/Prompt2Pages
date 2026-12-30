from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_g1_prepare_centroid_inputs import (
    EXPECTED_DIMENSION,
    G1ValidationError,
    _source_composition,
    prepare_matrices,
)


CONTRACT = {
    "model_name": "intfloat/e5-small-v2",
    "model_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
    "tokenizer_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
    "prefix": "passage:",
    "pooling": "attention_masked_mean",
    "max_sequence_length": 512,
    "embedding_dim": EXPECTED_DIMENSION,
    "dtype": "float32",
    "normalized": True,
}


def _fixtures() -> tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = [f"chunk-{i}" for i in range(6)]
    values = np.eye(6, EXPECTED_DIMENSION, dtype=np.float32)
    index = pd.DataFrame({
        "chunk_id": ids,
        "human_label": ["teaches", "discusses", "unrelated", "teaches", "discusses", "unrelated"],
        "vector_row": range(6),
        "chunk_text_sha256": ["" for _ in ids],
        "source": ["GitHub", "LessWrong", "arXiv", "GitHub", "LessWrong", "arXiv"],
    })
    from prompt2pages.data.step_f_embeddings import sha256_text
    c5 = pd.DataFrame({"chunk_id": ids, "chunk_text": [f"text-{i}" for i in range(6)]})
    index["chunk_text_sha256"] = c5["chunk_text"].map(sha256_text)
    labels_frame = index[["chunk_id", "human_label"]].rename(columns={"human_label": "human_final_label"})
    unrelated_ids = ["chunk-2", "chunk-5"]
    unrelated_index = index[index.chunk_id.isin(unrelated_ids)].copy().reset_index(drop=True)
    unrelated_index["vector_row"] = range(2)
    unrelated_matrix = values[[2, 5]].copy()
    return values, index, unrelated_matrix, unrelated_index, labels_frame, c5


def test_prepare_uses_stable_ids_and_exact_vectors() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    related, unrelated, related_map, unrelated_map, checks = prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})
    assert related.shape == (4, 384)
    assert unrelated.shape == (2, 384)
    assert related_map.human_final_label.tolist() == ["teaches", "teaches", "discusses", "discusses"]
    assert related_map.original_f7_vector_row.tolist() == [0, 3, 1, 4]
    assert unrelated_map.original_f7_vector_row.tolist() == [2, 5]
    assert np.array_equal(unrelated, matrix[[2, 5]])
    assert checks["cross_class_overlap"] == 0


def test_duplicate_chunk_ids_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    index.loc[1, "chunk_id"] = index.loc[0, "chunk_id"]
    with pytest.raises(G1ValidationError, match="duplicate"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_missing_label_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    labels.loc[0, "human_final_label"] = None
    with pytest.raises(G1ValidationError, match="missing labels"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_unexpected_label_distribution_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    labels.loc[0, "human_final_label"] = "borderline"
    with pytest.raises(G1ValidationError, match="Unexpected"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_label_mismatch_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    index.loc[0, "human_label"] = "discusses"
    with pytest.raises(G1ValidationError, match="label mismatch"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_matrix_dtype_dimension_finiteness_and_normalization_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    with pytest.raises(G1ValidationError, match="dtype"):
        prepare_matrices(matrix.astype(np.float64), index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})
    bad = matrix.copy()
    bad[0, 0] = np.nan
    with pytest.raises(G1ValidationError, match="NaN"):
        prepare_matrices(bad, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})
    bad = matrix.copy()
    bad[0, 0] = 0.5
    with pytest.raises(G1ValidationError, match="normalized"):
        prepare_matrices(bad, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_vector_row_mapping_and_unrelated_alignment_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    index.loc[0, "vector_row"] = 99
    with pytest.raises(G1ValidationError, match="contiguous"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    unrelated_matrix[0] = 0.0
    unrelated_matrix[0, 3] = 1.0
    with pytest.raises(G1ValidationError, match="exactly match"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_text_hash_mismatch_rejected() -> None:
    matrix, index, unrelated_matrix, unrelated_index, labels, c5 = _fixtures()
    c5.loc[0, "chunk_text"] = "changed"
    with pytest.raises(G1ValidationError, match="text-hash"):
        prepare_matrices(matrix, index, unrelated_matrix, unrelated_index, labels, c5, CONTRACT, {"teaches": 2, "discusses": 2, "unrelated": 2})


def test_source_composition_reports_missing_values() -> None:
    frame = pd.DataFrame({"source": ["GitHub", None], "human_final_label": ["teaches", "discusses"]})
    result = _source_composition(frame)
    assert result["missing_source_count"] == 1
    assert sum(row["record_count"] for row in result["sources"]) == 2
