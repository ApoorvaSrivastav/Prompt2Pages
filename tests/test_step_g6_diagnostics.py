from __future__ import annotations

import numpy as np
import pandas as pd

from prompt2pages.data.step_g6_diagnostics import (
    _cluster_diagnostics,
    _concentration_warnings,
    _nearest_member_examples,
    _source_composition,
)


def _fixture() -> tuple[np.ndarray, pd.DataFrame]:
    centroids = np.eye(2, 384, dtype=np.float32)
    matrix = np.vstack([centroids[0], centroids[0], centroids[1], centroids[1]]).astype(np.float32)
    assignments = pd.DataFrame({
        "chunk_id": ["b", "a", "d", "c"], "doc_id": ["db", "da", "dd", "dc"],
        "human_final_label": ["teaches", "teaches", "discusses", "discusses"],
        "source": ["GitHub", "GitHub", "arXiv", "arXiv"], "original_f7_vector_row": [1, 0, 3, 2],
        "cluster_id": ["related_c01", "related_c01", "related_c02", "related_c02"],
    })
    return matrix, assignments


def test_source_and_cluster_counts_reconcile() -> None:
    _, assignments = _fixture()
    source = _source_composition(assignments, "related")
    assert source["record_count"] == 4
    assert source["missing_source_count"] == 0
    assert {row["record_count"] for row in source["sources"]} == {2}
    clusters = _cluster_diagnostics(assignments, "related", {"teaches", "discusses"})
    assert [row["member_count"] for row in clusters] == [2, 2]
    assert sum(row["member_count"] for row in clusters) == 4


def test_concentration_warning_is_diagnostic_only() -> None:
    _, assignments = _fixture()
    assignments.loc[0, "source"] = "arXiv"
    warnings = _concentration_warnings(_cluster_diagnostics(assignments, "related", {"teaches", "discusses"}))
    assert warnings and warnings[0]["warning"].startswith("strong single-source")


def test_nearest_members_are_deterministic_and_provenance_preserved() -> None:
    matrix, assignments = _fixture()
    examples = _nearest_member_examples(np.eye(2, 384, dtype=np.float32), assignments, matrix, "related")
    assert len(examples) == 4
    assert examples.iloc[0]["chunk_id"] == "a"
    assert examples.iloc[1]["chunk_id"] == "b"
    assert examples.iloc[0]["doc_id"] == "da"
    assert examples.iloc[0]["human_final_label"] == "teaches"
    assert examples.iloc[0]["original_f7_vector_row"] == 0
    assert examples.groupby("final_centroid_id")["rank"].max().to_dict() == {"related_c01": 2, "related_c02": 2}


def test_nearest_member_similarity_is_finite() -> None:
    matrix, assignments = _fixture()
    examples = _nearest_member_examples(np.eye(2, 384, dtype=np.float32), assignments, matrix, "related")
    assert np.isfinite(examples["cosine_similarity_to_centroid"]).all()
