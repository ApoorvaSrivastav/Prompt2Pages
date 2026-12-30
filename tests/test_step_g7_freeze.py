from __future__ import annotations

import numpy as np
import pandas as pd

from prompt2pages.data.step_g7_freeze import _normalized_mean, validate_centroids_against_members


def test_normalized_member_mean_and_centroid_validation() -> None:
    matrix = np.zeros((4, 384), dtype=np.float32)
    matrix[0, 0] = 1
    matrix[1, 0] = 1
    matrix[2, 1] = 1
    matrix[3, 1] = 1
    assignments = pd.DataFrame({"chunk_id": ["a", "b", "c", "d"], "cluster_id": ["related_c01", "related_c01", "related_c02", "related_c02"]})
    centroids = np.vstack([_normalized_mean(matrix, np.array([0, 1])), _normalized_mean(matrix, np.array([2, 3]))])
    result = validate_centroids_against_members(centroids, assignments, matrix, "related", min_cluster_size=2)
    assert result["max_abs_error"] == 0.0


def test_centroid_validation_accepts_float32_normalized_values() -> None:
    matrix = np.zeros((30, 384), dtype=np.float32)
    matrix[:, 0] = 1
    assignments = pd.DataFrame({"chunk_id": [f"c{i}" for i in range(30)], "cluster_id": ["related_c01"] * 30})
    centroids = np.zeros((1, 384), dtype=np.float32)
    centroids[0, 0] = 1
    result = validate_centroids_against_members(centroids, assignments, matrix, "related")
    assert result["max_abs_error"] == 0.0
