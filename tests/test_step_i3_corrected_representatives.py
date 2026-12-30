from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_i3_clusters import select_representatives_c_primary


def _frame(scores, a_scores=None, b_scores=None):
    count = len(scores)
    return pd.DataFrame({
        "term_id": [f"id-{index:02d}" for index in range(count)],
        "cluster_id": ["cluster-1"] * count,
        "contrast_c_score": scores,
        "contrast_a_score": a_scores or [0.0] * count,
        "contrast_b_score": b_scores or [0.0] * count,
    })


def test_c_score_and_descending_id_tie_break_are_used_only_for_leaders():
    frame = _frame([1.0, 2.0, 2.0, 0.5, 0.4, 0.3, 0.2], [999, 0, 0, 0, 0, 0, 0], [0, 0, 999, 0, 0, 0, 0])
    embeddings = np.eye(7, dtype="float32")
    result = select_representatives_c_primary(frame, embeddings, 20261229)
    leaders = result.loc[result["sample_role"] == "highest_score", "term_id"].tolist()
    assert leaders == ["id-02", "id-01"]


def test_a_b_changes_do_not_change_selection():
    frame = _frame([1.0, 2.0, 2.0, 0.5, 0.4, 0.3, 0.2])
    embeddings = np.eye(7, dtype="float32")
    first = select_representatives_c_primary(frame, embeddings, 20261229)
    changed = frame.copy()
    changed["contrast_a_score"] = np.arange(7) * 1000
    changed["contrast_b_score"] = np.arange(7)[::-1] * 1000
    second = select_representatives_c_primary(changed, embeddings, 20261229)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf])
def test_missing_or_nonfinite_c_score_fails(value):
    frame = _frame([1.0, 2.0, 2.0, 0.5, 0.4, 0.3, 0.2])
    frame.loc[0, "contrast_c_score"] = value
    with pytest.raises(ValueError, match="Contrast C score"):
        select_representatives_c_primary(frame, np.eye(7, dtype="float32"), 20261229)


def test_role_overlap_is_filled_and_output_is_deterministic():
    frame = _frame([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
    embeddings = np.ones((7, 3), dtype="float32")
    embeddings[0] = [1, 0, 0]
    first = select_representatives_c_primary(frame, embeddings, 20261229)
    second = select_representatives_c_primary(frame, embeddings, 20261229)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 6
    assert first["term_id"].is_unique
    assert set(first["sample_role"]) == {"medoid", "highest_score", "random", "boundary"}
