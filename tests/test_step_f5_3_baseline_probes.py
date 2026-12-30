from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.seeds.run_step_f5_3_baseline_probes import (
    ProbeError,
    assign_grouped_folds,
    evaluate_task,
    fold_coverage,
)


def _fixture() -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(42)
    rows = []
    vectors = []
    row = 0
    for document_id in range(12):
        source = ["GitHub", "LessWrong", "arXiv"][document_id % 3]
        label = "teaches" if document_id % 2 == 0 else "discusses"
        for chunk in range(2):
            rows.append({"chunk_id": f"c{row}", "document_id": f"d{document_id}", "source": source, "human_label": label, "vector_row": row, "chunk_text_sha256": str(row)})
            vectors.append(rng.normal(size=4))
            row += 1
    return np.asarray(vectors, dtype="float32"), pd.DataFrame(rows)


def test_grouped_folds_keep_documents_together_and_cover_classes() -> None:
    _, index = _fixture()
    assignments = assign_grouped_folds(index, n_splits=3, seed=42)
    assert assignments.parent_document_id.nunique() == 12
    assert assignments.groupby("parent_document_id").fold_id.nunique().max() == 1
    assert assignments.fold_id.nunique() == 3
    assert fold_coverage(assignments, "source").has_class.all()
    assert fold_coverage(assignments, "label").has_class.all()


def test_fold_assignment_is_deterministic() -> None:
    _, index = _fixture()
    pd.testing.assert_frame_equal(assign_grouped_folds(index, 3, 42), assign_grouped_folds(index, 3, 42))


def test_logistic_evaluation_returns_fold_metrics_and_predictions() -> None:
    vectors, index = _fixture()
    assignments = assign_grouped_folds(index, n_splits=3, seed=42)
    aggregate, per_class, details, predictions = evaluate_task(vectors, index, assignments, "human_label", ("teaches", "discusses"), n_splits=3)
    assert len(aggregate) == 9
    assert set(per_class.model) == {"logistic_l2", "majority", "stratified"}
    assert len(predictions) == len(index)
    assert "logistic_l2" in details["summary"]["models"]


def test_grouped_folds_reject_unassigned_rows() -> None:
    _, index = _fixture()
    index.loc[0, "document_id"] = None
    with pytest.raises((ProbeError, ValueError)):
        assign_grouped_folds(index, n_splits=3, seed=42)
