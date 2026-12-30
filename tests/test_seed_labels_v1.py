from __future__ import annotations

import pandas as pd
import pytest

from prompt2pages.data.seed_labels_v1 import SeedLabelsValidationError, _prepare_frame


def _frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"chunk_id": "b", "parent_document_id": "p1", "chunk_text": "x", "previous_chunk": "", "next_chunk": "", "source_family": "GitHub", "dataset_split": "main_500", "human_final_label": "teaches", "source_batch": "1", "source_row": "2"},
        {"chunk_id": "a", "parent_document_id": "p1", "chunk_text": "y", "previous_chunk": "", "next_chunk": "", "source_family": "GitHub", "dataset_split": "main_500", "human_final_label": "unrelated", "source_batch": "1", "source_row": "1"},
    ])


def test_filtering_and_provenance_preservation():
    output, missing = _prepare_frame(_frame())
    assert output["chunk_id"].tolist() == ["b"]
    assert output["human_final_label"].tolist() == ["teaches"]
    assert output["parent_page_id"].tolist() == ["p1"]
    assert output["source_family"].tolist() == ["GitHub"]
    assert "source_name" in missing


def test_duplicate_detection():
    frame = pd.concat([_frame(), _frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(SeedLabelsValidationError, match="duplicate"):
        _prepare_frame(frame)


def test_invalid_label_rejected():
    frame = _frame()
    frame.loc[0, "human_final_label"] = "borderline"
    output, _ = _prepare_frame(frame)
    assert output.empty
