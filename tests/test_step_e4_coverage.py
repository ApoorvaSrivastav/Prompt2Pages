from __future__ import annotations

import pandas as pd
import pytest

from prompt2pages.data.step_e4_coverage import (
    E4ValidationError,
    class_coverage,
    combine_with_metadata,
    read_master,
    source_family_coverage,
    discrepancy,
)


def _master(rows: list[dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _row(chunk: str, label: str, split: str = "main_500") -> dict[str, str]:
    return {"chunk_id": chunk, "human_final_label": label, "dataset_split": split}


def test_chunk_to_parent_mapping_and_missing_metadata():
    master = _master([_row("a", "teaches"), _row("b", "discusses")])
    metadata = pd.DataFrame({"chunk_id": ["a"], "parent_document_id": ["page-1"], "source_family": ["GitHub"]})
    combined, diagnostics = combine_with_metadata(master, metadata)
    assert combined.loc[combined.chunk_id.eq("a"), "parent_document_id"].item() == "page-1"
    assert diagnostics["unmatched_chunk_ids"] == ["b"]
    assert diagnostics["missing_parent_page_ids"] == ["b"]


def test_distinct_parent_page_count_and_split_separation():
    frame = _master([_row("a", "teaches"), _row("b", "teaches"), _row("c", "discusses"),
                     _row("d", "teaches", "calibration_pilot_50")])
    frame["parent_document_id"] = ["p1", "p1", "p2", "p3"]
    frame["source_family"] = ["GitHub", "GitHub", "arXiv", "LessWrong"]
    coverage = class_coverage(frame)
    main_teaches = coverage[(coverage.dataset == "main_500") & (coverage.label == "teaches")].iloc[0]
    pilot_teaches = coverage[(coverage.dataset == "calibration_pilot_50") & (coverage.label == "teaches")].iloc[0]
    assert (main_teaches.chunk_count, main_teaches.distinct_parent_page_count) == (2, 1)
    assert (pilot_teaches.chunk_count, pilot_teaches.distinct_parent_page_count) == (1, 1)


def test_source_family_percentages_and_flag():
    frame = _master([_row(f"a{i}", "teaches") for i in range(4)] + [_row("b", "teaches")])
    frame["parent_document_id"] = ["p1", "p1", "p2", "p3", "p4"]
    frame["source_family"] = ["GitHub"] * 4 + ["arXiv"]
    source = source_family_coverage(frame)
    github = source[(source.dataset == "main_500") & (source.source_family == "GitHub")].iloc[0]
    assert github.percent_of_class_chunks == 80.0
    assert github.percent_of_class_pages == 75.0
    assert github.flag_over_30_percent


def test_read_master_rejects_duplicate_chunks_and_invalid_labels(tmp_path):
    duplicate = pd.DataFrame([_row("a", "teaches")] * 550)
    duplicate.loc[:, "dataset_split"] = ["main_500"] * 500 + ["calibration_pilot_50"] * 50
    path = tmp_path / "master.csv"
    duplicate.to_csv(path, index=False)
    with pytest.raises(E4ValidationError, match="duplicate"):
        read_master(path)


def test_source_family_missing_metadata_is_reported():
    master = _master([_row("a", "teaches"), _row("b", "discusses")])
    metadata = pd.DataFrame({"chunk_id": ["a"], "parent_document_id": ["page-1"], "source_family": [""]})
    combined, diagnostics = combine_with_metadata(master, metadata)
    assert diagnostics["missing_source_family_chunk_ids"] == ["a", "b"]
    assert combined["dataset_split"].tolist() == ["main_500", "main_500"]


def test_discrepancy_uses_supplied_adjudication_log():
    master = _master([
        {**_row("m", "teaches"), "pilot_original_human_label": ""},
        {**_row("p1", "teaches", "calibration_pilot_50"), "pilot_original_human_label": ""},
        {**_row("p2", "teaches", "calibration_pilot_50"), "pilot_original_human_label": ""},
    ])
    log = pd.DataFrame({"chunk_id": ["p1", "p2"], "original_label": ["Teaches", "Discusses"], "final_label": ["Teaches", "Teaches"]})
    result = discrepancy(master, log)
    assert result["pilot_original_teaches"] == 1
    assert result["changed_pilot_records"] == [{"chunk_id": "p2", "original_label": "discusses", "final_label": "teaches"}]

