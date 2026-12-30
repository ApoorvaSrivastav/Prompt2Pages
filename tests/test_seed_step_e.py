import pandas as pd
import pytest

from prompt2pages.data.seed_step_e import (
    BLINDED_COLUMNS,
    StepEQualityError,
    build_blinded_csv,
    quality_checks,
    select_pilot,
)
from prompt2pages.data.seed_step_e_batches import select_batches


def _population() -> pd.DataFrame:
    rows = []
    for source, parents, chunks in [("GitHub", 4, 3), ("LessWrong", 5, 4), ("arXiv", 8, 5)]:
        for parent in range(parents):
            for index in range(chunks):
                text = f"{source}-{parent}-{index}"
                rows.append({
                    "chunk_id": f"{source}-{parent}-{index}", "document_id": f"{source}-parent-{parent}",
                    "chunk_index": index,
                    "source_family": source, "chunk_text": text, "previous_chunk": "", "next_chunk": "",
                    "decision": "possibly_relevant", "technical_schema_failure": parent == 0 and index == 0,
                })
    return pd.DataFrame(rows)


def test_parent_first_sampling_is_deterministic_and_source_proportional():
    population = _population()
    first, report = select_pilot(population, seed=20261224, size=10)
    second, second_report = select_pilot(population, seed=20261224, size=10)
    assert first.chunk_id.tolist() == second.chunk_id.tolist()
    assert report == second_report
    assert len(first) == 10
    assert first.document_id.is_unique
    assert first.source_family.value_counts().sort_index().to_dict() == report["source_targets"]


def test_blinded_export_has_exact_columns_and_blank_annotation_fields():
    sample, _ = select_pilot(_population(), seed=20261224, size=10)
    blinded = build_blinded_csv(sample)
    assert list(blinded.columns) == BLINDED_COLUMNS
    assert blinded[["human_label", "confidence", "rationale"]].eq("").all().all()


def test_quality_checks_block_duplicate_content():
    population = _population()
    sample, _ = select_pilot(population, seed=20261224, size=10)
    sample.loc[sample.index[1], "chunk_text"] = sample.loc[sample.index[0], "chunk_text"]
    with pytest.raises(StepEQualityError, match="no_duplicate_content"):
        quality_checks(sample, build_blinded_csv(sample), sample[["chunk_id", "document_id"]].copy(), population, {
            "source_targets": sample.source_family.value_counts().sort_index().to_dict(),
            "c5_path": ".", "c3_path": ".", "technical_schema_failure": 1,
        }, expected_size=10)


def test_five_batch_selection_is_deterministic_and_disjoint():
    rows = []
    for source in ["GitHub", "LessWrong", "arXiv"]:
        for parent in range(10):
            for index in range(30):
                rows.append({
                    "chunk_id": f"{source}-{parent}-{index}",
                    "document_id": f"{source}-parent-{parent}",
                    "chunk_index": index,
                    "source_family": source,
                    "chunk_text": f"{source} text {parent} {index}",
                    "previous_chunk": "",
                    "next_chunk": "",
                    "decision": "possibly_relevant",
                    "technical_schema_failure": False,
                })
    population = pd.DataFrame(rows)
    first, first_report = select_batches(population, seed=20261226)
    second, second_report = select_batches(population, seed=20261226)
    first_ids = [chunk_id for frame in first.values() for chunk_id in frame["chunk_id"]]
    second_ids = [chunk_id for frame in second.values() for chunk_id in frame["chunk_id"]]
    assert [len(frame) for frame in first.values()] == [100] * 5
    assert first_ids == second_ids
    assert first_report["cumulative_allocations"] == second_report["cumulative_allocations"]
    assert len(first_ids) == len(set(first_ids)) == 500
    assert all(frame["chunk_id"].is_unique for frame in first.values())
    assert all(frame["annotation_order"].tolist() == list(range(1, 101)) for frame in first.values())
