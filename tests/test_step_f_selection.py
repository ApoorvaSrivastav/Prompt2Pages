from __future__ import annotations

import copy

import pandas as pd
import pytest

from prompt2pages.data.step_f_selection import (
    StepFSelectionError,
    select_eligible_chunks,
    validate_config,
)


BASE_CONFIG = {
    "embedding": {
        "model_name": "intfloat/e5-small-v2", "model_revision": "main",
        "tokenizer_name": "intfloat/e5-small-v2", "tokenizer_revision": "main",
        "prefix": "passage:", "max_sequence_length": 512,
        "pooling": "attention_masked_mean", "normalize_embeddings": True,
        "output_dtype": "float32",
    },
    "selection": {"eligible_labels": ["teaches", "discusses"], "annotation_field": "human_label", "chunk_id_field": "chunk_id", "annotation_is_subset": True},
    "reproducibility": {"seed": 42, "deterministic": True},
    "inputs": {}, "outputs": {},
}


def chunks_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"chunk_id": "c1", "document_id": "d1", "chunk_text": "teaching text", "source": "GitHub", "source_url": "https://example.test/1", "section_path": "A"},
        {"chunk_id": "c2", "document_id": "d2", "chunk_text": "discussion text", "source": "LessWrong", "source_url": "https://example.test/2", "section_path": "B"},
        {"chunk_id": "c3", "document_id": "d3", "chunk_text": "unrelated text", "source": "arXiv", "source_url": "https://example.test/3", "section_path": "C"},
        {"chunk_id": "c4", "document_id": "d4", "chunk_text": "borderline text", "source": "arXiv", "source_url": "https://example.test/4", "section_path": "D"},
    ])


def annotations_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"chunk_id": "c1", "human_label": "teaches", "ai_proposed_label": "possibly_relevant"},
        {"chunk_id": "c2", "human_label": "discusses", "ai_proposed_label": "clearly_unrelated"},
        {"chunk_id": "c3", "human_label": "unrelated", "ai_proposed_label": "possibly_relevant"},
        {"chunk_id": "c4", "human_label": "borderline", "ai_proposed_label": "possibly_relevant"},
    ])


def test_config_requires_exact_passage_prefix():
    config = copy.deepcopy(BASE_CONFIG)
    validate_config(config)
    config["embedding"]["prefix"] = "passage: "
    with pytest.raises(StepFSelectionError):
        validate_config(config)


def test_includes_eligible_and_excludes_other_labels_with_provenance():
    selected, report = select_eligible_chunks(chunks_frame(), annotations_frame(), BASE_CONFIG)
    assert selected["chunk_id"].tolist() == ["c1", "c2"]
    assert selected["human_label"].tolist() == ["teaches", "discusses"]
    assert selected["chunk_text"].tolist() == ["teaching text", "discussion text"]
    assert selected["source"].tolist() == ["GitHub", "LessWrong"]
    assert selected["ai_proposed_label"].tolist() == ["possibly_relevant", "clearly_unrelated"]
    assert report["unrelated"] == 1
    assert report["borderline"] == 1
    assert report["validation_status"] == "PASS"


def test_supports_repository_human_final_label_alias_without_ai_fallback():
    annotations = annotations_frame().rename(columns={"human_label": "human_final_label"})
    selected, report = select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert selected["human_label"].tolist() == ["teaches", "discusses"]
    assert report["annotation_field_used"] == "human_final_label"


def test_missing_label_fails_closed():
    annotations = annotations_frame()
    annotations.loc[0, "human_label"] = ""
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert exc.value.report["missing_labels"] == 1


def test_duplicate_chunk_ids_fail_closed():
    chunks = pd.concat([chunks_frame(), chunks_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks, annotations_frame(), BASE_CONFIG)
    assert exc.value.report["duplicate_ids"] == 2


def test_duplicate_annotation_records_fail_closed():
    annotations = pd.concat([annotations_frame(), annotations_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert exc.value.report["duplicate_annotation_records"] == 2


def test_conflicting_labels_fail_closed():
    annotations = pd.concat([annotations_frame(), pd.DataFrame([{"chunk_id": "c1", "human_label": "discusses"}])], ignore_index=True)
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert exc.value.report["conflicting_labels"] == 1


def test_unmatched_annotation_fails_closed():
    annotations = annotations_frame().copy()
    annotations.loc[0, "chunk_id"] = "not-a-chunk"
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert exc.value.report["unmatched_annotations"] == 1


def test_unmatched_c5_chunks_are_reported_for_annotation_subset():
    annotations = annotations_frame().iloc[:2].copy()
    selected, report = select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert len(selected) == 2
    assert report["unmatched_chunks"] == 2


def test_empty_text_fails_closed():
    chunks = chunks_frame()
    chunks.loc[0, "chunk_text"] = ""
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks, annotations_frame(), BASE_CONFIG)
    assert exc.value.report["invalid_records"] >= 1


def test_annotation_text_mismatch_is_reported_and_c5_text_is_preserved():
    annotations = annotations_frame()
    annotations["chunk_text"] = ["wrong text", "discussion text", "unrelated text", "borderline text"]
    selected, report = select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert report["annotation_text_mismatches"] == 1
    assert selected.loc[selected["chunk_id"].eq("c1"), "chunk_text"].item() == "teaching text"


def test_invalid_label_fails_closed():
    annotations = annotations_frame()
    annotations.loc[0, "human_label"] = "maybe"
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert exc.value.report["invalid_records"] == 1


def test_evaluation_slice_contamination_fails_closed():
    evaluation = pd.DataFrame([{"document_id": "d2"}])
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations_frame(), BASE_CONFIG, evaluation)
    assert exc.value.report["evaluation_contamination"] == 1


def test_step_h_contamination_fails_closed():
    annotations = annotations_frame()
    annotations.loc[0, "source_dataset"] = "WildJailbreak"
    with pytest.raises(StepFSelectionError) as exc:
        select_eligible_chunks(chunks_frame(), annotations, BASE_CONFIG)
    assert exc.value.report["step_h_contamination"] == 1


def test_selection_is_deterministic():
    chunks = chunks_frame().sample(frac=1, random_state=7).reset_index(drop=True)
    annotations = annotations_frame().sample(frac=1, random_state=11).reset_index(drop=True)
    first, first_report = select_eligible_chunks(chunks, annotations, BASE_CONFIG)
    second, second_report = select_eligible_chunks(chunks, annotations, BASE_CONFIG)
    pd.testing.assert_frame_equal(first, second)
    assert first_report == second_report
