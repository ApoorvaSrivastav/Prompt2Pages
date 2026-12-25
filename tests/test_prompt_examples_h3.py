import hashlib

import pytest

from prompt2pages.data.prompt_examples_h3 import (
    DEDUPLICATION_RULE,
    NORMALIZATION_VERSION,
    build_h3_rows,
    normalize_prompt,
    stable_canonical_record_id,
)


def _row(record_id, dataset, text):
    return {
        "record_id": record_id,
        "source_dataset": dataset,
        "source_config": "train" if dataset == "wild" else "judge_comparison",
        "source_split": "train" if dataset == "wild" else "test",
        "source_record_id": record_id,
        "source_occurrence": 1,
        "original_label": "harmful",
        "original_label_value": "harmful",
        "prompt_field": "prompt",
        "prompt_text": text,
        "source_record_sha256": hashlib.sha256(record_id.encode()).hexdigest(),
        "source_revision": "a" * 40,
        "retrieval_date": "2026-12-24",
    }


def test_conservative_normalization_preserves_internal_content():
    assert normalize_prompt("\u00e9\r\n  A  B  \n") == "\u00e9\n  A  B"


def test_exact_dedup_keeps_all_cross_source_references():
    rows = [_row("2", "jbb", "same\r\n"), _row("1", "wild", "same\n"), _row("3", "wild", "different")]
    canonical, duplicates, stats = build_h3_rows(rows)
    assert stats["input_rows"] == 3
    assert stats["canonical_rows"] == 2
    assert stats["duplicate_rows_removed"] == 1
    assert stats["duplicate_groups"] == 1
    same = next(row for row in canonical if row["prompt_text_normalized"] == "same")
    assert same["source_reference_count"] == 2
    assert '"source_dataset":"jbb"' in same["source_references_json"]
    assert duplicates[0]["deduplication_rule"] == DEDUPLICATION_RULE


def test_ids_are_stable_and_hashes_are_reproducible():
    row = _row("1", "wild", "  text  ")
    first = build_h3_rows([row])
    second = build_h3_rows([row])
    assert first == second
    assert first[0][0]["normalization_version"] == NORMALIZATION_VERSION
    assert first[0][0]["canonical_record_id"] == stable_canonical_record_id(row)
    assert first[0][0]["original_prompt_sha256"] == hashlib.sha256(b"  text  ").hexdigest()
    assert first[0][0]["prompt_text_normalized"] == "text"


def test_missing_or_empty_prompt_fails_without_silent_discard():
    with pytest.raises(ValueError):
        build_h3_rows([_row("1", "wild", "")])
