from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from prompt2pages.data.step_j1_lexical_filter import (
    EXPECTED_LEXICON_SHA256,
    J1LexiconError,
    filter_documents,
    load_frozen_lexicon,
    score_document,
)

ROOT = Path(__file__).parents[1]
LEXICON_DIR = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"
LEXICON = LEXICON_DIR / "lexicon_v1.parquet"
MANIFEST = LEXICON_DIR / "lexicon_manifest_v1.json"
METADATA = LEXICON_DIR / "lexicon_metadata_v1.json"
FIXTURES = LEXICON_DIR / "lexicon_matching_test_fixtures.json"


def _write_manifest_for(path: Path, tmp_path: Path) -> Path:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    artifact_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    for artifact_path in manifest["artifacts"]:
        if artifact_path.endswith("lexicon_v1.parquet"):
            manifest["artifacts"][artifact_path] = artifact_hash
            break
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


@pytest.fixture
def lexicon():
    return load_frozen_lexicon(LEXICON, MANIFEST, metadata_path=METADATA)


def test_loads_frozen_lexicon_and_hash(lexicon):
    assert lexicon.sha256 == EXPECTED_LEXICON_SHA256
    assert lexicon.lexicon_version == "lexicon_v1"
    assert lexicon.normalization_version == "sha256-normalized-term-unit-v1"
    assert lexicon.entry_count == 6


def test_wrong_hash_is_rejected():
    with pytest.raises(J1LexiconError, match="SHA-256 mismatch"):
        load_frozen_lexicon(
            LEXICON, MANIFEST, metadata_path=METADATA, expected_sha256="0" * 64
        )


def test_missing_artifact_is_rejected(tmp_path):
    with pytest.raises(J1LexiconError, match="artifact is missing"):
        load_frozen_lexicon(
            tmp_path / "missing.parquet", MANIFEST, metadata_path=METADATA
        )


def test_invalid_manifest_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "not-frozen"}), encoding="utf-8")
    with pytest.raises(J1LexiconError, match="not frozen"):
        load_frozen_lexicon(LEXICON, manifest, metadata_path=METADATA)


def test_missing_required_column_is_rejected(tmp_path):
    frame = pd.read_parquet(LEXICON).drop(columns=["weight_version"])
    path = tmp_path / "lexicon_v1.parquet"
    frame.to_parquet(path, index=False)
    manifest = _write_manifest_for(path, tmp_path)
    with pytest.raises(J1LexiconError, match="missing required columns"):
        load_frozen_lexicon(
            path, manifest, metadata_path=METADATA, expected_sha256=None
        )


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("entry_id", "duplicate", "duplicate entry_id"),
        ("entry_weight", 2.0, "not exactly 1.0"),
        ("normalization_version", "unsupported", "inconsistent normalization version"),
    ],
)
def test_invalid_entry_contract_is_rejected(tmp_path, column, value, message):
    frame = pd.read_parquet(LEXICON)
    if column == "entry_id":
        frame.loc[1, "entry_id"] = frame.loc[0, "entry_id"]
        frame.loc[1, "normalized_term"] = frame.loc[0, "normalized_term"]
        frame.loc[1, "term_type"] = frame.loc[0, "term_type"]
    else:
        frame.loc[0, column] = value
    path = tmp_path / "lexicon_v1.parquet"
    frame.to_parquet(path, index=False)
    manifest = _write_manifest_for(path, tmp_path)
    with pytest.raises(J1LexiconError, match=message):
        load_frozen_lexicon(
            path, manifest, metadata_path=METADATA, expected_sha256=None
        )


def test_matching_fixtures_and_stage1_decisions(lexicon):
    fixtures = json.loads(FIXTURES.read_text(encoding="utf-8"))
    for case in fixtures["cases"]:
        result = score_document(case["name"], case.get("text"), lexicon)
        if case.get("expected_status") == "failed":
            assert result["status"] == "failed"
            assert result["stage1_pass"] is None
        else:
            assert result["status"] == "success"
            if case["name"] == "overlapping_unigram_and_bigram":
                expected_terms = {"prompt", "injection", "prompt injection"}
                expected_ids = {
                    entry.entry_id
                    for entry in lexicon.entries
                    if entry.normalized_term in expected_terms
                }
                assert result["lex_hits"] == 3
                assert result["lex_score"] == 3.0
                assert len(result["matched_entry_ids"]) == 3
                assert set(result["matched_entry_ids"]) == expected_ids
                assert len(expected_ids) == 3
            elif "expected_entry_terms" in case:
                assert result["lex_hits"] == len(case["expected_entry_terms"])
            else:
                assert result["lex_hits"] == case["expected_lex_hits"]
            assert result["stage1_pass"] is (result["lex_hits"] >= 2)


def test_empty_text_is_successful_zero_hit(lexicon):
    result = score_document("empty", "", lexicon)
    assert result["status"] == "success"
    assert result["lex_hits"] == 0
    assert result["lex_score"] == 0.0
    assert result["stage1_pass"] is False


def test_repeated_entries_and_overlapping_entries(lexicon):
    repeated = score_document("repeated", "jailbreak jailbreak", lexicon)
    assert repeated["lex_hits"] == 1
    assert repeated["lex_score"] == 1.0
    overlap = score_document("overlap", "prompt injection", lexicon)
    expected_terms = {"prompt", "injection", "prompt injection"}
    expected_ids = {
        entry.entry_id
        for entry in lexicon.entries
        if entry.normalized_term in expected_terms
    }
    assert overlap["lex_hits"] == 3
    assert overlap["lex_score"] == 3.0
    assert len(overlap["matched_entry_ids"]) == 3
    assert set(overlap["matched_entry_ids"]) == expected_ids
    assert len(expected_ids) == 3
    assert overlap["stage1_pass"] is True
    assert overlap["matched_entry_ids"] == sorted(overlap["matched_entry_ids"])


def test_invalid_text_is_explicit_failure(lexicon):
    result = score_document("bad", None, lexicon)
    assert result["status"] == "failed"
    assert result["error_code"] == "INVALID_TEXT_TYPE"
    assert result["lex_hits"] is None
    assert result["stage1_pass"] is None


def test_batch_preserves_order_and_failed_records(lexicon):
    results = filter_documents(
        [
            {"doc_id": "a", "text": "ordinary prose"},
            {"document_id": "b", "text": None},
            {"doc_id": "c", "text": "prompt injection"},
        ],
        lexicon,
    )
    assert [result["doc_id"] for result in results] == ["a", "b", "c"]
    assert [result["status"] for result in results] == ["success", "failed", "success"]


def test_repeated_execution_is_deterministic(lexicon):
    documents = [
        {"doc_id": "a", "text": "Prompt injection and jailbreak"},
        {"doc_id": "b", "text": "ordinary prose"},
    ]
    assert filter_documents(documents, lexicon) == filter_documents(documents, lexicon)
