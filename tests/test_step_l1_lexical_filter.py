from __future__ import annotations

from pathlib import Path

from prompt2pages.data.step_j1_lexical_filter import load_frozen_lexicon
from prompt2pages.data.step_l1_lexical_filter import (
    make_audit_sample,
    process_documents,
)

ROOT = Path(__file__).parents[1]
LEXICON_DIR = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"


def lexicon():
    return load_frozen_lexicon(
        LEXICON_DIR / "lexicon_v1.parquet",
        LEXICON_DIR / "lexicon_manifest_v1.json",
        metadata_path=LEXICON_DIR / "lexicon_metadata_v1.json",
    )


def row(document_id: str, text: str) -> dict:
    return {"document_id": document_id, "content_sha256": "x" * 64, "text": text, "source_text_hash": "x" * 64, "input_row_index": 0}


def test_process_preserves_lineage_and_frozen_threshold():
    results = process_documents([row("a", "ordinary text"), row("b", "prompt injection"), row("c", "jailbreak")], lexicon())
    assert [item["document_id"] for item in results] == ["a", "b", "c"]
    assert results[0]["lex_hits"] == 0 and results[0]["stage1_pass"] is False
    assert results[1]["lex_hits"] == 3 and results[1]["stage1_pass"] is True
    assert results[2]["lex_hits"] == 1 and results[2]["stage1_pass"] is False
    assert results[1]["content_sha256"] == "x" * 64


def test_failures_are_explicit_and_audit_sample_is_deterministic():
    bad = row("bad", "text")
    bad["text"] = None
    results = process_documents([bad], lexicon())
    assert results[0]["status"] == "failed"
    assert results[0]["error_code"] == "INVALID_TEXT_TYPE"
    assert make_audit_sample(results) == []
