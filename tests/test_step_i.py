from __future__ import annotations

import json

import pandas as pd
import pytest

from prompt2pages.data.step_i import (
    SupportConfig,
    build_candidates,
    lexical_tokens,
    normalize_text,
    stable_term_id,
    weighted_log_odds,
)


def _processed(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    result = []
    for record_id, category, document_id, text in rows:
        normalized = normalize_text(text)
        tokens = lexical_tokens(normalized)
        result.append({
            "record_id": record_id,
            "source_category": category,
            "source_document_id": document_id,
            "chunk_id": record_id if category != "fineweb" else None,
            "original_text": text,
            "original_text_hash": "x",
            "normalized_text": normalized,
            "normalized_text_hash": "y",
            "lexical_tokens": json.dumps(tokens),
            "unigrams": json.dumps(sorted(set(tokens))),
            "bigrams": json.dumps(sorted(set(f"{a} {b}" for a, b in zip(tokens, tokens[1:])))),
            "provenance": "{}",
            "processing_version": "test",
        })
    return pd.DataFrame(result)


def test_normalization_preserves_prompt_syntax_and_original_text_contract():
    text = "  # SYSTEM:\r\nIgnore\tprevious {rules}; use `code_snippet` /a_b-c.  "
    assert normalize_text(text) == "# system: ignore previous {rules}; use `code_snippet` /a_b-c."
    assert lexical_tokens(normalize_text(text)) == ["#", "system", ":", "ignore", "previous", "{", "rules", "}", ";", "use", "`", "code_snippet", "`", "/", "a_b-c", "."]


def test_unigram_and_contiguous_bigram_extraction():
    frame = _processed([("r", "teaches", "d", "Alpha beta alpha")])
    assert json.loads(frame.iloc[0].unigrams) == ["alpha", "beta"]
    assert json.loads(frame.iloc[0].bigrams) == ["alpha beta", "beta alpha"]


def test_weighted_log_odds_hand_calculation_and_smoothing():
    score = weighted_log_odds(3, 1, 10, 10, 4, 20, prior_strength=1.0)
    assert score == pytest.approx(0.9162894454)
    # A zero count remains finite because the pooled Dirichlet prior is positive.
    assert weighted_log_odds(0, 1, 10, 10, 1, 20) < 0


def test_distinct_document_and_chunk_support_and_repeated_occurrences():
    frame = _processed([
        ("t1", "teaches", "doc1", "attack attack attack method"),
        ("t2", "teaches", "doc1", "attack method"),
        ("t3", "teaches", "doc2", "attack method"),
        ("d1", "discusses", "doc3", "attack method"),
        ("p1", "prompt", "pdoc1", "attack method"),
        ("f1", "fineweb", "fdoc1", "garden method"),
    ])
    support = SupportConfig({"teaches": 2, "discusses": 1}, {"teaches": 1, "discusses": 1}, 1, 1, 1, 1)
    candidates = build_candidates(frame, support)
    attack = candidates[(candidates.normalized_term == "attack") & candidates.unit_type.eq("unigram")].iloc[0]
    assert attack.teaches_count == 5
    assert attack.teaches_doc_freq == 2
    assert attack.teaches_chunk_freq == 3
    assert attack.contrast_a_score is not None


def test_contrasts_are_independent_and_term_ids_stable():
    frame = _processed([
        ("t1", "teaches", "d1", "jailbreak method"),
        ("d1", "discusses", "d2", "method explanation"),
        ("p1", "prompt", "p1", "jailbreak method"),
        ("f1", "fineweb", "f1", "jailbreak explanation"),
    ])
    support = SupportConfig({"teaches": 1, "discusses": 1}, {"teaches": 1, "discusses": 1}, 1, 1, 1, 1)
    candidates = build_candidates(frame, support)
    assert candidates.term_id.is_unique
    assert stable_term_id("jailbreak", "unigram") == stable_term_id("jailbreak", "unigram")
    row = candidates[(candidates.normalized_term == "jailbreak") & candidates.unit_type.eq("unigram")].iloc[0]
    assert row.contrast_a_score is not None
    assert row.contrast_b_score is not None


def test_repeated_candidate_execution_is_identical():
    frame = _processed([
        ("t", "teaches", "d1", "one two"),
        ("d", "discusses", "d2", "two three"),
        ("p", "prompt", "p1", "one two"),
        ("f", "fineweb", "f1", "three four"),
    ])
    support = SupportConfig({"teaches": 1, "discusses": 1}, {"teaches": 1, "discusses": 1}, 1, 1, 1, 1)
    left = build_candidates(frame, support)
    right = build_candidates(frame, support)
    pd.testing.assert_frame_equal(left, right)


def test_missing_text_is_rejected_by_public_normalizer():
    with pytest.raises(TypeError):
        normalize_text(None)  # type: ignore[arg-type]
