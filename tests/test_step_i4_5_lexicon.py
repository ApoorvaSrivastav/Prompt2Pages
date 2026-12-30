from __future__ import annotations

import pytest

from prompt2pages.data.step_i4_lexicon import (
    LexiconEntry,
    MatchError,
    match_document,
    match_document_safe,
    stable_entry_id,
    validate_entries,
)


def entry(term: str, term_type: str) -> LexiconEntry:
    return LexiconEntry(stable_entry_id(term, term_type), term, term_type)


def test_ids_are_stable_and_term_type_is_part_of_identity():
    assert stable_entry_id("prompt", "unigram") == stable_entry_id("prompt", "unigram")
    assert stable_entry_id("prompt", "unigram") != stable_entry_id("prompt", "bigram")
    assert stable_entry_id("prompt injection", "bigram").startswith("lex1_")


def test_matching_reuses_frozen_normalization():
    result = match_document("  JAILBREAK\r\nmethod  ", [entry("jailbreak", "unigram")])
    assert result["status"] == "success"
    assert result["lex_hits"] == 1


def test_repeated_occurrences_of_one_entry_count_once():
    result = match_document("jailbreak jailbreak jailbreak", [entry("jailbreak", "unigram")])
    assert result["lex_hits"] == 1
    assert result["lex_score"] == 1.0


def test_overlapping_unigram_and_bigram_count_independently():
    result = match_document("Prompt injection", [entry("prompt", "unigram"), entry("prompt injection", "bigram")])
    assert result["lex_hits"] == 2
    assert set(result["matched_terms"]) == {"prompt", "prompt injection"}
    assert result["matched_entry_ids"] == sorted(result["matched_entry_ids"])


def test_successful_zero_hit_is_not_failure():
    result = match_document_safe("ordinary prose", [entry("jailbreak", "unigram")])
    assert result["status"] == "success"
    assert result["lex_hits"] == 0
    failed = match_document_safe(None, [entry("jailbreak", "unigram")])
    assert failed["status"] == "failed"
    assert failed["lex_hits"] is None


def test_duplicate_identity_and_bad_weight_are_rejected():
    one = entry("prompt", "unigram")
    with pytest.raises(MatchError):
        validate_entries([one, one])
    with pytest.raises(MatchError):
        validate_entries([LexiconEntry(one.entry_id, one.normalized_term, one.term_type, 2.0)])
