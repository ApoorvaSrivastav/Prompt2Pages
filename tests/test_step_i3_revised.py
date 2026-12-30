from __future__ import annotations

import json

from prompt2pages.data.step_i3 import classify_revised


SUPPORT = {
    "unigram_min_docs": {"teaches": 2, "discusses": 2},
    "bigram_min_docs": {"teaches": 2, "discusses": 2},
    "prompt_unigram_min_docs": 2,
    "prompt_bigram_min_docs": 2,
    "fineweb_unigram_min_docs": 2,
    "fineweb_bigram_min_docs": 2,
}


def row(**overrides):
    value = {
        "normalized_term": "prompt injection",
        "unit_type": "bigram",
        "contrast_a_score": None,
        "contrast_b_score": None,
        "contrast_c_score": 1.0,
        "contrast_c_support_status": "sufficient",
        "support_flags": {
            "contrast_a_teaches": True,
            "contrast_a_discusses": True,
            "contrast_b_prompt": True,
            "contrast_b_fineweb": True,
        },
        "teaches_doc_freq": 2,
        "discusses_doc_freq": 2,
        "prompt_doc_freq": 2,
        "fineweb_doc_freq": 2,
    }
    value.update(overrides)
    return value


def test_c_is_primary_and_auxiliary_tags_are_separate():
    result = classify_revised(row(contrast_a_score=2.0, contrast_b_score=3.0), SUPPORT)
    assert result["revised_candidate_group"] == "C_A_B_SUPPORTED"
    assert json.loads(result["revised_contrast_evidence"]) == ["A", "B", "C"]
    assert result["revised_human_review_required"] is True


def test_c_supported_does_not_become_a_or_b_only_when_auxiliary_scores_are_missing():
    result = classify_revised(row(), SUPPORT)
    assert result["revised_candidate_group"] == "C_SUPPORTED"
    assert json.loads(result["revised_contrast_evidence"]) == ["C"]


def test_a_only_and_b_only_are_auxiliary_review_groups():
    a_only = classify_revised(row(contrast_c_score=None, contrast_c_support_status="insufficient_support", contrast_a_score=1.0), SUPPORT)
    b_only = classify_revised(row(contrast_c_score=None, contrast_c_support_status="insufficient_support", contrast_b_score=1.0), SUPPORT)
    assert a_only["revised_candidate_group"] == "A_ONLY"
    assert b_only["revised_candidate_group"] == "B_ONLY"


def test_c_negative_and_low_support_are_retained_explicitly():
    negative = classify_revised(row(contrast_c_score=0.0), SUPPORT)
    low = classify_revised(row(contrast_c_score=None, contrast_c_support_status="insufficient_support"), SUPPORT)
    assert negative["revised_candidate_group"] == "NEGATIVE_OR_NON_DISCRIMINATIVE"
    assert low["revised_candidate_group"] == "LOW_SUPPORT"


def test_conflicting_auxiliary_evidence_is_not_silently_promoted():
    result = classify_revised(row(contrast_a_score=-1.0), SUPPORT)
    assert result["revised_candidate_group"] == "AMBIGUOUS_OR_CONFLICTING"


def test_null_scores_are_not_negative_scores():
    result = classify_revised(row(contrast_c_score=None, contrast_c_support_status="sufficient"), SUPPORT)
    assert result["revised_candidate_group"] == "AMBIGUOUS_OR_CONFLICTING"


def test_missing_ab_support_is_explicitly_auxiliary_absence():
    value = row(contrast_a_score=1.0, contrast_b_score=1.0)
    value["support_flags"] = {
        "contrast_a_teaches": False,
        "contrast_a_discusses": False,
        "contrast_b_prompt": False,
        "contrast_b_fineweb": False,
    }
    result = classify_revised(value, SUPPORT)
    assert result["revised_candidate_group"] == "C_SUPPORTED"
    assert json.loads(result["revised_contrast_evidence"]) == ["C"]
