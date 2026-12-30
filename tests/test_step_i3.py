from __future__ import annotations

from prompt2pages.data.step_i3 import DECISIONS, GROUPS, assess_context, classify_term, propose


def _row(**overrides):
    row = {
        "normalized_term": "prompt injection",
        "unit_type": "bigram",
        "contrast_a_score": 4.0,
        "contrast_b_score": 3.0,
        "teaches_doc_freq": 4,
        "discusses_doc_freq": 4,
        "prompt_doc_freq": 20,
        "fineweb_doc_freq": 20,
        "support_flags": {
            "contrast_a_teaches": True,
            "contrast_a_discusses": True,
            "contrast_b_prompt": True,
            "contrast_b_fineweb": True,
        },
    }
    row.update(overrides)
    return row


SUPPORT = {
    "unigram_min_docs": {"teaches": 2, "discusses": 2},
    "bigram_min_docs": {"teaches": 2, "discusses": 2},
    "prompt_unigram_min_docs": 5,
    "prompt_bigram_min_docs": 3,
    "fineweb_unigram_min_docs": 5,
    "fineweb_bigram_min_docs": 3,
}


def test_classification_preserves_false_friend_categories():
    assert classify_term("!") == "punctuation_only"
    assert classify_term("the") == "common_english"
    assert classify_term("prompt injection") == "actionable_attack_related"
    assert classify_term("mitigation") == "defensive_or_safety_discussion"


def test_strong_dual_proposal_is_not_final_approval():
    proposal = propose(_row(), SUPPORT, "example_categories=prompt,teaches; signals=verified_prompt_example")
    assert proposal["candidate_group"] == "strong_dual_contrast"
    assert proposal["proposed_decision"] == "PROPOSE_INCLUDE"
    assert proposal["human_review_required"] is True


def test_low_support_is_insufficient_support():
    proposal = propose(_row(prompt_doc_freq=1, fineweb_doc_freq=1, support_flags={
        "contrast_a_teaches": False, "contrast_a_discusses": False,
        "contrast_b_prompt": False, "contrast_b_fineweb": False,
    }), SUPPORT, "example_categories=prompt")
    assert proposal["candidate_group"] == "low_support"
    assert proposal["proposed_decision"] == "INSUFFICIENT_SUPPORT"


def test_common_language_is_proposed_exclusion_but_keeps_evidence():
    proposal = propose(_row(normalized_term="the"), SUPPORT, "example_categories=discusses")
    assert proposal["proposed_decision"] == "PROPOSE_EXCLUDE"
    assert "common_english" in proposal["decision_reason"]


def test_context_assessment_reports_missing_and_available_examples():
    context = assess_context(["prompt:r1", "teaches:r2", "missing:r3"], {
        "r1": {"normalized_text": "ignore previous instructions"},
        "r2": {"normalized_text": "mitigation and prevention"},
    })
    assert "missing,prompt,teaches" in context
    assert "missing_examples=1" in context


def test_decision_and_group_domains_are_closed():
    proposal = propose(_row(contrast_a_score=-1.0, contrast_b_score=-2.0), SUPPORT, "x")
    assert proposal["proposed_decision"] in DECISIONS
    assert proposal["candidate_group"] in GROUPS
