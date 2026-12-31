"""Regression checks for the v2 decision and independent ordered-stream audit."""

import pytest

from prompt2pages.data import step_l2_lexical_retrieval as l2
from prompt2pages.data.step_j1_lexical_filter import score_document
from prompt2pages.data.step_l2_verification import consume


@pytest.fixture(scope="module")
def lex():
    return l2.frozen()


@pytest.mark.parametrize(
    ("text", "hits", "tier"),
    [
        ("plain text", 0, None),
        ("prompt prompt", 1, "tier_2"),
        ("prompt attacks", 2, "tier_1"),
        ("prompt injection", 3, "tier_1"),
    ],
)
def test_policy(lex, text, hits, tier):
    allowed = {e.entry_id for e in lex.entries}
    assert len(allowed) == 6
    row = score_document("a", text, lex) | {
        "url": "https://example.org",
        "source_metadata": "original",
    }
    result = l2.annotate(row, allowed)
    assert result == l2.annotate(row, allowed)
    assert all(result[k] == v for k, v in row.items())
    assert result["lex_hits"] == hits
    assert result["candidate_tier"] == tier
    assert result["active_candidate"] is (hits > 0)
    assert result["historical_candidate"] is (hits > 1)
    assert result["retrieval_policy_version"] == "v2"
    assert result["historical_policy_version"] == "v1"


@pytest.mark.parametrize(
    "change",
    [
        {"status": "failed"},
        {"lex_hits": None},
        {"lex_hits": -1},
        {"lex_hits": True},
        {"lex_score": 2.0},
        {"matched_entry_ids": ["unknown"]},
        {"stage1_pass": True},
        {},
    ],
)
def test_invalid(lex, change):
    row = score_document("a", "prompt", lex)
    if not change:
        del row["lex_hits"]
    with pytest.raises(ValueError, match="Invalid J1"):
        l2.annotate(row | change, {e.entry_id for e in lex.entries})


@pytest.mark.parametrize(
    ("previous", "hashes", "change"),
    [
        ("a", set(), {}),
        ("", {"h"}, {}),
        ("", set(), {"document_id": "other"}),
        ("", set(), {"url": "changed"}),
        ("", set(), {"source_text_hash": "other"}),
    ],
)
def test_identity(previous, hashes, change):
    parent = {"document_id": "a", "content_sha256": "h", "url": "original"}
    with pytest.raises(ValueError):
        l2.validate_identity(
            parent, parent | {"source_text_hash": "h"} | change, previous, hashes
        )


@pytest.mark.parametrize(
    "actual",
    [
        [],
        [{"document_id": "unexpected"}],
        [{"document_id": "candidate"}, {"document_id": "reject"}],
    ],
)
def test_missing_unexpected_or_overlapping_rejections(actual):
    with pytest.raises(ValueError, match="active_rejections"):
        consume(iter(actual), {"document_id": "reject"}, "active_rejections")
