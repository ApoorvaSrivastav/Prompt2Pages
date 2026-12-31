import itertools
import re

import pytest

from prompt2pages.data import step_m_candidate_chunking as m
from prompt2pages.data.step_m_verification import validate_chunks


class Tokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, add_special_tokens=False, **kwargs):
        spans = [match.span() for match in re.finditer(r"\w+|[^\w\s]", text)]
        mask = [0] * len(spans)
        if add_special_tokens:
            spans = [(0, 0), *spans, (0, 0)]
            mask = [1, *mask, 1]
        return {
            "input_ids": list(range(len(spans))),
            "offset_mapping": spans,
            "special_tokens_mask": mask,
        }


def doc(text, tier="tier_1"):
    hits = 2 if tier == "tier_1" else 1
    return {
        "document_id": "abc",
        "content_sha256": m.sha256_text(text),
        "candidate_tier": tier,
        "lex_hits": hits,
        "lex_score": float(hits),
        "matched_entry_ids": ["a", "b"][:hits],
        "retrieval_policy_version": "v2",
        "active_candidate": True,
        "url": "https://example.org",
        "domain": "example.org",
        "source_metadata": {"key": "value"},
    }


@pytest.mark.parametrize(
    "length,sizes", [(1, [5]), (508, [512]), (509, [512, 69]), (1000, [512, 512, 116])]
)
@pytest.mark.parametrize("tier", list(m.TIERS))
def test_windows(length, sizes, tier):
    text = " word " * length
    d = doc(text, tier)
    tok = Tokenizer()
    s, rows = m.process(d, text, tok, set())
    assert s["processing_status"] == "SUCCESS"
    assert (s, rows) == m.process(d, text, tok, set())
    assert [r["chunk_token_count"] for r in rows] == sizes
    assert [r["chunk_index"] for r in rows] == list(range(len(rows)))
    assert all(
        a["chunk_end_token"] - b["chunk_start_token"] == 64
        for a, b in itertools.pairwise(rows)
    )
    assert all(all(r[k] == v for k, v in d.items()) for r in rows)
    assert validate_chunks(d, text, rows, tok, set()) == length


@pytest.mark.parametrize("text", ["", "  \n"])
def test_empty(text):
    s, rows = m.process(doc(text), text, Tokenizer(), set())
    assert not rows and s["processing_status"] == "EMPTY_TEXT" and s["failure_reason"]


def broken(*args, **kwargs):
    raise RuntimeError("offline")


@pytest.mark.parametrize(
    "tok,status",
    [
        (broken, "TOKENIZATION_FAILED"),
        (lambda *a, **k: {}, "TOKENIZATION_FAILED"),
        (lambda *a, **k: {"offset_mapping": []}, "ZERO_CHUNKS"),
        (
            lambda *a, **k: {"offset_mapping": [(0, 1)], "input_ids": [1] * 513},
            "TOKENIZATION_FAILED",
        ),
    ],
)
def test_bad_tokens(tok, status):
    s, rows = m.process(doc("a"), "a", tok, set())
    assert not rows and s["processing_status"] == status and s["failure_reason"]


def test_identity():
    d = doc("a")
    with pytest.raises(ValueError, match="duplicate"):
        m.unique([d, d])
    assert (
        m.process(d, "b", Tokenizer(), set())[0]["processing_status"] == "INVALID_INPUT"
    )
    seen = set()
    m.process(d, "a", Tokenizer(), seen)
    s, rows = m.process(d, "a", Tokenizer(), seen)
    assert not rows and "collision" in s["failure_reason"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("chunk_start_token", 1),
        ("chunk_token_count", 513),
        ("chunk_index", 2),
        ("domain", "bad"),
        ("lex_score", 0),
        ("chunk_id", "bad"),
        ("chunk_text", "bad"),
    ],
)
def test_verifier_detects_corruption(field, value):
    d = doc("a")
    _, rows = m.process(d, "a", Tokenizer(), set())
    rows[0][field] = value
    with pytest.raises(ValueError):
        validate_chunks(d, "a", rows, Tokenizer(), set())
