from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from prompt2pages.data.step_i import SupportConfig, _record, build_candidates, weighted_log_odds
from prompt2pages.data.step_i2_contrast_c import build_contrast_c


def _frame(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([_record(record_id=i, source_category=label, source_document_id=doc, chunk_id=i, text=text, provenance={}) for i, label, doc, text in rows])


def test_contrast_c_reuses_weighted_log_odds_and_support_semantics() -> None:
    related = _frame([("r1", "related", "d1", "alpha alpha beta"), ("r2", "related", "d2", "alpha beta")])
    unrelated = _frame([("u1", "unrelated", "u1", "alpha gamma"), ("u2", "unrelated", "u2", "gamma")])
    original = build_candidates(pd.concat([related.assign(source_category="teaches"), unrelated.assign(source_category="discusses")]), SupportConfig({"teaches": 1, "discusses": 1}, {"teaches": 1, "discusses": 1}, 1, 1, 1, 1)).iloc[0:0]
    config = {"support": {"related_min_parent_documents": {"unigram": 2, "bigram": 2}, "unrelated_min_parent_documents": {"unigram": 2, "bigram": 2}}, "estimator": {"prior_strength": 1.0}}
    output = build_contrast_c(related, unrelated, original, config)
    alpha = output[(output.normalized_term == "alpha") & output.unit_type.eq("unigram")].iloc[0]
    assert alpha.related_count == 3 and alpha.unrelated_count == 1
    assert alpha.related_parent_document_freq == 2 and alpha.unrelated_parent_document_freq == 1
    assert pd.isna(alpha.contrast_c_score)
    fixture = weighted_log_odds(3, 1, 10, 10, 4, 20, prior_strength=1.0)
    assert fixture == pytest.approx(0.9162894454)


def test_contrast_c_zero_count_and_bigram_support() -> None:
    related = _frame([("r1", "related", "d1", "alpha beta"), ("r2", "related", "d2", "alpha beta")])
    unrelated = _frame([("u1", "unrelated", "u1", "alpha beta"), ("u2", "unrelated", "u2", "alpha gamma")])
    config = {"support": {"related_min_parent_documents": {"unigram": 2, "bigram": 2}, "unrelated_min_parent_documents": {"unigram": 2, "bigram": 2}}, "estimator": {"prior_strength": 1.0}}
    output = build_contrast_c(related, unrelated, pd.DataFrame(columns=["term_id", "normalized_term", "unit_type"]), config)
    bigram = output[(output.normalized_term == "alpha beta") & output.unit_type.eq("bigram")].iloc[0]
    assert bigram.related_chunk_freq == 2 and bigram.unrelated_chunk_freq == 1
    assert bigram.related_parent_document_freq == 2 and bigram.unrelated_parent_document_freq == 1
    assert bigram.contrast_c_support_status == "insufficient_support"


def test_contrast_c_fixture_execution_is_deterministic() -> None:
    related = _frame([("r1", "related", "d1", "alpha beta"), ("r2", "related", "d2", "alpha beta")])
    unrelated = _frame([("u1", "unrelated", "u1", "alpha gamma"), ("u2", "unrelated", "u2", "alpha gamma")])
    config = {"support": {"related_min_parent_documents": {"unigram": 2, "bigram": 2}, "unrelated_min_parent_documents": {"unigram": 2, "bigram": 2}}, "estimator": {"prior_strength": 1.0}}
    original = pd.DataFrame(columns=["term_id", "normalized_term", "unit_type"])
    left = build_contrast_c(related, unrelated, original, config)
    right = build_contrast_c(related, unrelated, original, config)
    pd.testing.assert_frame_equal(left, right)


def test_generated_i2_artifacts_are_pass_and_historical_hashes_unchanged() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "data/lexicon/i2_contrast_c_manifest_v1.json"
    if not path.exists():
        pytest.skip("Contrast C artifacts have not been generated yet")
    manifest = json.loads(path.read_text())
    assert manifest["status"] in {"PASS", "PASS_WITH_DOCUMENTED_LIMITATION"}
    assert manifest["class_counts"]["related_chunks"] == 377
    assert manifest["class_counts"]["unrelated_chunks"] == 173
    assert manifest["class_counts"]["unrelated_parent_documents"] == 80
    assert manifest["historical_original_artifacts_unchanged"] is True
    candidates = pd.read_parquet(root / "data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet")
    assert candidates.term_id.is_unique
    assert set(candidates.unit_type) == {"unigram", "bigram"}
    assert {"contrast_a_score", "contrast_b_score", "contrast_c_score"} <= set(candidates.columns)
