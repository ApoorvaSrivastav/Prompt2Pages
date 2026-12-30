from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from prompt2pages.data.step_i import _record, lexical_tokens, normalize_text
from prompt2pages.data.step_i1_1 import build_unrelated_term_counts


def test_i1_primitives_are_reused_for_unrelated_records() -> None:
    assert normalize_text(" A\r\nB ") == "a b"
    assert lexical_tokens("x/y _ z!") == ["x/y", "_", "z", "!"]
    record = _record(record_id="r", source_category="unrelated", source_document_id="d", chunk_id="c", text="A A B", provenance={})
    frame = pd.DataFrame([record])
    frame["parent_document_id"] = "d"
    terms = build_unrelated_term_counts(frame)
    assert terms.set_index(["unit_type", "normalized_term"]).loc[("unigram", "a"), "occurrence_count"] == 2
    assert terms.set_index(["unit_type", "normalized_term"]).loc[("bigram", "a a"), "chunk_support"] == 1


def test_i1_1_outputs_are_additive_and_validated() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "data/lexicon/i1_1_unrelated_r1_20261229/manifest.json"
    if not manifest_path.exists():
        pytest.skip("I1.1 artifacts have not been generated yet")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["selection"] == {"chunk_count": 173, "distinct_parent_document_count": 80, "label": "unrelated"}
    assert manifest["historical_original_artifacts_unchanged"] is True
    records = pd.read_parquet(root / "data/lexicon/i1_1_unrelated_r1_20261229/unrelated_processed_records.parquet")
    terms = pd.read_parquet(root / "data/lexicon/i1_1_unrelated_r1_20261229/unrelated_term_counts.parquet")
    assert len(records) == 173 and records.chunk_id.nunique() == 173
    assert records.human_final_label.eq("unrelated").all()
    assert records.parent_document_id.nunique() == 80
    assert terms.occurrence_count.gt(0).all()
    assert terms.chunk_support.gt(0).all() and terms.document_support.gt(0).all()
