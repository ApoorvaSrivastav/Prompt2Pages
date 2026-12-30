from __future__ import annotations

import json

import pandas as pd
import pytest

from prompt2pages.data.step_i3_revised_clusters import (
    ELIGIBLE_GROUPS, attach_contexts, attach_revised_source_refs,
    load_revised_population, validate_reconciliation,
)


def test_only_c_primary_groups_are_eligible():
    assert set(ELIGIBLE_GROUPS) == {"C_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "C_A_B_SUPPORTED"}
    with pytest.raises(ValueError):
        load_revised_population(__file__, ["LOW_SUPPORT"])


def test_source_refs_preserve_ab_and_c_evidence_without_deduping_ids_incorrectly():
    frame = pd.DataFrame([{
        "term_id": "t1", "normalized_term": "term", "source_examples": json.dumps(["discusses:step-e:r1"]),
        "contrast_c_source_examples": json.dumps(["step-i1.1-unrelated:r2", "step-i1.1-unrelated:r2"]),
    }])
    result = attach_revised_source_refs(frame)
    assert json.loads(result.iloc[0].source_example_ids) == ["discusses:step-e:r1", "step-i1.1-unrelated:r2"]


def test_reconciliation_rejects_missing_or_duplicate_ids():
    frame = pd.DataFrame([{"term_id": "t1", "candidate_group": "C_SUPPORTED", "cluster_id": "C_SUPPORTED__unigram__c0001", "missing_context_count": 0}])
    assert validate_reconciliation(frame, {"t1"}, {"C_SUPPORTED"})["candidate_count"] == 1
    with pytest.raises(ValueError):
        validate_reconciliation(pd.concat([frame, frame]), {"t1"}, {"C_SUPPORTED"})


def test_context_failure_is_explicit_not_zero_hit():
    frame = pd.DataFrame([{"source_example_ids": json.dumps(["missing-id"])}])
    result = attach_contexts(frame, {})
    assert result.iloc[0].missing_context_count == 1
    assert json.loads(result.iloc[0].source_contexts)[0]["missing"] is True
