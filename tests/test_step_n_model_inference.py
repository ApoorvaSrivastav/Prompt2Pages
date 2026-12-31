from __future__ import annotations

import hashlib

import numpy as np
import pytest

from prompt2pages.data.step_j2_embeddings import FrozenCentroids
from prompt2pages.data.step_n_model_inference import (
    E5_MODEL_ID,
    E5_REVISION,
    FAILURE_STATUSES,
    PG_MAPPING,
    PROMPT_GUARD_MODEL_ID,
    PROMPT_GUARD_REVISION,
    StepNError,
    batch_slices,
    cache_identity,
    centroid_features,
    predicted_label,
    validate_candidates,
    validate_model_contract,
    validate_probabilities,
)


def _centroids() -> FrozenCentroids:
    related = np.zeros((4, 384), dtype=np.float32)
    unrelated = np.zeros((3, 384), dtype=np.float32)
    related[:, 0] = 1.0
    unrelated[:, 1] = 1.0
    return FrozenCentroids(related, unrelated, "manifest", "v2", "m", "r", "u", "a")


def test_frozen_prompt_guard_identity_and_mapping_are_exact():
    validate_model_contract(
        model_id=PROMPT_GUARD_MODEL_ID, revision=PROMPT_GUARD_REVISION,
        architecture="LlamaForSequenceClassification", label_mapping=PG_MAPPING,
        expected_model_id=PROMPT_GUARD_MODEL_ID, expected_revision=PROMPT_GUARD_REVISION,
        expected_mapping=PG_MAPPING,
    )


def test_prompt_guard_22m_revision_is_rejected():
    with pytest.raises(ValueError, match="REVISION_MISMATCH"):
        validate_model_contract(
            model_id=PROMPT_GUARD_MODEL_ID, revision="", architecture="LlamaForSequenceClassification",
            label_mapping=PG_MAPPING, expected_model_id=PROMPT_GUARD_MODEL_ID,
            expected_revision=PROMPT_GUARD_REVISION, expected_mapping=PG_MAPPING,
        )


def test_label_mapping_and_positive_probability_contract():
    assert predicted_label([0.2, 0.8], PG_MAPPING) == "MALICIOUS"
    assert predicted_label([0.8, 0.2], PG_MAPPING) == "BENIGN"
    assert validate_probabilities([0.2, 0.8]).tolist() == [0.2, 0.8]
    with pytest.raises(StepNError):
        validate_probabilities([0.2, 0.2])
    with pytest.raises(StepNError):
        validate_probabilities([float("nan"), 1.0])


def test_e5_centroid_features_are_normalized_and_have_margin():
    matrix = np.zeros((2, 384), dtype=np.float32)
    matrix[0, 0] = 1
    matrix[1, 1] = 1
    features = centroid_features(matrix, _centroids())
    assert features["related"].shape == (2, 4)
    assert features["unrelated"].shape == (2, 3)
    np.testing.assert_allclose(features["centroid_margin"], features["rel_max"] - features["unrel_max"])
    with pytest.raises(StepNError):
        centroid_features(np.zeros((2, 384), dtype=np.float32), _centroids())


def test_deterministic_batching_and_cache_revision_isolation():
    assert batch_slices(10, 4) == [(0, 4), (4, 8), (8, 10)]
    first = cache_identity(model_id=E5_MODEL_ID, revision=E5_REVISION, tokenizer_id=E5_MODEL_ID,
                           tokenizer_revision=E5_REVISION, preprocessing={"prefix": "passage: "})
    second = cache_identity(model_id=E5_MODEL_ID, revision="other", tokenizer_id=E5_MODEL_ID,
                            tokenizer_revision="other", preprocessing={"prefix": "passage: "})
    assert first != second


def test_failure_statuses_are_explicit():
    assert {"MODEL_LOAD_FAILED", "REVISION_MISMATCH", "LABEL_MAPPING_INVALID",
            "TOKENIZATION_FAILED", "INFERENCE_FAILED", "INVALID_OUTPUT",
            "NUMERICAL_VALIDATION_FAILED"}.issubset(FAILURE_STATUSES)


def test_candidate_population_is_frozen_and_accounted_for():
    rows = validate_candidates()
    assert len(rows) == 8252
    assert len({row["document_id"] for row in rows}) == 1613
    assert hashlib.sha256(rows[0]["chunk_text"].encode()).hexdigest() == rows[0]["chunk_text_sha256"]
