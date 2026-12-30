from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.seeds.run_step_f5_3b_baseline_probe import (
    C_VALUES,
    EXPECTED_EMBEDDING_HASH,
    EXPECTED_INDEX_HASH,
    build_estimator,
    load_and_validate,
    load_config,
    metrics,
    probability_distributions,
    run_outer_task,
)

ROOT = Path(__file__).resolve().parents[1]


def test_authoritative_hashes_and_existing_folds_are_unchanged() -> None:
    config = load_config(ROOT / "configs/step_f5_3b_baseline_probe.yaml")
    embeddings, index, f2, folds, _, _ = load_and_validate(ROOT, config)
    assert hashlib.sha256((ROOT / config["inputs"]["embeddings"]).read_bytes()).hexdigest() == EXPECTED_EMBEDDING_HASH
    assert hashlib.sha256((ROOT / config["inputs"]["index"]).read_bytes()).hexdigest() == EXPECTED_INDEX_HASH
    assert len(embeddings) == len(index) == len(f2) == len(folds) == 377
    assert folds.groupby("parent_document_id").fold_id.nunique().max() == 1
    assert set(config["c_values"]) == set(C_VALUES)


def test_estimator_contains_training_only_preprocessing() -> None:
    config = load_config(ROOT / "configs/step_f5_3b_baseline_probe.yaml")
    e5 = build_estimator("E5", 1.0, config)
    tfidf = build_estimator("TF-IDF", 1.0, config)
    assert list(e5.named_steps) == ["scaler", "logistic"]
    assert list(tfidf.named_steps) == ["tfidf", "logistic"]
    assert tfidf.named_steps["tfidf"].ngram_range == (1, 2)
    assert tfidf.named_steps["tfidf"].token_pattern == r"(?u)\b\w\w+\b"


def test_positive_mapping_and_metrics_are_finite() -> None:
    y = np.asarray([0, 1, 0, 1])
    probabilities = np.asarray([0.1, 0.9, 0.2, 0.8])
    result = metrics(y, probabilities)
    assert result["teaches_precision"] == 1.0
    assert result["teaches_recall"] == 1.0
    assert all(np.isfinite(value) for value in result.values() if isinstance(value, float))


def test_probability_distribution_preserves_true_label_groups() -> None:
    frame = pd.DataFrame({"representation": ["E5"] * 4, "split": ["train", "train", "heldout", "heldout"], "true_label": ["teaches", "discusses", "teaches", "discusses"], "probability_teaches": [0.8, 0.2, 0.7, 0.3]})
    distribution = probability_distributions(frame)
    assert len(distribution) == 4
    assert set(distribution.true_label) == {"teaches", "discusses"}


def test_real_nested_probe_alignment_and_determinism() -> None:
    config = load_config(ROOT / "configs/step_f5_3b_baseline_probe.yaml")
    embeddings, index, _, folds, _, _ = load_and_validate(ROOT, config)
    index = index.merge(pd.read_parquet(ROOT / "data/processed/step_f/eligible_seed_chunks.parquet")[["chunk_id", "chunk_text"]], on="chunk_id", validate="one_to_one")
    first_metrics, first_predictions, _ = run_outer_task("E5", embeddings, index, folds, config)
    second_metrics, second_predictions, _ = run_outer_task("E5", embeddings, index, folds, config)
    pd.testing.assert_frame_equal(first_metrics, second_metrics)
    pd.testing.assert_frame_equal(first_predictions, second_predictions)
    assert (first_predictions.split == "heldout").sum() == 377
    assert (first_predictions.split == "train").sum() == 377 * 4
    assert first_predictions.chunk_id.nunique() == 377
    assert first_predictions.probability_teaches.between(0, 1).all()
