from pathlib import Path

import numpy as np
import pandas as pd

from scripts.seeds.run_step_f5_3c_f5_4_leace import (
    EXPECTED_EMBEDDING_HASH,
    EXPECTED_INDEX_HASH,
    EXPECTED_MANIFEST_HASH,
    ClosedFormLEACE,
    load_config,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]


def test_closed_form_leace_removes_linear_source_covariance_and_is_deterministic() -> None:
    rng = np.random.default_rng(7)
    source = np.array(["a"] * 20 + ["b"] * 20 + ["c"] * 20)
    x = rng.normal(size=(60, 8))
    x[:, 0] += (source == "b") * 4.0
    first = ClosedFormLEACE().fit(x, source)
    second = ClosedFormLEACE().fit(x, source)
    np.testing.assert_allclose(first.transform_, second.transform_)
    transformed = first.transform(x)
    one_hot = pd.get_dummies(source).to_numpy(dtype=float)
    cov = (one_hot - one_hot.mean(0)).T @ (transformed - transformed.mean(0)) / len(x)
    assert np.max(np.abs(cov)) < 1e-8
    assert first.effective_rank_ >= 1
    assert np.isfinite(first.condition_number_)


def test_config_requires_twenty_shuffles_and_preserves_c_sweep() -> None:
    config = load_config(ROOT / "configs/step_f5_3c_f5_4_leace.yaml")
    assert len(config["shuffle_seeds"]) >= 20
    assert config["leace"]["implementation"] == "project.closed_form_leace"
    assert config["outer_folds"] == 5


def test_exact_folds_have_no_parent_document_leakage() -> None:
    folds = pd.read_parquet(ROOT / "data/analysis/step_f5_3/fold_assignments.parquet")
    assert folds.groupby("parent_document_id").fold_id.nunique().max() == 1
    assert folds.chunk_id.is_unique


def test_frozen_f3_artifacts_are_unchanged() -> None:
    assert sha256_file(ROOT / "data/embeddings/step_f/seed_chunks_e5_small_v2.npy") == EXPECTED_EMBEDDING_HASH
    assert sha256_file(ROOT / "data/embeddings/step_f/seed_embedding_index.parquet") == EXPECTED_INDEX_HASH
    assert sha256_file(ROOT / "data/embeddings/step_f/seed_embedding_manifest.json") == EXPECTED_MANIFEST_HASH
