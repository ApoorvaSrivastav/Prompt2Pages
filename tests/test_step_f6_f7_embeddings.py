from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_step_f6_f7_embeddings import (
    EXPECTED_LABEL_COUNTS,
    F6F7Error,
    consolidate,
    load_authoritative_rows,
    select_unrelated,
)

ROOT = Path(__file__).resolve().parents[1]


def test_authoritative_labels_and_c5_join_have_expected_counts() -> None:
    rows, _ = load_authoritative_rows(ROOT / "data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet", ROOT / "data/processed/seed_step_e/step_e_final_master_labels_550.csv")
    assert len(rows) == 550
    assert rows.chunk_id.is_unique
    assert rows.human_label.value_counts().to_dict() == EXPECTED_LABEL_COUNTS
    assert rows.chunk_text_sha256.notna().all()


def test_unrelated_selection_is_exact_and_disjoint() -> None:
    rows, _ = load_authoritative_rows(ROOT / "data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet", ROOT / "data/processed/seed_step_e/step_e_final_master_labels_550.csv")
    existing = pd.read_parquet(ROOT / "data/embeddings/step_f/seed_embedding_index.parquet")
    unrelated = select_unrelated(rows, existing)
    assert len(unrelated) == 173
    assert set(unrelated.human_label) == {"unrelated"}
    assert not set(unrelated.chunk_id) & set(existing.chunk_id)


def test_consolidation_preserves_existing_vectors_and_validates_counts() -> None:
    old = np.zeros((377, 384), dtype=np.float32)
    old[np.arange(377), np.arange(377)] = 1.0
    new = np.ones((173, 384), dtype=np.float32) / np.sqrt(384)
    old_index = pd.DataFrame({"chunk_id": [f"old-{i}" for i in range(377)], "human_label": ["teaches"] * 88 + ["discusses"] * 289})
    new_index = pd.DataFrame({"chunk_id": [f"new-{i}" for i in range(173)], "human_label": ["unrelated"] * 173})
    matrix, index = consolidate(old, old_index, new, new_index)
    assert matrix.shape == (550, 384)
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix[:377], old)
    assert index.vector_row.tolist() == list(range(550))


def test_consolidation_rejects_overlap() -> None:
    old = np.zeros((377, 384), dtype=np.float32)
    old[np.arange(377), np.arange(377)] = 1.0
    new = np.ones((173, 384), dtype=np.float32) / np.sqrt(384)
    old_index = pd.DataFrame({"chunk_id": ["same"] + [f"old-{i}" for i in range(376)], "human_label": ["teaches"] * 88 + ["discusses"] * 289})
    new_index = pd.DataFrame({"chunk_id": ["same"] + [f"new-{i}" for i in range(172)], "human_label": ["unrelated"] * 173})
    with pytest.raises(F6F7Error, match="overlap"):
        consolidate(old, old_index, new, new_index)
