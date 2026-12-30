from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.step_f_embeddings import (
    EXPECTED_DIMENSION,
    StepFEmbeddingError,
    _cache_identity,
    _encode_batch,
    generate_embeddings,
    load_and_validate_f2,
    masked_mean_pool,
)


def _config(tmp_path):
    return {
        "embedding": {"model_name": "intfloat/e5-small-v2", "model_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "tokenizer_name": "intfloat/e5-small-v2", "tokenizer_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "prefix": "passage:", "max_sequence_length": 512, "pooling": "attention_masked_mean", "normalize_embeddings": True, "output_dtype": "float32"},
        "selection": {"eligible_labels": ["teaches", "discusses"], "annotation_field": "human_label", "chunk_id_field": "chunk_id"},
        "reproducibility": {"seed": 42, "deterministic": True},
        "f3": {"input": "eligible.parquet", "input_manifest": "f2.json", "output_directory": "out", "embeddings": "out/seed_chunks_e5_small_v2.npy", "index": "out/seed_embedding_index.parquet", "run_metadata": "out/seed_embedding_run.json", "manifest": "out/seed_embedding_manifest.json", "batch_size": 2, "device": "cpu"},
    }


def _write_fixture(tmp_path, count=4):
    rows = [{"chunk_id": f"c{i}", "document_id": f"d{i}", "chunk_text": f"text {i}", "human_label": "teaches" if i == 0 else "discusses", "ai_proposed_label": "possibly_relevant", "source": "GitHub", "token_count": 2} for i in range(count)]
    path = tmp_path / "eligible.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        if kwargs.get("truncation") is False:
            return {"input_ids": [[1, 2, 3] for _ in texts]}
        import torch
        return {"input_ids": torch.tensor([[1, 2, 3] for _ in texts]), "attention_mask": torch.tensor([[1, 1, 1] for _ in texts])}


class FakeModel:
    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, **kwargs):
        import torch
        # Token vectors are [1,0] and [0,1] for a two-token masked mean.
        values = torch.zeros((len(kwargs["input_ids"]), 3, EXPECTED_DIMENSION), dtype=torch.float32)
        values[:, 0, 0] = 1.0
        values[:, 1, 1] = 1.0
        values[:, 2, :] = 9.0
        return type("Output", (), {"last_hidden_state": values})()


def test_masked_mean_pool_excludes_padding():
    import torch
    values = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert torch.allclose(masked_mean_pool(values, mask), torch.tensor([[0.5, 0.5]]))


def test_encode_applies_exact_prefix_and_normalizes():
    tokenizer = FakeTokenizer()
    matrix, counts, truncated = _encode_batch(tokenizer, FakeModel(), ["hello"], "cpu")
    assert tokenizer.calls[0][0] == ["passage:hello"]
    assert matrix.dtype == np.float32
    assert matrix.shape == (1, EXPECTED_DIMENSION)
    assert np.isclose(np.linalg.norm(matrix[0]), 1.0)
    assert counts == [3]
    assert truncated == [False]


def test_f2_input_validation_and_exact_hash(tmp_path):
    path = _write_fixture(tmp_path)
    frame, digest = load_and_validate_f2(path, expected_count=4, expected_label_counts={"teaches": 1, "discusses": 3})
    assert frame["chunk_id"].tolist() == ["c0", "c1", "c2", "c3"]
    assert frame.loc[0, "chunk_text_sha256"] == hashlib.sha256(b"text 0").hexdigest()
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_f2_validation_rejects_duplicates(tmp_path):
    path = _write_fixture(tmp_path)
    frame = pd.read_parquet(path)
    frame.loc[1, "chunk_id"] = "c0"
    frame.to_parquet(path, index=False)
    with pytest.raises(StepFEmbeddingError, match="duplicate"):
        load_and_validate_f2(path, expected_count=4, expected_label_counts={"teaches": 1, "discusses": 3})


def test_cache_identity_changes_for_text_or_config(tmp_path):
    frame = pd.DataFrame({"chunk_id": ["a"], "chunk_text_sha256": ["h1"]})
    first = _cache_identity(frame, "config1", "rev", "rev")
    changed_text = frame.assign(chunk_text_sha256="h2")
    changed_config = _cache_identity(frame, "config2", "rev", "rev")
    assert first != _cache_identity(changed_text, "config1", "rev", "rev")
    assert first != changed_config


def test_generate_restart_safe_and_cache_reuses_batches(tmp_path):
    input_path = _write_fixture(tmp_path)
    config = _config(tmp_path)
    config["f3"]["input"] = str(input_path)
    config["f3"]["embeddings"] = str(tmp_path / "out/seed_chunks_e5_small_v2.npy")
    config["f3"]["index"] = str(tmp_path / "out/seed_embedding_index.parquet")
    config["f3"]["run_metadata"] = str(tmp_path / "out/seed_embedding_run.json")
    config["f3"]["manifest"] = str(tmp_path / "out/seed_embedding_manifest.json")
    config_path = tmp_path / "config.yaml"
    import yaml
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    calls = []
    def factory(*args):
        calls.append(args)
        return FakeTokenizer(), FakeModel(), "cpu"

    first = generate_embeddings(config_path, tmp_path, model_factory=factory, expected_count=4, expected_label_counts={"teaches": 1, "discusses": 3})
    second = generate_embeddings(config_path, tmp_path, model_factory=factory, expected_count=4, expected_label_counts={"teaches": 1, "discusses": 3})
    assert first["records"] == 4
    assert second["cache"]["cache_hits"] == 2
    assert np.load(tmp_path / "out/seed_chunks_e5_small_v2.npy").shape == (4, EXPECTED_DIMENSION)
    assert pd.read_parquet(tmp_path / "out/seed_embedding_index.parquet")["vector_row"].tolist() == [0, 1, 2, 3]
    assert len(calls) == 1
