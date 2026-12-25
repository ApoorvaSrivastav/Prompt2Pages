import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.prompt_examples_h5 import (
    _batch_identity,
    generate_prompt_embeddings,
    normalize_embeddings,
    validate_embedding_matrix,
)


def _fixture(tmp_path, rows=3):
    chunks = tmp_path / "chunks.parquet"
    manifest = tmp_path / "chunks.json"
    frame = pd.DataFrame([
        {"chunk_id": f"c{i}", "document_id": f"d{i // 2}", "canonical_record_id": f"d{i // 2}", "chunk_index": i % 2, "chunk_text": f"text {i}", "token_count": 2, "source_dataset": "wild", "source_record_id": f"r{i}", "chunking_run_id": "c5"}
        for i in range(rows)
    ])
    frame.to_parquet(chunks, index=False)
    digest = hashlib.sha256(chunks.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"status": "completed", "chunking_run_id": "c5", "counts": {"chunk_count": rows}, "outputs": {"chunks": {"sha256": digest}}}))
    return chunks, manifest


class FakeModel:
    max_seq_length = 512
    device = "cpu"
    tokenizer = None

    def __init__(self):
        import torch
        self._parameter = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def eval(self):
        return self

    def parameters(self):
        return iter([self._parameter])

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        return np.tile(np.array([[3.0, 4.0]], dtype=np.float32), (len(texts), 192))


def test_normalization_and_validation():
    result = normalize_embeddings([[3.0, 4.0], [0.0, 2.0]])
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    assert validate_embedding_matrix(result, 2, 2)["rows"] == 2
    with pytest.raises(ValueError, match="non-finite"):
        normalize_embeddings([[np.nan, 1.0]])


def test_batch_identity_includes_chunk_text_hashes():
    first = _batch_identity(["a"], ["hash-a"], "config")
    assert first != _batch_identity(["a"], ["hash-b"], "config")
    assert first != _batch_identity(["b"], ["hash-a"], "config")


def test_mapping_and_cache_reuse(tmp_path):
    chunks, manifest = _fixture(tmp_path)
    out = tmp_path / "out"
    tokenizer = type("Tokenizer", (), {"__call__": lambda self, texts, **kwargs: {"input_ids": [[1, 2] for _ in texts] if isinstance(texts, list) else [1, 2]}})()
    model_factory = lambda *args: type("M", (FakeModel,), {"tokenizer": tokenizer})()
    first = generate_prompt_embeddings(chunks_path=chunks, input_manifest_path=manifest, output_dir=out, run_id="h5", batch_size=2, model_factory=model_factory, expected_chunk_count=3)
    second = generate_prompt_embeddings(chunks_path=chunks, input_manifest_path=manifest, output_dir=out, run_id="h5", batch_size=2, model_factory=model_factory, expected_chunk_count=3)
    assert first["validation"]["rows"] == 3
    assert second["cache_hit"] is True
    mapping = pd.read_parquet(out / "chunk_embedding_map.parquet")
    assert mapping["embedding_row"].tolist() == [0, 1, 2]
    assert mapping["chunk_id"].is_unique
