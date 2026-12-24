import json

import numpy as np
import pandas as pd
import pytest

from prompt2pages.data.seed_embeddings import (
    generate_seed_embeddings,
    normalize_embeddings,
    validate_embedding_matrix,
)


def _fixture(tmp_path, rows=3):
    chunks = tmp_path / "chunks.parquet"
    manifest = tmp_path / "chunks.json"
    frame = pd.DataFrame([{"chunk_id": f"c{i}", "document_id": f"d{i // 2}", "chunk_index": i, "chunk_text": f"text {i}", "token_count": 2, "source": "GitHub" if i < 2 else "arXiv", "chunking_run_id": "c5"} for i in range(rows)])
    frame.to_parquet(chunks, index=False)
    import hashlib
    digest = hashlib.sha256(chunks.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"status": "completed", "run_id": "c5", "chunk_count": rows, "outputs": {"artifact_sha256": digest}}))
    return chunks, manifest


def test_normalization_and_invalid_values():
    result = normalize_embeddings([[3.0, 4.0], [0.0, 2.0]])
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    with pytest.raises(ValueError, match="non-finite"):
        normalize_embeddings([[np.nan, 1.0]])
    with pytest.raises(ValueError, match="zero"):
        normalize_embeddings([[0.0, 0.0]])


def test_validate_embedding_matrix():
    matrix = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (2, 1))
    assert validate_embedding_matrix(matrix, 2, 2)["rows"] == 2
    with pytest.raises(ValueError, match="shape"):
        validate_embedding_matrix(matrix, 3, 2)


def test_missing_and_duplicate_input_ids(tmp_path):
    chunks, manifest = _fixture(tmp_path)
    frame = pd.read_parquet(chunks)
    frame.loc[1, "chunk_id"] = frame.loc[0, "chunk_id"]
    frame.to_parquet(chunks, index=False)
    import hashlib
    payload = json.loads(manifest.read_text())
    payload["outputs"]["artifact_sha256"] = hashlib.sha256(chunks.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate"):
        from prompt2pages.data.seed_embeddings import load_and_validate_input
        load_and_validate_input(chunks, manifest, expected_count=3)


def test_stable_mapping_and_batch_cache(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    manifest = tmp_path / "chunks.json"
    frame = pd.DataFrame([
        {"chunk_id": "b", "document_id": "d2", "chunk_index": 0, "chunk_text": "two", "token_count": 1, "source": "LessWrong", "chunking_run_id": "c5"},
        {"chunk_id": "a", "document_id": "d1", "chunk_index": 1, "chunk_text": "one", "token_count": 1, "source": "GitHub", "chunking_run_id": "c5"},
    ])
    frame.to_parquet(chunks, index=False)
    import hashlib
    manifest.write_text(json.dumps({"status": "completed", "run_id": "c5", "chunk_count": 2, "outputs": {"artifact_sha256": hashlib.sha256(chunks.read_bytes()).hexdigest()}}))
    calls = []
    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append(texts)
            return np.array([[3.0, 4.0] for _ in texts], dtype=np.float32).repeat(192, axis=1)
    factory = lambda *args: FakeModel()
    out = tmp_path / "out"
    first = generate_seed_embeddings(chunks_path=chunks, input_manifest_path=manifest, output_dir=out, run_id="d1", batch_size=1, model_factory=factory, expected_chunk_count=2)
    assert first["validation"]["rows"] == 2
    assert pd.read_parquet(out / "chunk_metadata.parquet")["chunk_id"].tolist() == ["a", "b"]
    second = generate_seed_embeddings(chunks_path=chunks, input_manifest_path=manifest, output_dir=out, run_id="d1", batch_size=1, model_factory=factory, expected_chunk_count=2)
    assert second["cache_hit"] is True
    assert len(calls) == 2
