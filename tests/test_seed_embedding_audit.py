import hashlib
import json

import numpy as np
import pandas as pd

from prompt2pages.data.seed_embedding_audit import (
    embedding_statistics,
    run_audit,
    source_diversity,
)


def _write_fixture(tmp_path):
    c5_path = tmp_path / "chunks.parquet"
    c5_manifest_path = tmp_path / "c5.json"
    d1_dir = tmp_path / "d1"
    d1_dir.mkdir()
    d1_manifest_path = d1_dir / "manifest.json"
    frame = pd.DataFrame([
        {"chunk_id": "c2", "document_id": "doc-b", "chunk_index": 0, "chunk_text": "duplicate text", "token_count": 2, "source": "arXiv"},
        {"chunk_id": "c1", "document_id": "doc-a", "chunk_index": 0, "chunk_text": "duplicate text", "token_count": 2, "source": "GitHub"},
        {"chunk_id": "c3", "document_id": "doc-a", "chunk_index": 1, "chunk_text": "different", "token_count": 1, "source": "GitHub"},
        {"chunk_id": "c4", "document_id": "doc-c", "chunk_index": 0, "chunk_text": "unrelated", "token_count": 1, "source": "LessWrong"},
    ])
    frame.to_parquet(c5_path, index=False)
    c5_manifest = {"status": "completed", "run_id": "c5", "chunk_count": 4}
    c5_manifest_path.write_text(json.dumps(c5_manifest))
    ordered = frame.sort_values(["document_id", "chunk_index", "chunk_id"], kind="mergesort").reset_index(drop=True)
    vectors = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0.99, 0.1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    metadata = pd.DataFrame({"chunk_id": ordered["chunk_id"], "doc_id": ordered["document_id"], "source_family": ordered["source"], "token_count": ordered["token_count"], "embedding_row": range(4), "chunk_text_sha256": ordered["chunk_text"].map(lambda x: hashlib.sha256(x.encode()).hexdigest())})
    np.save(d1_dir / "embeddings.npy", vectors)
    metadata.to_parquet(d1_dir / "metadata.parquet", index=False)
    d1_manifest = {"status": "completed", "run_id": "d1", "input": {"chunks_sha256": hashlib.sha256(c5_path.read_bytes()).hexdigest(), "manifest_sha256": hashlib.sha256(c5_manifest_path.read_bytes()).hexdigest()}, "outputs": {"embeddings": str(d1_dir / "embeddings.npy"), "embeddings_sha256": hashlib.sha256((d1_dir / "embeddings.npy").read_bytes()).hexdigest(), "metadata": str(d1_dir / "metadata.parquet"), "metadata_sha256": hashlib.sha256((d1_dir / "metadata.parquet").read_bytes()).hexdigest()}}
    d1_manifest_path.write_text(json.dumps(d1_manifest))
    return c5_path, c5_manifest_path, d1_manifest_path


def test_source_diversity_and_deterministic_statistics():
    frame = pd.DataFrame({"source": ["GitHub", "GitHub", "arXiv"], "document_id": ["a", "a", "b"]})
    result = source_diversity(frame)
    assert result["chunk_count"].tolist() == [2, 1]
    vectors = np.eye(4, dtype=np.float32)
    c5 = pd.DataFrame({"source": ["a", "a", "b", "b"]})
    first = embedding_statistics(c5, vectors, sample_size=3, seed=7)
    second = embedding_statistics(c5, vectors, sample_size=3, seed=7)
    assert first == second


def test_report_generation_and_duplicate_candidates(tmp_path):
    c5, c5_manifest, d1_manifest = _write_fixture(tmp_path)
    result = run_audit(c5_chunks_path=c5, c5_manifest_path=c5_manifest, d1_manifest_path=d1_manifest, reports_dir=tmp_path / "reports", expected_count=4, expected_dimension=4, sample_size=4, seed=19)
    assert result["integrity_passed"] is True
    assert result["duplicate_candidate_count"] >= 1
    assert all((tmp_path / "reports" / name).is_file() for name in ["d2_embedding_quality.md", "d2_source_diversity.csv", "d2_duplicate_candidates.csv", "d2_embedding_statistics.json"])
    duplicates = pd.read_csv(tmp_path / "reports" / "d2_duplicate_candidates.csv")
    assert "exact_duplicate_text" in duplicates["candidate_types"].to_string()
