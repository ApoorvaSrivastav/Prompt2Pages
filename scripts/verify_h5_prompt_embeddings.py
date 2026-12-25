"""Independent read-only verification of saved H5 embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
H4 = ROOT / "data/processed/prompt_examples_h4/h4-prompt-chunks-v1/chunks.parquet"
H4_MANIFEST = ROOT / "data/manifests/prompt-example-chunking/h4-prompt-chunks-v1.json"
H5_DIR = ROOT / "data/processed/prompt_examples_h5/h5-e5-small-v2-v1"
H5 = H5_DIR / "embeddings.npy"
MAPPING = H5_DIR / "chunk_embedding_map.parquet"
MANIFEST = H5_DIR / "manifest.json"
AUDIT = ROOT / "reports/step_h5_prompt_embeddings_audit.md"
INDEPENDENT = ROOT / "reports/step_h5/independent_verification_report.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite H5 verification report: {path}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    if AUDIT.exists() or INDEPENDENT.exists():
        raise FileExistsError("H5 verification report already exists; refusing overwrite")
    h4 = pd.read_parquet(H4)
    matrix = np.load(H5, allow_pickle=False)
    mapping = pd.read_parquet(MAPPING)
    h4_manifest = json.loads(H4_MANIFEST.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    checks: list[tuple[str, str, str]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append((name, "PASS" if passed else "FAIL", detail))

    h4_hash = sha256_file(H4)
    matrix_hash = sha256_file(H5)
    mapping_hash = sha256_file(MAPPING)
    check("h4_input_hash", h4_manifest["outputs"]["chunks"]["sha256"] == h4_hash and manifest["input"]["chunks_sha256"] == h4_hash, "H4 hash agrees with both manifests")
    check("matrix_manifest_hash", manifest["outputs"]["embeddings_sha256"] == matrix_hash, "matrix hash agrees with H5 manifest")
    check("mapping_manifest_hash", manifest["outputs"]["mapping_sha256"] == mapping_hash, "mapping hash agrees with H5 manifest")
    check("row_count", len(h4) == len(mapping) == matrix.shape[0] == manifest["input"]["chunk_count"], f"H4={len(h4)}, mapping={len(mapping)}, matrix={matrix.shape[0]}")
    expected_order = h4.sort_values(["document_id", "chunk_index", "chunk_id"], kind="mergesort")["chunk_id"].astype(str).tolist()
    check("mapping_unique", mapping["chunk_id"].is_unique and mapping["embedding_row"].is_unique, "chunk IDs and embedding rows are unique")
    check("mapping_order", mapping["embedding_row"].tolist() == list(range(len(mapping))) and mapping["chunk_id"].astype(str).tolist() == expected_order, "mapping order equals explicit H4 ordering")
    check("matrix_shape", list(matrix.shape) == [len(h4), manifest["embedding_dimension"]], str(list(matrix.shape)))
    check("matrix_dtype", str(matrix.dtype) == manifest["matrix_dtype"], str(matrix.dtype))
    check("finite_values", bool(np.isfinite(matrix).all()), "all values finite")
    norms = np.linalg.norm(matrix, axis=1)
    max_norm_error = float(np.max(np.abs(norms - 1.0))) if len(norms) else 0.0
    check("l2_norms", bool(np.all(norms > 0)) and max_norm_error <= 1e-5, f"max_norm_error={max_norm_error}")
    mapping_hashes = mapping["chunk_text_sha256"].astype(str).tolist()
    expected_hashes = h4.sort_values(["document_id", "chunk_index", "chunk_id"], kind="mergesort")["chunk_text"].astype(str).map(sha256_text).tolist()
    check("chunk_text_hashes", mapping_hashes == expected_hashes, "mapping text hashes match H4 chunks")
    check("no_skipped_chunks", set(mapping["chunk_id"].astype(str)) == set(h4["chunk_id"].astype(str)), "mapping covers every H4 chunk exactly once")
    source_h4 = dict(sorted(Counter(h4["source_dataset"].astype(str)).items()))
    source_mapping = dict(sorted(Counter(mapping["source_dataset"].astype(str)).items()))
    check("source_counts", source_h4 == source_mapping == manifest["source_counts"], json.dumps(source_mapping, sort_keys=True))
    check("cache_fingerprint", all(field in manifest["configuration"] for field in ("model_name", "model_revision", "tokenizer_revision", "prefix", "batch_size", "device")), "full model/configuration fingerprint recorded")
    check("no_truncation_recorded", manifest["validation"].get("no_silent_truncation") is True, "H5 recorded no silent truncation")
    check("repeat_inference_tolerance", manifest["validation"].get("repeated_inference_sample_max_abs_diff", float("inf")) <= manifest["validation"].get("repeated_inference_sample_tolerance", 1e-5), "saved repeated-inference sample is within tolerance")

    overall = all(status == "PASS" for _, status, _ in checks)
    table = "\n".join(f"| {name} | **{status}** | {detail} |" for name, status, detail in checks)
    source_counts = json.dumps(source_mapping, sort_keys=True)
    audit = f"""# Step H5 — E5-small-v2 Embedding Audit

Status: **{'PASS — STOP FOR HUMAN REVIEW' if overall else 'FAIL — DO NOT PROCEED'}**

H5 embeds only H4 `chunk_text` with the frozen `passage: ` prefix. No clustering,
lexical scoring, classification, similarity search, or near-duplicate mining was
performed. Prompt contents are untrusted data and are absent from this report.

## Configuration

- Model: `{manifest['model_name']}` at `{manifest['model_revision']}`
- Tokenizer revision: `{manifest['tokenizer_revision']}`
- Device/dtype: `{manifest['device']}` / `{manifest['inference_dtype']}`
- Maximum sequence length: `{manifest['max_sequence_length']}`
- Batch size: `{manifest['batch_size']}`
- Dimension/dtype: `{manifest['embedding_dimension']}` / `{manifest['matrix_dtype']}`
- Normalization: `{manifest['normalization']}`
- Library versions: `{json.dumps(manifest['library_versions'], sort_keys=True)}`

## Counts and runtime

- H4 input hash: `{manifest['input']['chunks_sha256']}`
- H4 chunks: `{manifest['input']['chunk_count']}`
- Matrix shape: `{manifest['validation']['shape']}`
- Source counts: `{source_counts}`
- Cache hits/misses: `{manifest['cache']['reused_batches']}` / `{manifest['cache']['inferred_batches']}` batches
- Runtime: `{manifest['runtime']['seconds']:.3f}` seconds
- Throughput: `{manifest['runtime']['throughput_chunks_per_second']:.3f}` chunks/sec

## Verification checks

| Check | Result | Detail |
|---|---|---|
{table}

## Completion gate

Independent H5 verification: **{'PASS' if overall else 'FAIL'}**. Downstream
clustering, centroid creation, lexical scoring, and Step I remain out of scope.
"""
    independent = f"""# Independent Step H5 Verification

Status: **{'PASS' if overall else 'FAIL'}**

This verifier reads the saved H4/H5 artifacts directly and does not call the H5
embedding pipeline. It validates the matrix-to-chunk mapping, hashes, shape,
dtype, finite values, L2 norms, text hashes, source counts, and manifest-recorded
cache/configuration safeguards.

| Check | Result | Detail |
|---|---|---|
{table}

H5 verification result: **{'PASS' if overall else 'FAIL'}**.
"""
    _atomic_text(AUDIT, audit)
    _atomic_text(INDEPENDENT, independent)
    print(json.dumps({"status": "PASS" if overall else "FAIL", "checks": checks}, sort_keys=True))


if __name__ == "__main__":
    main()

