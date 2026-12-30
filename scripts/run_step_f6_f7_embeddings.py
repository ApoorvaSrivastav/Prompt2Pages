"""Generate the 173 unrelated seed embeddings and consolidate all 550 rows.

F3 artifacts are read-only inputs. This runner reuses F3's model, tokenizer,
pooling, normalization, cache identity, and validation primitives, but writes
all F6/F7 outputs to a new versioned directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prompt2pages.data.step_f_embeddings import (  # noqa: E402
    EXPECTED_DIMENSION,
    EXPECTED_MODEL,
    EXPECTED_PREFIX,
    EXPECTED_REVISION,
    MAX_SEQUENCE_LENGTH,
    _atomic_json,
    _atomic_numpy,
    _atomic_parquet,
    _cache_identity,
    _encode_batch,
    _load_model,
    _read_cache,
    _validate_matrix,
    sha256_file,
    sha256_text,
)

EXPECTED_EXISTING_ROWS = 377
EXPECTED_UNRELATED_ROWS = 173
EXPECTED_TOTAL_ROWS = 550
EXPECTED_LABEL_COUNTS = {"teaches": 88, "discusses": 289, "unrelated": 173}
EXPECTED_EXISTING_EMBEDDING_HASH = "0de0f319afae23d64770161fed739e31b2b0037201753204a4a3ed89524a486d"
EXPECTED_EXISTING_INDEX_HASH = "c199a931c6eacf42d954094d31bf3f90d937bbbabdbe2fdb8407fee8a488a229"
EXPECTED_EXISTING_MANIFEST_HASH = "ac32e00758d2a42ece26dad6d5f34dde19498006fb96ea526fc0ec23a501da00"


class F6F7Error(ValueError):
    """Raised when the F6/F7 audit fails closed."""


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _config(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise F6F7Error("F6/F7 configuration is not a mapping")
    embedding = config.get("embedding", {})
    expected = {"model_name": EXPECTED_MODEL, "model_revision": EXPECTED_REVISION, "tokenizer_name": EXPECTED_MODEL, "tokenizer_revision": EXPECTED_REVISION, "prefix": EXPECTED_PREFIX, "max_sequence_length": MAX_SEQUENCE_LENGTH, "pooling": "attention_masked_mean", "normalize_embeddings": True, "output_dtype": "float32"}
    if any(embedding.get(key) != value for key, value in expected.items()):
        raise F6F7Error("F6/F7 embedding configuration differs from frozen F3 configuration")
    return config, hashlib.sha256(raw).hexdigest()


def load_authoritative_rows(chunks_path: Path, labels_path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    chunks = pd.read_parquet(chunks_path)
    labels = pd.read_csv(labels_path)
    required_chunks = {"chunk_id", "document_id", "source", "chunk_text"}
    if not required_chunks <= set(chunks.columns):
        raise F6F7Error(f"C5 chunks missing columns: {sorted(required_chunks - set(chunks.columns))}")
    if not {"chunk_id", "human_final_label"} <= set(labels.columns):
        raise F6F7Error("Step E master labels require chunk_id and human_final_label")
    if chunks.chunk_id.duplicated().any() or labels.chunk_id.duplicated().any():
        raise F6F7Error("C5 chunks or Step E labels contain duplicate chunk IDs")
    if len(labels) != EXPECTED_TOTAL_ROWS or labels.human_final_label.value_counts().to_dict() != EXPECTED_LABEL_COUNTS:
        raise F6F7Error(f"Unexpected Step E master distribution: {labels.human_final_label.value_counts().to_dict()}")
    joined = labels[["chunk_id", "human_final_label"]].merge(chunks, on="chunk_id", how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise F6F7Error("Step E labels contain chunk IDs missing from C5")
    if joined.chunk_text.isna().any() or joined.chunk_text.astype(str).eq("").any():
        raise F6F7Error("C5 contains missing or empty authoritative text")
    joined = joined.drop(columns="_merge").rename(columns={"human_final_label": "human_label"})
    joined["chunk_text_sha256"] = joined.chunk_text.astype(str).map(sha256_text)
    joined = joined.sort_values("chunk_id", kind="mergesort").reset_index(drop=True)
    return joined, {"chunks": sha256_file(chunks_path), "labels": sha256_file(labels_path)}


def validate_existing(existing_embeddings: np.ndarray, existing_index: pd.DataFrame, existing_manifest_path: Path) -> None:
    if sha256_file(existing_manifest_path) != EXPECTED_EXISTING_MANIFEST_HASH:
        raise F6F7Error("Frozen F3 manifest hash mismatch")
    if existing_embeddings.shape != (EXPECTED_EXISTING_ROWS, EXPECTED_DIMENSION) or existing_embeddings.dtype != np.float32:
        raise F6F7Error(f"Frozen F3 embeddings have unexpected shape/dtype: {existing_embeddings.shape}/{existing_embeddings.dtype}")
    if sha256_file(existing_manifest_path.parent / "seed_chunks_e5_small_v2.npy") != EXPECTED_EXISTING_EMBEDDING_HASH:
        raise F6F7Error("Frozen F3 embedding hash mismatch")
    if sha256_file(existing_manifest_path.parent / "seed_embedding_index.parquet") != EXPECTED_EXISTING_INDEX_HASH:
        raise F6F7Error("Frozen F3 index hash mismatch")
    if not np.isfinite(existing_embeddings).all() or existing_index.chunk_id.duplicated().any() or len(existing_index) != EXPECTED_EXISTING_ROWS:
        raise F6F7Error("Frozen F3 embeddings/index failed integrity checks")
    if existing_index.vector_row.tolist() != list(range(EXPECTED_EXISTING_ROWS)):
        raise F6F7Error("Frozen F3 vector rows are not contiguous")
    _validate_matrix(existing_embeddings, EXPECTED_EXISTING_ROWS)


def select_unrelated(rows: pd.DataFrame, existing_index: pd.DataFrame) -> pd.DataFrame:
    existing_ids = set(existing_index.chunk_id)
    unrelated = rows[rows.human_label.eq("unrelated")].copy()
    if len(unrelated) != EXPECTED_UNRELATED_ROWS:
        raise F6F7Error(f"Expected {EXPECTED_UNRELATED_ROWS} unrelated rows, found {len(unrelated)}")
    if existing_ids & set(unrelated.chunk_id):
        raise F6F7Error("Unrelated selection overlaps frozen F3 IDs")
    return unrelated.reset_index(drop=True)


def embed_unrelated(rows: pd.DataFrame, config: dict[str, Any], config_hash: str, output_dir: Path, model_factory: Callable[[str, str, str], tuple[Any, Any, str]] = _load_model) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    batch_size = int(config["batch_size"])
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrices: list[np.ndarray] = []
    indexes: list[pd.DataFrame] = []
    cache_hits = 0
    generated_batches = 0
    model = tokenizer = None
    device = config.get("device", "auto")
    for batch_number, start in enumerate(range(0, len(rows), batch_size)):
        batch = rows.iloc[start:start + batch_size].reset_index(drop=True)
        identity = _cache_identity(batch, config_hash, EXPECTED_REVISION, EXPECTED_REVISION)
        array_path, metadata_path, identity_path = (cache_dir / f"batch-{batch_number:05d}.npy", cache_dir / f"batch-{batch_number:05d}.parquet", cache_dir / f"batch-{batch_number:05d}.json")
        cached = _read_cache(array_path, metadata_path, identity_path, identity, len(batch))
        if cached is not None:
            matrix, index = cached; cache_hits += 1
        else:
            if model is None or tokenizer is None:
                tokenizer, model, device = model_factory(EXPECTED_MODEL, EXPECTED_REVISION, device)
            matrix, token_counts, truncated = _encode_batch(tokenizer, model, batch.chunk_text.tolist(), device)
            index = batch.drop(columns="chunk_text").copy()
            index["token_count"], index["was_truncated"] = token_counts, truncated
            _validate_matrix(matrix, len(batch))
            _atomic_numpy(array_path, matrix)
            _atomic_parquet(metadata_path, index)
            _atomic_json(identity_path, {"identity": identity, "rows": len(batch), "array_sha256": sha256_file(array_path), "metadata_sha256": sha256_file(metadata_path)})
            generated_batches += 1
        matrices.append(matrix.astype(np.float32, copy=False)); indexes.append(index)
    matrix = np.concatenate(matrices, axis=0)
    index = pd.concat(indexes, ignore_index=True)
    index["vector_row"] = np.arange(len(index), dtype=np.int64)
    index["model_name"], index["model_revision"] = EXPECTED_MODEL, EXPECTED_REVISION
    index["tokenizer_revision"], index["pooling"], index["normalized"] = EXPECTED_REVISION, "attention_masked_mean", True
    _validate_matrix(matrix, EXPECTED_UNRELATED_ROWS)
    return matrix, index, {"cache_hits": cache_hits, "generated_batches": generated_batches, "device": device}


def consolidate(existing_embeddings: np.ndarray, existing_index: pd.DataFrame, unrelated_embeddings: np.ndarray, unrelated_index: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    if set(existing_index.chunk_id) & set(unrelated_index.chunk_id):
        raise F6F7Error("Existing and unrelated indexes overlap")
    matrix = np.concatenate([existing_embeddings, unrelated_embeddings], axis=0).astype(np.float32, copy=False)
    combined = pd.concat([existing_index.copy(), unrelated_index.copy()], ignore_index=True)
    combined["vector_row"] = np.arange(len(combined), dtype=np.int64)
    if len(combined) != EXPECTED_TOTAL_ROWS or combined.chunk_id.nunique() != EXPECTED_TOTAL_ROWS:
        raise F6F7Error("Consolidated index does not contain exactly 550 unique rows")
    if combined.human_label.value_counts().to_dict() != EXPECTED_LABEL_COUNTS:
        raise F6F7Error(f"Unexpected consolidated class counts: {combined.human_label.value_counts().to_dict()}")
    _validate_matrix(matrix, EXPECTED_TOTAL_ROWS)
    return matrix, combined


def run(root: Path) -> dict[str, Any]:
    config_path = root / "configs/step_f6_f7_embeddings.yaml"
    config, config_hash = _config(config_path)
    chunks_path, labels_path = _resolve(root, config["inputs"]["chunks"]), _resolve(root, config["inputs"]["labels"])
    existing_embeddings_path = _resolve(root, config["inputs"]["existing_embeddings"])
    existing_index_path, existing_manifest_path = _resolve(root, config["inputs"]["existing_index"]), _resolve(root, config["inputs"]["existing_manifest"])
    rows, input_hashes = load_authoritative_rows(chunks_path, labels_path)
    existing_embeddings, existing_index = np.load(existing_embeddings_path, allow_pickle=False), pd.read_parquet(existing_index_path)
    validate_existing(existing_embeddings, existing_index, existing_manifest_path)
    unrelated = select_unrelated(rows, existing_index)
    out = _resolve(root, config["outputs"]["directory"]); out.mkdir(parents=True, exist_ok=True)
    unrelated_embeddings, unrelated_index, generation = embed_unrelated(unrelated, config, config_hash, out)
    consolidated_embeddings, consolidated_index = consolidate(existing_embeddings, existing_index, unrelated_embeddings, unrelated_index)
    unrelated_embeddings_path, unrelated_index_path = _resolve(root, config["outputs"]["unrelated_embeddings"]), _resolve(root, config["outputs"]["unrelated_index"])
    consolidated_embeddings_path, consolidated_index_path = _resolve(root, config["outputs"]["consolidated_embeddings"]), _resolve(root, config["outputs"]["consolidated_index"])
    _atomic_numpy(unrelated_embeddings_path, unrelated_embeddings); _atomic_parquet(unrelated_index_path, unrelated_index)
    _atomic_numpy(consolidated_embeddings_path, consolidated_embeddings); _atomic_parquet(consolidated_index_path, consolidated_index)
    validation = {"status": "PASS", "rows": EXPECTED_TOTAL_ROWS, "unrelated_rows": EXPECTED_UNRELATED_ROWS, "label_counts": consolidated_index.human_label.value_counts().sort_index().astype(int).to_dict(), "matrix": _validate_matrix(consolidated_embeddings, EXPECTED_TOTAL_ROWS), "unique_chunk_ids": int(consolidated_index.chunk_id.nunique()), "existing_vectors_unchanged": bool(np.array_equal(consolidated_embeddings[:EXPECTED_EXISTING_ROWS], existing_embeddings)), "input_hashes": input_hashes, "existing_hashes": {"embeddings": sha256_file(existing_embeddings_path), "index": sha256_file(existing_index_path), "manifest": sha256_file(existing_manifest_path)}, "configuration_sha256": config_hash, "embedding_configuration": config["embedding"], "generation": generation}
    timestamp = datetime.now(UTC).isoformat()
    run_metadata = {"step": "F6-F7", "status": "completed", "created_at": timestamp, "python_version": platform.python_version(), "numpy_version": importlib.metadata.version("numpy"), "torch_version": importlib.metadata.version("torch"), "transformers_version": importlib.metadata.version("transformers"), "seed": config["reproducibility"]["seed"], "batch_size": config["batch_size"], "device": generation["device"], "model_name": EXPECTED_MODEL, "model_revision": EXPECTED_REVISION, "tokenizer_revision": EXPECTED_REVISION, "prefix": EXPECTED_PREFIX, "max_sequence_length": MAX_SEQUENCE_LENGTH, "pooling": "attention_masked_mean", "normalization": "L2", "output_dtype": "float32", "unrelated_ids": unrelated.chunk_id.tolist(), "unrelated_text_hashes": dict(zip(unrelated.chunk_id, unrelated.chunk_text_sha256))}
    run_metadata_path = _resolve(root, config["outputs"]["run_metadata"]); manifest_path = _resolve(root, config["outputs"]["manifest"]); report_path = _resolve(root, config["outputs"]["validation_report"])
    _atomic_json(run_metadata_path, run_metadata)
    manifest = {"step": "F6-F7", "status": "completed", "completion_status": "PASS", "created_at": timestamp, "configuration_sha256": config_hash, "input_hashes": input_hashes, "frozen_f3_hashes": validation["existing_hashes"], "records": EXPECTED_TOTAL_ROWS, "label_distribution": validation["label_counts"], "matrix": validation["matrix"], "existing_vectors_unchanged": True, "outputs": {"unrelated_embeddings": str(unrelated_embeddings_path), "unrelated_index": str(unrelated_index_path), "consolidated_embeddings": str(consolidated_embeddings_path), "consolidated_index": str(consolidated_index_path), "run_metadata": str(run_metadata_path), "manifest": str(manifest_path), "validation_report": str(report_path)}}
    for key, path in [("unrelated_embeddings", unrelated_embeddings_path), ("unrelated_index", unrelated_index_path), ("consolidated_embeddings", consolidated_embeddings_path), ("consolidated_index", consolidated_index_path), ("run_metadata", run_metadata_path)]: manifest.setdefault("output_sha256", {})[key] = sha256_file(path)
    _atomic_json(manifest_path, manifest)
    report = ["# Step F6–F7 — Complete Seed Embeddings", "", "**Status: PASS**", "", "## Audit", "", f"- Labels: `{len(rows)}` authoritative Step E rows; C5 join: exact one-to-one by `chunk_id`.", f"- Unrelated embeddings generated/reused: `{EXPECTED_UNRELATED_ROWS}`; existing F3 vectors regenerated: `0`.", f"- Consolidated matrix: `{validation['matrix']['shape']}`, dtype `{validation['matrix']['dtype']}`, max L2 norm error `{validation['matrix']['max_norm_error']:.3e}`.", f"- Unique chunk IDs: `{validation['unique_chunk_ids']}`; existing 377 vectors unchanged: `{validation['existing_vectors_unchanged']}`.", "", "| Label | Count |", "|---|---:|"] + [f"| {label} | {count} |" for label, count in sorted(validation["label_counts"].items())] + ["", "## Outputs", "", f"- Unrelated matrix: `{unrelated_embeddings_path.relative_to(root)}`", f"- Unrelated index: `{unrelated_index_path.relative_to(root)}`", f"- Consolidated matrix: `{consolidated_embeddings_path.relative_to(root)}`", f"- Consolidated index: `{consolidated_index_path.relative_to(root)}`", f"- Manifest: `{manifest_path.relative_to(root)}`", "", "## Warnings", "", "- Existing F3 artifacts were validated against their frozen hashes and left unchanged.", "- The referenced I3 cluster summary CSV was not used or modified; clustering remains Step G scope."]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest["output_sha256"]["validation_report"] = sha256_file(report_path); _atomic_json(manifest_path, manifest)
    return {"manifest": manifest_path, "report": report_path, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--root", type=Path, default=Path.cwd()); args = parser.parse_args(); result = run(args.root.resolve()); print(json.dumps({"status": result["validation"]["status"], "manifest": str(result["manifest"]), "report": str(result["report"]), "label_counts": result["validation"]["label_counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
