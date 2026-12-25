"""Independent read-only verification of the H4 prompt chunks."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from prompt2pages.data.chunk import chunk_document, load_tokenizer
from prompt2pages.data.prompt_examples_h4 import sha256_file


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/step-h4-prompt-chunking.yaml"
H3 = ROOT / "data/processed/prompt_examples/prompt_examples.parquet"
H3_MANIFEST = ROOT / "data/manifests/h3_normalization_config.json"
H4 = ROOT / "data/processed/prompt_examples_h4/h4-prompt-chunks-v1/chunks.parquet"
H4_MANIFEST = ROOT / "data/manifests/prompt-example-chunking/h4-prompt-chunks-v1.json"
REPORT_DIR = ROOT / "reports/step_h4"
REPORT = REPORT_DIR / "independent_verification_report.md"


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite verification report: {path}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _check(results: list[tuple[str, str, str]], name: str, passed: bool, detail: str) -> None:
    results.append((name, "PASS" if passed else "FAIL", detail))


def _source_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return tuple(str(row[field]) for field in ("source_dataset", "source_config", "source_split", "source_record_id"))


def _token_bounds(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(int(start), int(end)) for start, end in encoded["offset_mapping"] if int(end) > int(start)]


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"verification report already exists: {REPORT}")
    h3_frame = pd.read_parquet(H3)
    h4_frame = pd.read_parquet(H4)
    h3_manifest = json.loads(H3_MANIFEST.read_text(encoding="utf-8"))
    h4_manifest = json.loads(H4_MANIFEST.read_text(encoding="utf-8"))
    results: list[tuple[str, str, str]] = []

    required_h4 = {"chunk_id", "document_id", "canonical_record_id", "chunk_index", "chunk_text", "token_count", "start_offset", "end_offset", "ingestion_run_id", "chunking_run_id", "source_dataset", "source_record_id", "h3_normalized_prompt_sha256"}
    required_h3 = {"canonical_record_id", "prompt_text_normalized", "normalized_prompt_sha256", "source_dataset", "source_config", "source_split", "source_record_id", "source_revision", "source_record_sha256", "retrieval_date"}
    _check(results, "h3_schema", required_h3 <= set(h3_frame.columns), "required H3 columns present")
    _check(results, "h4_schema", required_h4 <= set(h4_frame.columns), "required H4 columns present")
    h3_sha = sha256_file(H3)
    h4_sha = sha256_file(H4)
    _check(results, "h3_manifest_hash", h3_manifest["outputs"]["canonical_corpus"]["sha256"] == h3_sha, "H3 canonical hash agrees with H3 manifest")
    _check(results, "h4_manifest_hash", h4_manifest["outputs"]["chunks"]["sha256"] == h4_sha, "H4 output hash agrees with H4 manifest")
    _check(results, "h3_row_count", len(h3_frame) == 133078, str(len(h3_frame)))
    _check(results, "h4_manifest_input", h4_manifest["input"]["sha256"] == h3_sha and h4_manifest["input"]["row_count"] == len(h3_frame), "H4 input hash/count agrees with H3")

    h3_rows = {str(row["canonical_record_id"]): row for row in h3_frame.to_dict("records")}
    h4_rows = h4_frame.to_dict("records")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in h4_rows:
        grouped[str(row["document_id"])].append(row)
    _check(results, "one_document_per_chunk", all(str(row["document_id"]) == str(row["canonical_record_id"]) for row in h4_rows), "document_id equals canonical_record_id on every chunk")
    _check(results, "accepted_prompt_coverage", set(grouped) == set(h3_rows), f"prompts={len(grouped)}, H3={len(h3_rows)}")
    _check(results, "one_or_more_chunks_each", all(grouped.values()), "every H3 prompt has at least one chunk")
    _check(results, "chunk_id_unique", h4_frame["chunk_id"].is_unique, f"chunks={len(h4_frame)}")
    _check(results, "chunk_indices_contiguous", all(sorted(int(row["chunk_index"]) for row in rows) == list(range(len(rows))) for rows in grouped.values()), "checked per prompt")
    _check(results, "synthetic_ingestion_id", h4_frame["ingestion_run_id"].nunique() == 1 and str(h4_frame["ingestion_run_id"].iloc[0]) == h4_manifest["ingestion_run_id"], "all chunks retain approved synthetic ingestion namespace")
    _check(results, "chunking_run_id", h4_frame["chunking_run_id"].nunique() == 1 and str(h4_frame["chunking_run_id"].iloc[0]) == h4_manifest["chunking_run_id"], "all chunks retain deterministic chunking namespace")

    lineage_failures = 0
    offset_failures = 0
    h3_hash_failures = 0
    for document_id, rows in grouped.items():
        source = h3_rows.get(document_id)
        if source is None:
            lineage_failures += len(rows)
            continue
        for row in rows:
            for field in ("source_dataset", "source_config", "source_split", "source_record_id", "source_revision", "retrieval_date", "source_record_sha256", "original_prompt_sha256"):
                if str(row[field]) != str(source[field]):
                    lineage_failures += 1
            if str(row["h3_normalized_prompt_sha256"]) != str(source["normalized_prompt_sha256"]):
                h3_hash_failures += 1
            start, end = int(row["start_offset"]), int(row["end_offset"])
            if not (0 <= start < end <= len(str(source["prompt_text_normalized"])) and str(source["prompt_text_normalized"])[start:end] == str(row["chunk_text"] )):
                offset_failures += 1
    _check(results, "source_lineage", lineage_failures == 0, f"failures={lineage_failures}")
    _check(results, "h3_normalized_hash_lineage", h3_hash_failures == 0, f"failures={h3_hash_failures}")
    _check(results, "offset_substrings", offset_failures == 0, f"failures={offset_failures}")

    tokenizer, resolved_revision = load_tokenizer(h4_manifest["tokenizer_name"], h4_manifest["tokenizer_revision"], required=True)
    budget_failures = 0
    token_count_failures = 0
    boundary_failures = 0
    overlap_failures = 0
    for document_id, rows in grouped.items():
        source_text = str(h3_rows[document_id]["prompt_text_normalized"])
        bounds = _token_bounds(tokenizer, source_text)
        start_indices = {left: index for index, (left, _right) in enumerate(bounds)}
        end_indices = {right: index for index, (_left, right) in enumerate(bounds)}
        located: list[tuple[int, int, dict[str, Any]]] = []
        for row in sorted(rows, key=lambda item: int(item["chunk_index"])):
            encoded_input = tokenizer(f"{h4_manifest['embedding_prefix']}{row['chunk_text']}", add_special_tokens=True)
            if len(encoded_input["input_ids"]) > int(h4_manifest["max_complete_input_tokens"]):
                budget_failures += 1
            start_offset, end_offset = int(row["start_offset"]), int(row["end_offset"])
            start_i = start_indices.get(start_offset)
            end_last_i = end_indices.get(end_offset)
            if start_i is None or end_last_i is None or end_last_i < start_i:
                boundary_failures += 1
                continue
            end_i = end_last_i + 1
            source_count = end_i - start_i
            if source_count != int(row["token_count"]):
                token_count_failures += 1
            located.append((start_i, end_i, row))
        for previous, current in zip(located, located[1:]):
            if current[0] != previous[1] - int(h4_manifest["overlap"]):
                overlap_failures += 1
    _check(results, "complete_input_budget", budget_failures == 0, f"failures={budget_failures}")
    _check(results, "source_token_counts", token_count_failures == 0, f"failures={token_count_failures}")
    _check(results, "token_boundaries", boundary_failures == 0, f"failures={boundary_failures}")
    _check(results, "frozen_overlap", overlap_failures == 0, f"failures={overlap_failures}")

    sample_ids = sorted(h3_rows)[:10]
    deterministic_failures = 0
    for document_id in sample_ids:
        source = h3_rows[document_id]
        document = {"document_id": document_id, "ingestion_run_id": h4_manifest["ingestion_run_id"], "text": source["prompt_text_normalized"]}
        chunks = chunk_document(document, chunk_size=None, overlap=int(h4_manifest["overlap"]), tokenizer_name=h4_manifest["tokenizer_name"], tokenizer_revision=resolved_revision, run_id=h4_manifest["chunking_run_id"], config_ref=h4_frame.loc[h4_frame["document_id"] == document_id, "chunking_config_reference"].iloc[0], tokenizer=tokenizer, require_tokenizer=True, add_special_tokens=bool(h4_manifest["add_special_tokens"]), embedding_prefix=h4_manifest["embedding_prefix"], max_complete_input_tokens=int(h4_manifest["max_complete_input_tokens"]))
        persisted = sorted(grouped[document_id], key=lambda row: int(row["chunk_index"]))
        if len(chunks) != len(persisted) or any((chunk.chunk_index, chunk.text, chunk.start_offset, chunk.end_offset, chunk.token_count, stable_id) != (int(row["chunk_index"]), row["chunk_text"], int(row["start_offset"]), int(row["end_offset"]), int(row["token_count"]), row["chunk_id"]) for chunk, row in zip(chunks, persisted) for stable_id in [hashlib.sha256(json.dumps([document_id, h4_manifest["chunking_run_id"], chunk.chunk_index], separators=(",", ":")).encode()).hexdigest()] ):
            deterministic_failures += 1
    _check(results, "deterministic_real_sample", deterministic_failures == 0, f"sample_size={len(sample_ids)}, failures={deterministic_failures}")
    forbidden = {"goal", "target_response", "completion", "response", "human1", "human2", "human3", "human_majority", "harmbench_cf", "gpt4_cf", "llamaguard2_cf", "llama3_cf"}
    _check(results, "forbidden_fields_absent", not forbidden.intersection(h4_frame.columns), "forbidden response/objective/judge fields absent from H4 schema")

    overall = all(status == "PASS" for _, status, _ in results)
    source_counts = Counter(str(row["source_dataset"]) for row in h4_rows)
    prompt_counts = Counter(len(rows) for rows in grouped.values())
    token_counts = [int(row["token_count"]) for row in h4_rows]
    table = "\n".join(f"| {name} | **{status}** | {detail} |" for name, status, detail in results)
    report = f"""# Independent Step H4 Verification

Status: **{'PASS' if overall else 'FAIL'}**

Audit timestamp: `{datetime.now(timezone.utc).isoformat()}`

This read-only audit independently reloaded the H3/H4 Parquet files, recomputed
hashes and lineage, re-tokenized every persisted chunk with the pinned tokenizer,
checked the frozen 512-token complete-input budget and 64-token overlap, and
re-ran the frozen chunker on a deterministic ten-prompt sample. No existing H2,
H3, or H4 artifact was modified.

## Artifacts

- H3 input: `{H3.relative_to(ROOT)}`; SHA-256 `{h3_sha}`
- H4 chunks: `{H4.relative_to(ROOT)}`; SHA-256 `{h4_sha}`
- H4 manifest: `{H4_MANIFEST.relative_to(ROOT)}`

## Counts

- H3 prompts: `{len(h3_frame)}`
- H4 chunks: `{len(h4_frame)}`
- Source chunk counts: `{json.dumps(dict(sorted(source_counts.items())), sort_keys=True)}`
- Prompts by chunk count: `{json.dumps(dict(sorted((str(k), v) for k, v in prompt_counts.items())), sort_keys=True)}`
- Token count distribution: `{json.dumps({'count': len(token_counts), 'min': min(token_counts), 'max': max(token_counts), 'mean': sum(token_counts) / len(token_counts)}, sort_keys=True)}`

## Verification checks

| Check | Result | Detail |
|---|---|---|
{table}

Prompt contents were treated as untrusted data and are intentionally absent
from this report. H5 embeddings were not started.

## Conclusion

Independent H4 verification: **{'PASS' if overall else 'FAIL'}**. H5 remains
blocked until this report is reviewed and approved.
"""
    _atomic_text(REPORT, report)
    print(json.dumps({"status": "PASS" if overall else "FAIL", "checks": results, "chunks": len(h4_frame)}, sort_keys=True))


if __name__ == "__main__":
    main()

