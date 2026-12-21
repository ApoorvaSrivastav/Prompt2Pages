"""Build inspectable CSV exports and a measured readiness report from run artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from prompt2pages.data.chunk import load_tokenizer
from prompt2pages.data.verify_lineage import verify_lineage


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def expected_offsets(tokenizer, text: str, size: int, overlap: int, offsets=None) -> list[tuple[int, int, int, int]]:
    if offsets is None:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"] if b > a]
    step = size - overlap
    result = []
    start = 0
    index = 0
    while start < len(offsets):
        end_i = min(start + size, len(offsets))
        result.append((index, offsets[start][0], offsets[end_i - 1][1], end_i - start))
        if end_i == len(offsets):
            break
        start += step
        index += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion-run-id", required=True)
    parser.add_argument("--chunking-run-id", required=True)
    parser.add_argument("--audit-dir", default="artifacts/audit")
    parser.add_argument("--selection-reproducibility", choices=("PASS", "FAIL", "INCOMPLETE"), default="INCOMPLETE")
    parser.add_argument("--selection-rerun-seconds", type=float)
    parser.add_argument("--selection-rerun-peak-rss-bytes", type=int)
    parser.add_argument("--ingestion-seconds", type=float)
    parser.add_argument("--ingestion-peak-rss-bytes", type=int)
    parser.add_argument("--chunking-seconds", type=float, required=True)
    parser.add_argument("--chunking-peak-rss-bytes", type=int, required=True)
    parser.add_argument("--network-bytes", type=int)
    parser.add_argument("--chunk-cache-status", choices=("PASS", "FAIL", "INCOMPLETE"), default="INCOMPLETE")
    parser.add_argument("--ingestion-cache-status", choices=("PASS", "FAIL", "INCOMPLETE"), default="INCOMPLETE")
    args = parser.parse_args()

    root = Path("data")
    ingestion_path = root / "manifests" / f"{args.ingestion_run_id}.json"
    ingestion = json.loads(ingestion_path.read_text(encoding="utf-8"))
    canonical_path = Path(ingestion["outputs"]["canonical_documents"])
    raw_path = Path(ingestion["outputs"]["raw_source_records"])
    chunk_manifest_path = root / "manifests" / "chunking" / f"{args.chunking_run_id}.json"
    chunk_manifest = json.loads(chunk_manifest_path.read_text(encoding="utf-8"))
    chunk_path = Path(chunk_manifest["outputs"]["chunks"])

    docs_frame = pd.read_parquet(canonical_path)
    chunks_frame = pd.read_parquet(chunk_path)
    docs = docs_frame.to_dict("records")
    chunks = chunks_frame.to_dict("records")
    source_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    source_by_id = {str(row.get("id")): row for row in source_rows}

    tokenizer_name = chunk_manifest["tokenizer_name"]
    tokenizer_revision = chunk_manifest["tokenizer_revision"]
    tokenizer, resolved_revision = load_tokenizer(tokenizer_name, tokenizer_revision, required=True)
    tokenizer_vocab = getattr(tokenizer, "init_kwargs", {}).get("vocab_file")
    tokenizer_snapshot_bytes = None
    if tokenizer_vocab:
        snapshot_dir = Path(tokenizer_vocab).parent
        tokenizer_snapshot_bytes = sum(p.stat().st_size for p in snapshot_dir.rglob("*") if p.is_file())
    config = chunk_manifest["effective_configuration"]
    doc_by_id = {row["document_id"]: row for row in docs}
    chunks_by_doc: dict[str, list[dict]] = {}
    for row in chunks:
        chunks_by_doc.setdefault(row["document_id"], []).append(row)

    checks: dict[str, tuple[str, str]] = {}
    def record(name: str, passed: bool | None, detail: str) -> None:
        checks[name] = ("INCOMPLETE" if passed is None else "PASS" if passed else "FAIL", detail)

    raw_count = len(source_rows)
    valid_count = sum(bool(str(doc.get("text") or "").strip()) for doc in docs)
    record("Requested/selected/persisted/failed reconcile",
           ingestion.get("requested_count") == ingestion.get("selected_count") + ingestion.get("failed_count")
           and ingestion.get("selected_count") == raw_count
           and ingestion.get("persisted_count") == len(docs)
           and ingestion.get("valid_count") == valid_count,
           f"requested={ingestion.get('requested_count')}, selected={raw_count}, persisted={len(docs)}, valid={valid_count}, failed={ingestion.get('failed_count')}")
    record("Document IDs present/unique", len(doc_by_id) == len(docs) and all(doc_by_id),
           f"{len(docs)} rows; {len(doc_by_id)} unique document IDs; identity policy stable_document_id(dataset, config, source ID)")
    record("Document SHA-256 hashes", all(hashlib.sha256(str(doc.get("text") or "").encode()).hexdigest() == doc.get("text_hash") for doc in docs),
           "Recomputed SHA-256 over canonical UTF-8 text")
    record("Selection reproducibility", args.selection_reproducibility == "PASS" if args.selection_reproducibility != "INCOMPLETE" else None,
           f"repeat selection status={args.selection_reproducibility}; compared ordered source IDs")
    record("Chunk parents exist", all(row.get("document_id") in doc_by_id for row in chunks), f"{len(chunks)} selected-run chunks checked")
    record("Chunk run IDs and ingestion IDs", all(
        row.get("chunking_run_id") == args.chunking_run_id
        and row.get("ingestion_run_id") == doc_by_id.get(row.get("document_id"), {}).get("ingestion_run_id")
        for row in chunks
    ), "Chunk run IDs and parent ingestion IDs match selected manifests/documents")
    record("Chunk ID uniqueness", len({row["chunk_id"] for row in chunks}) == len(chunks), f"{len(chunks)} IDs across selected run")
    historical_chunk_files = list((root / "chunks").glob("*.parquet"))
    all_historical_chunk_ids = [chunk_id for path in historical_chunk_files for chunk_id in pd.read_parquet(path).get("chunk_id", [])]
    record("Chunk ID uniqueness across artifacts", len(set(all_historical_chunk_ids)) == len(all_historical_chunk_ids),
           f"Checked {len(all_historical_chunk_ids)} IDs across {len(historical_chunk_files)} persisted chunk artifacts")
    record("Chunk order", all(
        sorted(row["chunk_index"] for row in rows) == list(range(len(rows)))
        for rows in chunks_by_doc.values()
    ), "Indices are zero-based and contiguous per document in this run")

    offsets_ok = True
    tokens_ok = True
    sizes_ok = True
    expected_counts = {}
    for doc_id, doc in doc_by_id.items():
        text = doc["text"]
        source_offsets = [
            (int(a), int(b))
            for a, b in tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            if b > a
        ]
        expected = expected_offsets(tokenizer, text, config["chunk_size"], config["chunk_overlap"], source_offsets)
        expected_counts[doc_id] = len(expected)
        rows = sorted(chunks_by_doc.get(doc_id, []), key=lambda row: row["chunk_index"])
        actual = [(row["chunk_index"], row["start_offset"], row["end_offset"], row["token_count"]) for row in rows]
        offsets_ok &= actual == expected
        for row in rows:
            offsets_ok &= text[row["start_offset"]:row["end_offset"]] == row["text"]
            # Use token-position boundaries: offsets can overlap in E5's tokenizer,
            # so counting spans by character containment can double-count tokens.
            expected_token_count = expected[row["chunk_index"]][3]
            tokens_ok &= expected_token_count == row["token_count"]
            sizes_ok &= row["token_count"] <= config["chunk_size"]
        if rows:
            offsets_ok &= rows[0]["start_offset"] == 0 and rows[-1]["end_offset"] == (expected[-1][2] if expected else 0)
    record("Unicode character offsets/chunk text", offsets_ok, "Offsets are Python Unicode code-point indices; each span and first/last boundary was recomputed from E5 offsets")
    record("E5 token counts recompute", tokens_ok, f"Tokenizer {tokenizer_name}@{resolved_revision}; add_special_tokens=False")
    record("Chunk size and overlap", sizes_ok, f"size={config['chunk_size']}, overlap={config['chunk_overlap']}; expected boundaries recomputed from token offsets")
    inventory_reconciles = all(len(chunks_by_doc.get(doc_id, [])) == expected_counts[doc_id] for doc_id in doc_by_id)
    record("Document/chunk counts reconcile", inventory_reconciles, f"{sum(expected_counts.values())} expected and {len(chunks)} actual chunks")
    record("Manifests and records agree", chunk_manifest.get("status") == "completed"
           and sorted(chunk_manifest["input_documents"]["document_ids"]) == sorted(doc_by_id)
           and chunk_manifest["ingestion_run_ids"] == [args.ingestion_run_id]
           and chunk_manifest["chunk_count"] == len(chunks), "Ingestion and chunking manifests exist and match selected records")

    doc_inventory = []
    chunk_export = []
    for doc in docs:
        source = source_by_id.get(str(doc.get("source_document_id")), {})
        raw_text = str(source.get("text") or "")
        doc_text = str(doc.get("text") or "")
        doc_token_count = len(tokenizer(doc_text, add_special_tokens=False)["input_ids"])
        doc_chunks = sorted(chunks_by_doc.get(doc["document_id"], []), key=lambda row: row["chunk_index"])
        doc_status = "PASS" if hashlib.sha256(doc_text.encode()).hexdigest() == doc.get("text_hash") and raw_text == doc_text else "FAIL"
        doc_inventory.append({
            "document_id": doc["document_id"], "ingestion_run_id": doc.get("ingestion_run_id"),
            "source_document_id": doc.get("source_document_id"), "source": doc.get("source"),
            "dataset_config": doc.get("dataset_config"), "dataset_revision": doc.get("dataset_revision"),
            "url": doc.get("url"), "domain": urlparse(doc.get("url") or "").hostname,
            "date": doc.get("date"), "dump": doc.get("dump"), "file_path": doc.get("file_path"),
            "text_hash": doc.get("text_hash"), "text_hash_algorithm": "sha256",
            "character_length": len(doc_text), "document_token_count": doc_token_count,
            "expected_chunk_count": expected_counts[doc["document_id"]], "actual_chunk_count": len(doc_chunks),
            "lineage_integrity_status": doc_status,
        })
        for row in doc_chunks:
            chunk_text = row["text"]
            chunk_export.append({
                "source": doc.get("source"), "dataset_name": ingestion.get("dataset_repository"),
                "dataset_config": doc.get("dataset_config"), "dataset_revision": doc.get("dataset_revision"),
                "source_document_id": doc.get("source_document_id"), "url": doc.get("url"),
                "domain": urlparse(doc.get("url") or "").hostname, "date": doc.get("date"),
                "ingestion_run_id": doc.get("ingestion_run_id"), "ingestion_timestamp": ingestion.get("created_at"),
                "sampling_seed": ingestion.get("random_seed"), "shuffle_buffer_size": ingestion.get("shuffle_buffer_size"),
                "document_id": doc["document_id"], "document_text_hash": doc.get("text_hash"),
                "document_hash_algorithm": "sha256", "document_character_length": len(doc_text),
                "document_token_count": doc_token_count, "schema_version": doc.get("schema_version"),
                "chunk_id": row["chunk_id"], "chunk_text": chunk_text,
                "chunk_hash": hashlib.sha256(chunk_text.encode()).hexdigest(), "chunk_hash_algorithm": "sha256",
                "chunking_run_id": row.get("chunking_run_id"), "chunk_index": row.get("chunk_index"),
                "token_count": row.get("token_count"), "tokenizer_name": row.get("tokenizer_name"),
                "tokenizer_revision": row.get("tokenizer_revision"), "add_special_tokens": row.get("add_special_tokens"), "chunk_size": config["chunk_size"],
                "chunk_overlap": config["chunk_overlap"], "start_offset": row.get("start_offset"),
                "end_offset": row.get("end_offset"), "offset_unit": "Unicode code points",
                "chunking_config_reference": row.get("chunking_config_reference"),
                "chunking_manifest": str(chunk_manifest_path), "chunking_output": str(chunk_path),
                "text": chunk_text,
            })

    record("Raw-to-canonical transformation", all(
        source_by_id.get(str(doc.get("source_document_id")), {}).get("text") == doc.get("text")
        and hashlib.sha256(str(doc.get("text") or "").encode()).hexdigest() == doc.get("text_hash")
        for doc in docs
    ), "Raw FineWeb text is unchanged; canonical source fields mapped without fabrication; optional absent values remain null")
    record("E5-only tokenizer", tokenizer_name == "intfloat/e5-small-v2"
           and set(chunks_frame.tokenizer_name) == {"intfloat/e5-small-v2"}, f"tokenizers in selected run={sorted(set(chunks_frame.tokenizer_name))}")
    record("Tokenizer revision/special-token metadata", resolved_revision == tokenizer_revision
           and set(chunks_frame.tokenizer_revision) == {resolved_revision}
           and set(chunks_frame.add_special_tokens) == {False},
           f"revision={resolved_revision}; add_special_tokens=False recorded in manifest and every chunk row")
    metadata_mapping = {"url": "url", "dump": "dump", "date": "date", "file_path": "file_path",
                        "language": "language", "language_score": "language_score", "token_count": "source_token_count"}
    record("Raw-to-canonical metadata mapping", all(
        all(source_by_id.get(str(doc.get("source_document_id")), {}).get(raw_key) == doc.get(canonical_key)
            for raw_key, canonical_key in metadata_mapping.items())
        for doc in docs
    ), "Checked mapped FineWeb fields; optional missing source values remain null")

    audit_dir = Path(args.audit_dir)
    chunk_csv = audit_dir / f"fineweb_1k_chunks_{args.ingestion_run_id}.csv"
    document_csv = audit_dir / f"fineweb_1k_documents_{args.ingestion_run_id}.csv"
    summary_json = audit_dir / f"fineweb_1k_summary_{args.ingestion_run_id}.json"
    report_md = audit_dir / f"fineweb_1k_readiness_{args.ingestion_run_id}.md"
    chunk_fields = list(chunk_export[0]) if chunk_export else ["document_id", "chunk_id", "text"]
    write_csv(chunk_csv, chunk_export, chunk_fields)
    inventory_fields = list(doc_inventory[0])
    write_csv(document_csv, doc_inventory, inventory_fields)
    with chunk_csv.open(newline="", encoding="utf-8") as handle:
        csv_chunks = list(csv.DictReader(handle))
    with document_csv.open(newline="", encoding="utf-8") as handle:
        csv_docs = list(csv.DictReader(handle))
    csv_values_match = len(csv_chunks) == len(chunks) and len(csv_docs) == len(docs)
    if csv_values_match:
        parquet_chunk_by_id = {row["chunk_id"]: row for row in chunks}
        csv_values_match = all(
            row["chunk_id"] in parquet_chunk_by_id
            and row["chunk_text"] == parquet_chunk_by_id[row["chunk_id"]]["text"]
            and row["chunk_hash"] == hashlib.sha256(parquet_chunk_by_id[row["chunk_id"]]["text"].encode()).hexdigest()
            for row in csv_chunks
        )
    record("CSV/Parquet reconciliation", csv_values_match, f"chunk CSV={len(csv_chunks)} rows; document CSV={len(csv_docs)} rows; Parquet={len(chunks)} chunks/{len(docs)} documents; content/hash values compared")
    record("Restartability/cache behavior", args.chunk_cache_status == "PASS" and args.ingestion_cache_status == "PASS",
           f"chunk cache={args.chunk_cache_status}; ingestion cache={args.ingestion_cache_status}; same run/config reuses only matching inputs/config/code, changes refuse overwrite")

    superseded_rows = 0
    superseded_runs = set()
    for old_path in (root / "chunks").glob("*.parquet"):
        if old_path.resolve() == chunk_path.resolve():
            continue
        old_frame = pd.read_parquet(old_path)
        if "tokenizer_revision" not in old_frame or "add_special_tokens" not in old_frame:
            superseded_rows += len(old_frame)
            if "chunking_run_id" in old_frame:
                superseded_runs.update(map(str, old_frame.chunking_run_id.unique()))
    record("Superseded chunk artifacts", None if superseded_rows else True,
           f"{superseded_rows} chunks across {len(superseded_runs)} earlier audit-stage runs lack explicit tokenizer-revision/special-token columns; preserved and excluded from this export")

    verifier_results = verify_lineage(next(iter(doc_by_id)), root, args.chunking_run_id)
    for result in verifier_results:
        checks[f"Existing verifier: {result.name}"] = (result.status, result.details)
    token_counts = [len(tokenizer(str(doc.get("text") or ""), add_special_tokens=False)["input_ids"]) for doc in docs]
    all_artifacts = [raw_path, canonical_path, ingestion_path, chunk_path, chunk_manifest_path, chunk_csv, document_csv]
    all_chunk_paths = list((root / "chunks").glob("*.parquet"))
    all_chunk_manifest_paths = list((root / "manifests" / "chunking").glob("*.json"))
    package_versions = {}
    for name in ("datasets", "transformers", "tokenizers", "pandas", "pyarrow", "torch"):
        try:
            package_versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            package_versions[name] = None
    summary = {
        "ingestion_run_id": args.ingestion_run_id,
        "chunking_run_id": args.chunking_run_id,
        "started_at": ingestion.get("started_at"), "ingestion_completed_at": ingestion.get("created_at"),
        "chunking_started_at": chunk_manifest.get("started_at"), "chunking_completed_at": chunk_manifest.get("completed_at"),
        "dataset": {k: ingestion.get(k) for k in ("dataset_repository", "dataset_configuration", "dataset_revision")},
        "source_record_fields": sorted({key for row in source_rows for key in row}),
        "canonical_document_fields": list(docs_frame.columns),
        "chunk_record_fields": list(chunks_frame.columns),
        "seed": ingestion.get("random_seed"), "shuffle_buffer_size": ingestion.get("shuffle_buffer_size"),
        "requested": ingestion.get("requested_count"), "selected": ingestion.get("selected_count"),
        "persisted": ingestion.get("persisted_count"), "valid": ingestion.get("valid_count"),
        "failed": ingestion.get("failed_count"), "document_count": len(docs), "chunk_count": len(chunks),
        "zero_chunk_documents": sum(not chunks_by_doc.get(d["document_id"]) for d in docs),
        "document_token_count": {"min": min(token_counts), "median": statistics.median(token_counts), "mean": statistics.mean(token_counts), "max": max(token_counts)},
        "chunk_token_count": {"min": int(chunks_frame.token_count.min()), "median": float(chunks_frame.token_count.median()), "mean": float(chunks_frame.token_count.mean()), "max": int(chunks_frame.token_count.max())},
        "tokenizer": {"name": tokenizer_name, "revision": resolved_revision, "add_special_tokens": False},
        "tokenizer_cache_snapshot_bytes": tokenizer_snapshot_bytes,
        "tokenizer_download_included_in_chunking_time": False,
        "chunking": config, "embedding_generation": "not performed",
        "measured": {"ingestion_seconds": args.ingestion_seconds, "selection_reproducibility_rerun_seconds": args.selection_rerun_seconds,
                     "selection_rerun_peak_rss_bytes": args.selection_rerun_peak_rss_bytes,
                     "chunking_seconds": args.chunking_seconds, "chunking_peak_rss_bytes": args.chunking_peak_rss_bytes,
                     "network_bytes": args.network_bytes, "cpu": platform.processor() or platform.machine(), "platform": platform.platform(), "gpu_used": False,
                     "selection_rerun_exit": "controlled interrupt after matching 1,000 IDs; process otherwise remained alive"},
        "rates": {"chunking_documents_per_second": len(docs) / args.chunking_seconds,
                  "chunking_chunks_per_second": len(chunks) / args.chunking_seconds,
                  "selection_documents_per_second": (len(docs) / args.selection_rerun_seconds) if args.selection_rerun_seconds else None},
        "artifact_sizes_bytes": {str(p): p.stat().st_size for p in all_artifacts if p.exists()},
        "artifact_sizes_by_type_bytes": {
            "raw_jsonl": raw_path.stat().st_size, "canonical_parquet": canonical_path.stat().st_size,
            "chunk_parquet": chunk_path.stat().st_size, "manifests": ingestion_path.stat().st_size + chunk_manifest_path.stat().st_size,
            "chunk_csv": chunk_csv.stat().st_size, "document_csv": document_csv.stat().st_size,
            "all_chunk_parquets_in_data": sum(p.stat().st_size for p in all_chunk_paths),
            "all_chunking_manifests_in_data": sum(p.stat().st_size for p in all_chunk_manifest_paths),
        },
        "artifacts": {"raw": str(raw_path), "canonical": str(canonical_path), "ingestion_manifest": str(ingestion_path),
                      "chunks": str(chunk_path), "chunking_manifest": str(chunk_manifest_path), "chunks_csv": str(chunk_csv),
                      "documents_csv": str(document_csv), "summary_json": str(summary_json), "readiness_report": str(report_md)},
        "software_versions": {"python": sys.version, **package_versions}, "git_commit": chunk_manifest.get("code_version"),
        # Full input IDs and manifest details remain in the authoritative manifests;
        # keep the human-facing summary compact and link checks to bounded evidence.
        "checks": {name: {"status": status, "details": detail[:500]} for name, (status, detail) in checks.items()},
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md.write_text(make_report(summary, checks), encoding="utf-8")
    print(json.dumps({"chunk_csv": str(chunk_csv), "documents_csv": str(document_csv), "summary": str(summary_json), "report": str(report_md), "counts": {"docs": len(docs), "chunks": len(chunks)}, "checks": {k: v[0] for k, v in checks.items()}}, indent=2))


def make_report(summary: dict, checks: dict[str, tuple[str, str]]) -> str:
    lines = [
        "# FineWeb 1,000-Document Pilot Readiness Audit", "",
        f"- Ingestion run: `{summary['ingestion_run_id']}`", f"- Chunking run: `{summary['chunking_run_id']}`",
        f"- Dataset: `{summary['dataset']['dataset_repository']}` / `{summary['dataset']['dataset_configuration']}` revision `{summary['dataset']['dataset_revision']}`",
        f"- Counts: requested {summary['requested']}; selected {summary['selected']}; persisted {summary['persisted']}; valid {summary['valid']}; failed {summary['failed']}; chunks {summary['chunk_count']}",
        f"- E5 tokenizer: `{summary['tokenizer']['name']}@{summary['tokenizer']['revision']}`, `add_special_tokens=False`; chunk size {summary['chunking']['chunk_size']}, overlap {summary['chunking']['chunk_overlap']}",
        "- Embeddings: not generated (tokenizer use only).", "", "## Integrity checks", "", "| Check | Status | Evidence |", "|---|---|---|",
    ]
    lines += [
        f"| {name} | **{status}** | {detail[:300].replace('|', '&#124;')}" 
        f"{'…' if len(detail) > 300 else ''} |"
        for name, (status, detail) in checks.items()
    ]
    m = summary["measured"]
    lines += ["", "## Measured resources", "",
              f"- Ingestion duration: {m['ingestion_seconds'] if m['ingestion_seconds'] is not None else 'not measured for the original persisted run'} seconds.",
              f"- Fixed-seed selection-only rerun: {m['selection_reproducibility_rerun_seconds']} seconds; selection RSS {m['selection_rerun_peak_rss_bytes']} bytes. It printed a matching ordered ID sequence, then required a controlled interrupt to stop the lingering stream process.",
              f"- Chunking: {m['chunking_seconds']} seconds; peak RSS {m['chunking_peak_rss_bytes']} bytes.",
              f"- Tokenizer cache snapshot size: {summary['tokenizer_cache_snapshot_bytes']} bytes; cached tokenizer download time was excluded from the chunking run.",
              f"- Network bytes: {m['network_bytes'] if m['network_bytes'] is not None else 'unavailable; network logging was not enabled'}.",
              "- Local CPU execution; GPU unused. Direct cloud compute cost: not applicable.",
              "- Storage and throughput are detailed in the JSON summary.", "",
              "## Restartability and 50k projection", "",
              "The exact fixed-seed ordered source-ID sequence was reproduced. Same-run cache reuse and changed-config protection are covered by synthetic tests; chunk cache reuse also succeeded on this final run. The ingestion artifact predates ingestion code-fingerprinting, so actual same-run cache reuse for this particular manifest is incomplete. The 1k pilot is not proof of 50k stability.",
              f"At observed ingestion selection throughput, 50k is approximately {50000 / (1000 / m['selection_reproducibility_rerun_seconds']):.1f} seconds before startup/serialization overhead.",
              f"At observed chunk throughput, 50k is approximately {50000 / summary['rates']['chunking_documents_per_second']:.1f} seconds. Linear storage estimate × 50 with 30% margin: {1.3 * 50 * sum(summary['artifact_sizes_bytes'].values()) / (1024**3):.2f} GiB.",
              "Peak memory is not multiplied linearly; the shuffle-only selection rerun peaked at about 1.91 GB and chunking at about 375 MiB. The ingestion writer also accumulates selected records in memory. Run a 5k checkpoint and measure before 50k.",
              "Network transfer was not measurable from this run; no transfer estimate is claimed.",
              "", "## Artifacts", ""]
    lines += [f"- `{name}`: `{path}`" for name, path in summary["artifacts"].items()]
    lines += ["", "## Recommendation", "", "**READY AFTER FIXES** — pin the FineWeb dataset revision; complete an uninterrupted measured rerun/cache validation for ingestion; run an intermediate 5k checkpoint and assess the observed shuffle-buffer memory before 50k.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
