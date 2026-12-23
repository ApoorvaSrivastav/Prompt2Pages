"""Independently reconcile the A3 FineWeb evaluation corpus and its provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from prompt2pages.reproducibility import fineweb_document_partition
from prompt2pages.schemas import DocumentRecord


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    raise ValueError(message)


def reconcile(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "dataset_repository": "HuggingFaceFW/fineweb",
        "dataset_configuration": "sample-10BT",
        "dataset_revision": "9bb295ddab0e05d785b879661af7260fed5140fc",
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            fail(f"manifest {key} mismatch")
    split = manifest["split"]
    if split.get("protocol_version") != "v1" or split.get("namespace") != "prompt2pages:fineweb:split:v1":
        fail("partition protocol or namespace mismatch")
    if split.get("hash_algorithm") != "sha256" or split.get("assignment_key") != "document_id":
        fail("partition hash or assignment key mismatch")
    if manifest["stream_config"] != {"streaming": True, "random_seed": 42, "shuffle_buffer_size": 10_000, "batch_size": 1000}:
        fail("frozen stream configuration mismatch")
    target, batch_size = 50_000, 1000
    if manifest.get("status") != "completed" or manifest.get("target_selected_documents") != target:
        fail("manifest does not declare a completed 50k run")
    threshold = (1 << 256) // 5
    run_id = manifest["ingestion_run_id"]
    all_ids: set[str] = set()
    expected_order: list[str] = []
    batch_counts: list[int] = []
    for ordinal, entry in enumerate(manifest["batches"], 1):
        batch_id = f"batch-{ordinal:05d}"
        if entry.get("batch_id") != batch_id or entry.get("batch_ordinal") != ordinal:
            fail(f"batch order/identity mismatch at {batch_id}")
        docs_path = Path(entry["outputs"]["documents"])
        raw_path = Path(entry["outputs"]["raw_source_records"])
        batch_manifest_path = docs_path.parent / "batch.json"
        if not docs_path.is_file() or not raw_path.is_file() or not batch_manifest_path.is_file():
            fail(f"missing artifact in {batch_id}")
        batch_manifest = json.loads(batch_manifest_path.read_text(encoding="utf-8"))
        if batch_manifest != entry:
            fail(f"parent and per-batch manifest differ for {batch_id}")
        if sha256(docs_path) != entry["sha256"]["documents"] or sha256(raw_path) != entry["sha256"]["raw_source_records"]:
            fail(f"batch checksum mismatch for {batch_id}")
        if docs_path.stat().st_size != entry["file_sizes_bytes"]["documents"] or raw_path.stat().st_size != entry["file_sizes_bytes"]["raw_source_records"]:
            fail(f"batch file size mismatch for {batch_id}")
        table = pq.read_table(docs_path)
        raw_records = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
        if table.num_rows != 1000 or table.num_rows != len(raw_records) or entry["persisted_documents"] != 1000:
            fail(f"batch row count mismatch for {batch_id}")
        ids = table.column("document_id").to_pylist()
        if len(ids) != len(set(ids)):
            fail(f"duplicate IDs inside {batch_id}")
        for canonical, raw in zip(table.to_pylist(), raw_records, strict=True):
            expected_doc = DocumentRecord.from_fineweb(
                raw, source=expected["dataset_repository"], dataset_config=expected["dataset_configuration"],
                dataset_revision=expected["dataset_revision"], ingestion_run_id=run_id,
            ).to_dict()
            if any(canonical.get(key) != value for key, value in expected_doc.items()):
                fail(f"raw/Parquet mismatch in {batch_id}")
            document_id = canonical["document_id"]
            if document_id in all_ids:
                fail(f"duplicate document ID across batches: {document_id}")
            assignment_input = split["namespace"].encode("utf-8") + b"\0" + document_id.encode("utf-8")
            digest_value = int.from_bytes(hashlib.sha256(assignment_input).digest(), "big", signed=False)
            if digest_value < threshold:
                fail(f"seed-partition ID found in evaluation corpus: {document_id}")
            if fineweb_document_partition(document_id, namespace=split["namespace"],
                                          seed_threshold_numerator=1, seed_threshold_denominator=5) != "evaluation":
                fail(f"partition implementation disagrees for {document_id}")
            all_ids.add(document_id)
            expected_order.append(document_id)
        batch_counts.append(table.num_rows)
    if len(manifest["batches"]) != 50 or batch_counts != [1000] * 50 or len(all_ids) != target:
        fail("expected exactly 50 batches of 1,000 unique IDs")
    combined_path = Path(manifest["outputs"]["documents"])
    combined_raw_path = Path(manifest["outputs"]["source_records"])
    if sha256(combined_path) != manifest["artifact_sha256"]["documents"] or sha256(combined_raw_path) != manifest["artifact_sha256"]["source_records"]:
        fail("combined artifact checksum mismatch")
    combined = pq.ParquetFile(combined_path)
    if combined.metadata.num_rows != target:
        fail("combined Parquet count mismatch")
    actual_order = [row["document_id"] for batch in combined.iter_batches(batch_size=batch_size)
                    for row in batch.select(["document_id"]).to_pylist()]
    if actual_order != expected_order:
        fail("combined Parquet order/content differs from committed batches")
    with combined_raw_path.open(encoding="utf-8") as source:
        combined_raw_count = 0
        for expected_batch in manifest["batches"]:
            with Path(expected_batch["outputs"]["raw_source_records"]).open(encoding="utf-8") as batch_file:
                for expected_line in batch_file:
                    actual_line = source.readline()
                    if actual_line != expected_line:
                        fail("combined JSONL content/order differs from batch JSONL")
                    combined_raw_count += 1
        if source.readline():
            fail("combined JSONL has extra rows")
    if combined_raw_count != target:
        fail("combined JSONL row count mismatch")
    return {
        "status": "PASS", "run_id": run_id, "target": target, "selected": manifest["selected_documents"],
        "persisted": manifest["persisted_documents"], "unique_document_ids": len(all_ids),
        "evaluation_partition_ids": target, "seed_partition_ids": 0,
        "batches": len(batch_counts), "batch_counts": batch_counts,
        "combined_raw_jsonl_rows": combined_raw_count,
        "artifact_sha256": {"documents": sha256(combined_path), "source_records": sha256(combined_raw_path)},
        "manifest_sha256": sha256(manifest_path),
        "records_examined_successful_attempt": manifest["successful_selection_stream_records_examined"],
        "failed_attempt_count": sum(item.get("status") == "failed" for item in manifest.get("attempts", [])),
        "partition_recomputed_independently": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = reconcile(args.manifest)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
