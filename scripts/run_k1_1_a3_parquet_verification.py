"""Independent, read-only K1.1 verification of the persisted A3 population."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EVAL_MANIFEST = ROOT / "data/manifests/fineweb-eval-50k-a3-20261222T165502Z.json"
RECONCILIATION = ROOT / "data/manifests/fineweb-eval-50k-a3-20261222T165502Z-reconciliation.json"
SOURCE = "HuggingFaceFW/fineweb"
CONFIG = "sample-10BT"
EXPECTED_COLUMNS = {
    "document_id", "source_document_id", "text", "text_hash", "source", "url",
    "dump", "date", "file_path", "language", "language_score", "source_token_count",
    "dataset_config", "dataset_revision", "ingestion_run_id", "metadata",
    "batch_id",
}
REQUIRED_NON_NULL = {"document_id", "text", "text_hash", "source", "dataset_config", "dataset_revision", "ingestion_run_id"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_document_id(source: str, config: str, source_id: Any, text: str) -> str:
    identity = (
        ["source-id", str(source_id)]
        if source_id not in (None, "")
        else ["text", hashlib.sha256(text.encode("utf-8")).hexdigest()]
    )
    payload = json.dumps([source, config, identity], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_from_raw(raw: dict[str, Any], *, revision: str, run_id: str, batch_id: str) -> dict[str, Any]:
    text = raw.get("text")
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    source_id = raw.get("id")
    known = {"id", "text", "url", "dump", "date", "file_path", "language", "language_score", "token_count"}
    metadata = {key: value for key, value in raw.items() if key not in known}
    return {
        "document_id": stable_document_id(SOURCE, CONFIG, source_id, text),
        "source_document_id": None if source_id is None else str(source_id),
        "text": text,
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "source": SOURCE,
        "url": raw.get("url"),
        "dump": raw.get("dump"),
        "date": raw.get("date"),
        "file_path": raw.get("file_path"),
        "language": raw.get("language"),
        "language_score": raw.get("language_score"),
        "source_token_count": raw.get("token_count"),
        "dataset_config": CONFIG,
        "dataset_revision": revision,
        "ingestion_run_id": run_id,
        "metadata": json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        "batch_id": batch_id,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_parquet(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    parquet = pq.ParquetFile(path)
    schema = {field.name: str(field.type) for field in parquet.schema_arrow}
    rows: list[dict[str, Any]] = []
    for batch in parquet.iter_batches(batch_size=4096):
        rows.extend(batch.to_pylist())
    return rows, schema


def compare_records(expected: dict[str, Any], actual: dict[str, Any], *, location: str, discrepancies: list[dict[str, Any]]) -> None:
    for field in sorted(EXPECTED_COLUMNS):
        left = expected.get(field)
        right = actual.get(field)
        if field == "metadata" and isinstance(right, str):
            try:
                right = json.loads(right)
                left = json.loads(left) if isinstance(left, str) else left
            except json.JSONDecodeError:
                pass
        if left != right:
            discrepancies.append({"location": location, "field": field, "expected": left, "actual": right})


def verify() -> dict[str, Any]:
    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    batch_entries = manifest["batches"]
    result: dict[str, Any] = {
        "status": "PASS",
        "environment": {"python": "3.11", "pyarrow": "26.0.1"},
        "manifest_sha256": sha256_file(EVAL_MANIFEST),
        "reconciliation_manifest_sha256": sha256_file(RECONCILIATION),
        "expected_columns": sorted(EXPECTED_COLUMNS),
        "batch_count": len(batch_entries),
        "batch_reports": [],
        "schema_variants": [],
        "field_discrepancies": [],
        "missing_records": [],
        "extra_records": [],
        "duplicate_document_ids": [],
        "duplicate_text_hashes": [],
        "null_counts_required_fields": Counter(),
        "content_hash": {"recomputed": 0, "exact_matches": 0, "mismatches": 0, "missing_stored_hashes": 0},
        "manifest_checks": {"missing": [], "size_mismatches": [], "hash_mismatches": [], "batch_manifest_mismatches": []},
    }
    all_batch_rows: list[dict[str, Any]] = []
    all_expected: list[dict[str, Any]] = []
    all_raw_rows: list[dict[str, Any]] = []
    schema_reference: dict[str, str] | None = None

    for entry in batch_entries:
        docs_path = Path(entry["outputs"]["documents"])
        raw_path = Path(entry["outputs"]["raw_source_records"])
        batch_manifest_path = docs_path.parent / "batch.json"
        for path in (docs_path, raw_path, batch_manifest_path):
            if not path.is_file():
                result["manifest_checks"]["missing"].append(str(path))
        if not docs_path.is_file() or not raw_path.is_file() or not batch_manifest_path.is_file():
            continue
        actual_sha = {"documents": sha256_file(docs_path), "raw_source_records": sha256_file(raw_path)}
        for key, actual in actual_sha.items():
            if actual != entry["sha256"][key]:
                result["manifest_checks"]["hash_mismatches"].append({"path": str(docs_path if key == "documents" else raw_path), "expected": entry["sha256"][key], "actual": actual})
        if docs_path.stat().st_size != entry["file_sizes_bytes"]["documents"] or raw_path.stat().st_size != entry["file_sizes_bytes"]["raw_source_records"]:
            result["manifest_checks"]["size_mismatches"].append(entry["batch_id"])
        if json.loads(batch_manifest_path.read_text(encoding="utf-8")) != entry:
            result["manifest_checks"]["batch_manifest_mismatches"].append(entry["batch_id"])

        parquet_rows, schema = read_parquet(docs_path)
        raw_rows = read_jsonl(raw_path)
        if schema_reference is None:
            schema_reference = schema
        if schema != schema_reference:
            result["schema_variants"].append({"batch_id": entry["batch_id"], "schema": schema})
        unexpected = sorted(set(schema) - EXPECTED_COLUMNS)
        missing_columns = sorted(EXPECTED_COLUMNS - set(schema))
        batch_report = {"batch_id": entry["batch_id"], "parquet_rows": len(parquet_rows), "raw_rows": len(raw_rows), "expected_rows": entry["persisted_documents"], "missing_columns": missing_columns, "unexpected_columns": unexpected}
        result["batch_reports"].append(batch_report)
        if len(parquet_rows) != entry["persisted_documents"] or len(raw_rows) != entry["persisted_documents"]:
            result["status"] = "FAIL"
        expected_rows = [canonical_from_raw(raw, revision=entry["dataset_revision"], run_id=entry["ingestion_run_id"], batch_id=entry["batch_id"]) for raw in raw_rows]
        for index, (expected, actual) in enumerate(zip(expected_rows, parquet_rows, strict=False)):
            compare_records(expected, actual, location=f"{entry['batch_id']}:{index}", discrepancies=result["field_discrepancies"])
            recomputed = hashlib.sha256(str(actual.get("text", "")).encode("utf-8")).hexdigest()
            result["content_hash"]["recomputed"] += 1
            if not actual.get("text_hash"):
                result["content_hash"]["missing_stored_hashes"] += 1
            elif recomputed == actual["text_hash"]:
                result["content_hash"]["exact_matches"] += 1
            else:
                result["content_hash"]["mismatches"] += 1
            for field in REQUIRED_NON_NULL:
                if actual.get(field) is None:
                    result["null_counts_required_fields"][field] += 1
        all_batch_rows.extend(parquet_rows)
        all_expected.extend(expected_rows)
        all_raw_rows.extend(raw_rows)

    result["combined"] = {}
    combined_docs = Path(manifest["outputs"]["documents"])
    combined_raw = Path(manifest["outputs"]["source_records"])
    for key, path in (("documents", combined_docs), ("source_records", combined_raw)):
        expected_hash = manifest["artifact_sha256"][key]
        if not path.is_file():
            result["manifest_checks"]["missing"].append(str(path))
        else:
            actual_hash = sha256_file(path)
            if actual_hash != expected_hash:
                result["manifest_checks"]["hash_mismatches"].append({"path": str(path), "expected": expected_hash, "actual": actual_hash})
    combined_rows, combined_schema = read_parquet(combined_docs)
    combined_raw_rows = read_jsonl(combined_raw)
    result["combined"] = {"parquet_rows": len(combined_rows), "raw_rows": len(combined_raw_rows), "expected_rows": manifest["persisted_documents"], "schema": combined_schema, "schema_matches_batch": combined_schema == schema_reference, "raw_order_matches_batches": combined_raw_rows == all_raw_rows}
    if combined_rows != all_batch_rows:
        result["status"] = "FAIL"
        for index, (expected, actual) in enumerate(zip(all_batch_rows, combined_rows, strict=False)):
            if expected != actual:
                result["field_discrepancies"].append({"location": f"combined-order:{index}", "field": "row", "expected": expected, "actual": actual})
                break
    if len(combined_rows) != manifest["persisted_documents"] or len(combined_raw_rows) != manifest["persisted_documents"] or not result["combined"]["raw_order_matches_batches"]:
        result["status"] = "FAIL"
    result["combined"]["batch_total_matches"] = len(all_batch_rows) == len(combined_rows) == 50000
    result["raw_to_parquet"] = {"raw_rows": len(all_expected), "parquet_rows": len(all_batch_rows), "missing_records": len({row["document_id"] for row in all_expected} - {row["document_id"] for row in all_batch_rows}), "extra_records": len({row["document_id"] for row in all_batch_rows} - {row["document_id"] for row in all_expected})}
    result["duplicate_document_ids"] = [key for key, count in Counter(row.get("document_id") for row in all_batch_rows).items() if count > 1]
    result["duplicate_text_hashes"] = [key for key, count in Counter(row.get("text_hash") for row in all_batch_rows).items() if count > 1]
    result["null_counts_required_fields"] = dict(result["null_counts_required_fields"])
    if result["field_discrepancies"] or result["missing_records"] or result["extra_records"] or result["duplicate_document_ids"] or result["manifest_checks"]["missing"] or result["manifest_checks"]["hash_mismatches"] or result["schema_variants"]:
        result["status"] = "FAIL"
    return result


if __name__ == "__main__":
    output_dir = ROOT / "reports/step_k1_1_a3_parquet_verification_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = verify()
    output_path = output_dir / "k1_1_verification_evidence.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True, default=str))
