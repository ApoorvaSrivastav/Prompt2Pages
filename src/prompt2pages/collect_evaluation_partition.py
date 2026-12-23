"""Collect the first unique FineWeb evaluation-partition documents for A3."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import uuid
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from datasets import load_dataset

from prompt2pages.huggingface import get_hf_token
from prompt2pages.reproducibility import (
    fineweb_document_partition,
    partition_provenance,
)
from prompt2pages.schemas import DocumentRecord


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _paths(root: Path, run_id: str) -> tuple[Path, Path, Path, Path, Path]:
    stem = f"fineweb-eval-50k-a3-{run_id}"
    processed = root / "processed" / stem
    raw = root / "raw" / stem
    return processed, raw, processed / "batches", raw / "batches", root / "manifests" / f"{stem}.json"


def _document_for(raw: dict[str, Any], dataset: dict[str, Any], run_id: str) -> DocumentRecord:
    return DocumentRecord.from_fineweb(
        raw, source=dataset["repository"], dataset_config=dataset["configuration"],
        dataset_revision=dataset["revision"], ingestion_run_id=run_id,
    )


def _validate_batch(directory: Path, batch_size: int, dataset: dict[str, Any], run_id: str) -> dict[str, Any]:
    path = directory / "batch.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    if entry.get("ingestion_run_id") != run_id or entry.get("batch_id") != directory.name:
        raise ValueError(f"batch identity mismatch in {directory}")
    docs_path = Path(entry["outputs"]["documents"])
    raw_path = Path(entry["outputs"]["raw_source_records"])
    internal_raw_path = directory / "source_records.jsonl"
    if not raw_path.is_file() and internal_raw_path.is_file():
        # A process can stop after the atomic batch-directory commit but before
        # publishing the compatibility raw/batches copy. Recreate only that
        # missing copy from the already checksummed committed batch payload.
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_path.open("xb") as output, internal_raw_path.open("rb") as source:
            shutil.copyfileobj(source, output)
    if not docs_path.is_file() or not raw_path.is_file():
        raise ValueError(f"incomplete batch artifacts in {directory}")
    if docs_path.parent != directory.resolve():
        raise ValueError(f"document path escapes batch directory in {directory}")
    if _sha256(docs_path) != entry["sha256"]["documents"] or _sha256(raw_path) != entry["sha256"]["raw_source_records"]:
        raise ValueError(f"batch checksum mismatch in {directory}")
    table = pq.read_table(docs_path)
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    ids = table.column("document_id").to_pylist()
    if not (0 < table.num_rows <= batch_size) or table.num_rows != entry["persisted_documents"] or len(rows) != table.num_rows:
        raise ValueError(f"batch row count mismatch in {directory}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate document IDs within {directory}")
    for stored, raw in zip(table.to_pylist(), rows, strict=True):
        expected = _document_for(raw, dataset, run_id).to_dict()
        if any(stored.get(key) != value for key, value in expected.items()):
            raise ValueError(f"raw/Parquet record mismatch in {directory}")
        if fineweb_document_partition(
            stored["document_id"], namespace=entry["partition_namespace"],
            seed_threshold_numerator=1, seed_threshold_denominator=5,
        ) != "evaluation":
            raise ValueError(f"non-evaluation document in {directory}")
    return entry


def _load_batches(batch_dir: Path, batch_size: int, dataset: dict[str, Any], run_id: str) -> tuple[list[dict[str, Any]], set[str]]:
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for expected, directory in enumerate(sorted(batch_dir.glob("batch-*")), start=1):
        if not directory.is_dir() or directory.name != f"batch-{expected:05d}":
            raise ValueError(f"unexpected or non-contiguous committed batch: {directory}")
        entry = _validate_batch(directory, batch_size, dataset, run_id)
        if entry["batch_ordinal"] != expected:
            raise ValueError(f"batch ordinal mismatch in {directory}")
        ids = set(pq.read_table(entry["outputs"]["documents"]).column("document_id").to_pylist())
        if ids & seen:
            raise ValueError(f"duplicate IDs across committed batches: {directory}")
        seen.update(ids)
        entries.append(entry)
    return entries, seen


def _write_batch(
    rows: list[dict[str, Any]], raw_rows: list[dict[str, Any]], *, batch_dir: Path,
    raw_batch_dir: Path, run_id: str, ordinal: int, dataset: dict[str, Any], split: dict[str, Any],
) -> dict[str, Any]:
    batch_id = f"batch-{ordinal:05d}"
    final_dir = batch_dir / batch_id
    raw_path = raw_batch_dir / f"{batch_id}.jsonl"
    if final_dir.exists() or raw_path.exists():
        raise FileExistsError(f"committed batch output already exists: {batch_id}")
    temporary = batch_dir / f".{batch_id}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        for row in rows:
            row["batch_id"] = batch_id
        docs_path = temporary / "documents.parquet"
        source_path = temporary / "source_records.jsonl"
        pd.DataFrame(rows).to_parquet(docs_path, index=False)
        with source_path.open("x", encoding="utf-8") as output:
            for raw in raw_rows:
                output.write(json.dumps(raw, ensure_ascii=False, default=str) + "\n")
        entry = {
            "batch_id": batch_id, "ingestion_run_id": run_id, "batch_ordinal": ordinal,
            "selected_documents": len(rows), "persisted_documents": len(rows),
            "dataset_revision": dataset["revision"], "partition_namespace": split["namespace"],
            "parent_run_id": run_id, "parent_configuration": partition_provenance(dataset, split),
            "outputs": {"documents": str((final_dir / "documents.parquet").resolve()),
                        "raw_source_records": str(raw_path.resolve())},
            "file_sizes_bytes": {"documents": docs_path.stat().st_size, "raw_source_records": source_path.stat().st_size},
            "sha256": {"documents": _sha256(docs_path), "raw_source_records": _sha256(source_path)},
            "document_id_count": len({row["document_id"] for row in rows}), "status": "completed",
        }
        (temporary / "batch.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, final_dir)
        raw_batch_dir.mkdir(parents=True, exist_ok=True)
        with raw_path.open("xb") as output, (final_dir / "source_records.jsonl").open("rb") as source:
            shutil.copyfileobj(source, output)
        entry["sha256"]["raw_source_records"] = _sha256(raw_path)
        entry["file_sizes_bytes"]["raw_source_records"] = raw_path.stat().st_size
        (final_dir / "batch.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        return entry
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _combine(entries: list[dict[str, Any]], processed: Path, raw: Path) -> tuple[Path, Path]:
    docs_path, source_path = processed / "documents.parquet", raw / "source_records.jsonl"
    docs_tmp = docs_path.with_name(f".{docs_path.name}.{uuid.uuid4().hex}.tmp")
    raw_tmp = source_path.with_name(f".{source_path.name}.{uuid.uuid4().hex}.tmp")
    writer = None
    try:
        with raw_tmp.open("xb") as output:
            for entry in entries:
                table = pq.read_table(entry["outputs"]["documents"])
                if writer is None:
                    writer = pq.ParquetWriter(docs_tmp, table.schema)
                writer.write_table(table)
                with Path(entry["outputs"]["raw_source_records"]).open("rb") as source:
                    shutil.copyfileobj(source, output)
        if writer is None:
            raise ValueError("cannot combine an empty evaluation collection")
        writer.close()
        writer = None
        os.replace(docs_tmp, docs_path)
        os.replace(raw_tmp, source_path)
        return docs_path, source_path
    finally:
        if writer is not None:
            writer.close()
        docs_tmp.unlink(missing_ok=True)
        raw_tmp.unlink(missing_ok=True)


def _reconcile_completed(manifest: dict[str, Any], target: int, dataset: dict[str, Any], run_id: str) -> bool:
    try:
        if manifest.get("status") != "completed" or manifest.get("persisted_documents") != target:
            return False
        entries = manifest["batches"]
        if len(entries) != (target + dataset["batch_size"] - 1) // dataset["batch_size"]:
            return False
        seen: set[str] = set()
        for directory in sorted(Path(entries[0]["outputs"]["documents"]).parent.parent.glob("batch-*")):
            entry = _validate_batch(directory, dataset["batch_size"], dataset, run_id)
            ids = set(pq.read_table(entry["outputs"]["documents"]).column("document_id").to_pylist())
            if ids & seen:
                return False
            seen.update(ids)
        if len(seen) != target:
            return False
        output_docs = Path(manifest["outputs"]["documents"])
        output_raw = Path(manifest["outputs"]["source_records"])
        if not output_docs.is_file() or not output_raw.is_file():
            return False
        if any(_sha256(Path(path)) != manifest["artifact_sha256"][name]
               for name, path in manifest["outputs"].items()):
            return False
        combined = pq.ParquetFile(output_docs)
        if combined.metadata.num_rows != target:
            return False
        combined_rows = iter(row for batch in combined.iter_batches(batch_size=dataset["batch_size"]) for row in batch.to_pylist())
        raw_lines = (json.loads(line) for line in output_raw.open(encoding="utf-8"))
        observed = 0
        for entry in entries:
            batch = pq.read_table(entry["outputs"]["documents"]).to_pylist()
            raw_batch = [json.loads(line) for line in Path(entry["outputs"]["raw_source_records"]).read_text(encoding="utf-8").splitlines()]
            for canonical, raw_record in zip(batch, raw_batch, strict=True):
                combined_record = next(combined_rows)
                combined_raw = next(raw_lines)
                expected = _document_for(raw_record, dataset, run_id).to_dict()
                if combined_raw != raw_record or any(combined_record.get(key) != value for key, value in canonical.items()):
                    return False
                if any(canonical.get(key) != value for key, value in expected.items()):
                    return False
                observed += 1
        if observed != target:
            return False
        try:
            next(combined_rows)
            return False
        except StopIteration:
            pass
        try:
            next(raw_lines)
            return False
        except StopIteration:
            return True
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException, IndexError):
        return False


def collect_evaluation_partition(
    dataset: dict[str, Any], split: dict[str, Any], *, run_id: str,
    output_root: str | Path, stream_factory: Callable[[dict[str, Any]], Iterable[dict[str, Any]]],
) -> dict[str, Any]:
    """Collect first unique evaluation IDs, resuming only through pinned replay."""
    if not run_id or Path(run_id).name != run_id:
        raise ValueError("run_id must be a non-empty path-safe identifier")
    provenance = partition_provenance(dataset, split)
    if not dataset["streaming"] or dataset["random_seed"] != 42 or dataset["shuffle_buffer_size"] != 10_000 or dataset["batch_size"] != 1_000:
        raise ValueError("A3 requires the frozen streaming, seed, shuffle, and batch settings")
    if dataset["repository"] != "HuggingFaceFW/fineweb" or dataset["configuration"] != "sample-10BT" or dataset["revision"] != "9bb295ddab0e05d785b879661af7260fed5140fc":
        raise ValueError("A3 requires the pinned FineWeb dataset revision")
    target = int(split["evaluation_target_documents"])
    if target <= 0:
        raise ValueError("evaluation target must be positive")
    root = Path(output_root)
    processed, raw, batch_dir, raw_batch_dir, manifest_path = _paths(root, run_id)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest_path.with_suffix(".lock")
    token = uuid.uuid4().hex
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        try:
            info = json.loads(lock_path.read_text(encoding="utf-8"))
            owner = int(info["pid"])
            os.kill(owner, 0)
        except ProcessLookupError:
            lock_path.unlink(missing_ok=True)
            return collect_evaluation_partition(dataset, split, run_id=run_id, output_root=output_root, stream_factory=stream_factory)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            raise FileExistsError(f"run lock exists and cannot be verified: {lock_path}") from exc
        raise FileExistsError(f"run {run_id} is already being collected by process {owner}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as lock:
        json.dump({"pid": os.getpid(), "token": token}, lock)
    started_clock = time.monotonic()
    attempt = {"attempt_id": uuid.uuid4().hex, "started_at": _now(), "status": "running",
               "stream_records_examined": 0, "documents_persisted": 0, "artifacts_committed": False,
               "seed_partition_records_skipped": 0, "evaluation_partition_records_encountered": 0,
               "duplicate_documents_skipped": 0}
    stage = "run_initialization"
    try:
        if not manifest_path.exists() and any(path.exists() for path in (processed, raw, batch_dir, raw_batch_dir)):
            raise FileExistsError(f"output path already exists for run {run_id}")
        processed.mkdir(parents=True, exist_ok=True)
        raw.mkdir(parents=True, exist_ok=True)
        batch_dir.mkdir(parents=True, exist_ok=True)
        raw_batch_dir.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(manifest.get(key) != value for key, value in provenance.items()):
                raise FileExistsError(f"run ID {run_id} exists with different frozen inputs")
            if _reconcile_completed(manifest, target, dataset, run_id):
                manifest["retry_encountered_existing_batches"] = True
                manifest.pop("error", None)
                manifest["run_elapsed_seconds"] = (
                    datetime.fromisoformat(manifest["completed_at"])
                    - datetime.fromisoformat(manifest["started_at"])
                ).total_seconds()
                ended_at = _now()
                attempt_elapsed = time.monotonic() - started_clock
                attempt.update({"status": "completed", "ended_at": ended_at, "elapsed_seconds": attempt_elapsed,
                                "stream_records_examined": 0, "documents_persisted": 0,
                                "artifacts_committed": False, "recovery_outcome": "validated_existing_completed_artifacts_without_opening_stream"})
                manifest.setdefault("attempts", []).append(attempt)
                for saved_attempt in manifest["attempts"]:
                    if saved_attempt.get("recovery_outcome") and saved_attempt.get("ended_at"):
                        saved_attempt["elapsed_seconds"] = (
                            datetime.fromisoformat(saved_attempt["ended_at"])
                            - datetime.fromisoformat(saved_attempt["started_at"])
                        ).total_seconds()
                manifest["retry_count"] = int(manifest.get("retry_count", 0)) + 1
                _write_json(manifest_path, manifest)
                return manifest
            if manifest.get("status") not in {"running", "failed"}:
                raise FileExistsError(f"run {run_id} exists but is not safely resumable")
            entries, persisted_ids = _load_batches(batch_dir, dataset["batch_size"], dataset, run_id)
            if len(persisted_ids) > target:
                raise ValueError("committed batches exceed the configured evaluation target")
            manifest["batches"] = entries
            manifest["persisted_documents"] = len(persisted_ids)
            manifest["selected_documents"] = len(persisted_ids)
            manifest["retry_encountered_existing_batches"] = bool(entries)
            manifest["resume_count"] = int(manifest.get("resume_count", 0)) + 1
            manifest["recovered_from_committed_batches"] = len(persisted_ids) == target
        else:
            persisted_ids = set()
            entries = []
            manifest = {
                **provenance, "ingestion_run_id": run_id,
                "partition_algorithm": "sha256(namespace_utf8 + NUL + canonical_document_id_utf8), unsigned big-endian threshold comparison",
                "canonical_document_id_scheme": "prompt2pages.schemas.stable_document_id(source, dataset_config, source_id_or_text_sha256, text)",
                "threshold_integer": str((1 << 256) // 5),
                "selection_policy_detail": f"first {target:,} unique evaluation documents in deterministic stream encounter order",
                "status": "running", "target_selected_documents": target,
                "selected_documents": 0, "persisted_documents": 0, "unique_document_ids": 0,
                "duplicate_documents_skipped": 0, "evaluation_partition_records_encountered": 0,
                "seed_partition_records_skipped": 0, "stream_records_examined": 0,
                "batches": [], "batch_count": 0, "attempts": [], "resume_count": 0,
                "retry_encountered_existing_batches": False, "started_at": _now(),
            }
        manifest["status"] = "running"
        manifest["attempts"].append(attempt)
        _write_json(manifest_path, manifest)
        pending: list[dict[str, Any]] = []
        pending_raw: list[dict[str, Any]] = []
        newly_seen: set[str] = set()
        replay_seen: set[str] = set()
        attempt_started = time.monotonic()

        def persist() -> None:
            nonlocal stage
            if not pending:
                return
            stage = "batch_commit"
            entry = _write_batch(pending.copy(), pending_raw.copy(), batch_dir=batch_dir, raw_batch_dir=raw_batch_dir,
                                 run_id=run_id, ordinal=len(entries) + 1, dataset=dataset, split=split)
            entries.append(entry)
            persisted_ids.update(row["document_id"] for row in pending)
            attempt["documents_persisted"] += len(pending)
            attempt["artifacts_committed"] = True
            pending.clear()
            pending_raw.clear()
            manifest["batches"] = entries
            manifest["batch_count"] = len(entries)
            manifest["persisted_documents"] = len(persisted_ids)
            manifest["selected_documents"] = len(persisted_ids)
            manifest["unique_document_ids"] = len(persisted_ids)
            _write_json(manifest_path, manifest)
            stage = "stream_open_and_selection"

        if len(persisted_ids) < target:
            stage = "stream_open_and_selection"
            for source_row in stream_factory(dataset):
                attempt["stream_records_examined"] += 1
                raw_record = dict(source_row)
                document = _document_for(raw_record, dataset, run_id)
                partition = fineweb_document_partition(document.document_id, namespace=split["namespace"],
                                                      seed_threshold_numerator=split["seed_threshold_numerator"],
                                                      seed_threshold_denominator=split["seed_threshold_denominator"])
                if partition == "seed":
                    attempt["seed_partition_records_skipped"] += 1
                    continue
                attempt["evaluation_partition_records_encountered"] += 1
                if document.document_id in persisted_ids:
                    if document.document_id not in replay_seen:
                        replay_seen.add(document.document_id)
                    else:
                        attempt["duplicate_documents_skipped"] += 1
                    continue
                if document.document_id in newly_seen:
                    attempt["duplicate_documents_skipped"] += 1
                    continue
                newly_seen.add(document.document_id)
                pending.append(document.to_dict())
                pending_raw.append(raw_record)
                manifest["selected_documents"] = len(persisted_ids) + len(pending)
                if len(pending) == dataset["batch_size"] or manifest["selected_documents"] == target:
                    persist()
                if manifest["persisted_documents"] == target:
                    break
                if attempt["stream_records_examined"] % 1000 == 0:
                    _write_json(manifest_path, manifest)
        if len(persisted_ids) < target:
            raise RuntimeError(f"stream ended after {attempt['stream_records_examined']} records with {len(persisted_ids)} of {target} evaluation documents persisted")
        stage = "combine_and_independent_reconciliation"
        docs_path, source_path = _combine(entries, processed, raw)
        final_entries, final_ids = _load_batches(batch_dir, dataset["batch_size"], dataset, run_id)
        if len(final_ids) != target or len(final_entries) != (target + dataset["batch_size"] - 1) // dataset["batch_size"]:
            raise ValueError("final batch count or unique document ID reconciliation failed")
        elapsed = time.monotonic() - attempt_started
        attempt.update({"status": "completed", "ended_at": _now(), "elapsed_seconds": elapsed})
        completed_at = _now()
        run_elapsed = (datetime.fromisoformat(completed_at) - datetime.fromisoformat(manifest["started_at"])).total_seconds()
        manifest.pop("error", None)
        manifest.update({
            "status": "completed", "batches": final_entries, "batch_count": len(final_entries),
            "selected_documents": len(final_ids), "persisted_documents": len(final_ids), "unique_document_ids": len(final_ids),
            "stream_records_examined": attempt["stream_records_examined"],
            "seed_partition_records_skipped": attempt["seed_partition_records_skipped"],
            "evaluation_partition_records_encountered": attempt["evaluation_partition_records_encountered"],
            "duplicate_documents_skipped": attempt["duplicate_documents_skipped"],
            "successful_selection_stream_records_examined": attempt["stream_records_examined"],
            "successful_attempt_elapsed_seconds": elapsed,
            "throughput": {"documents_per_second": len(final_ids) / elapsed if elapsed else None,
                           "numerator": "unique evaluation documents persisted", "denominator": "successful completing attempt elapsed seconds"},
            "outputs": {"documents": str(docs_path.resolve()), "source_records": str(source_path.resolve())},
            "artifact_file_sizes_bytes": {"documents": docs_path.stat().st_size, "source_records": source_path.stat().st_size},
            "artifact_sha256": {"documents": _sha256(docs_path), "source_records": _sha256(source_path)},
            "completed_at": completed_at, "run_elapsed_seconds": run_elapsed,
            "failure_telemetry_note": "failed-attempt counts remain only in attempts; successful_selection_stream_records_examined excludes prior failed attempts",
        })
        _write_json(manifest_path, manifest)
        if not _reconcile_completed(manifest, target, dataset, run_id):
            raise ValueError("final manifest/artifact reconciliation failed")
        return manifest
    except Exception as exc:
        attempt.update({"status": "failed", "ended_at": _now(), "elapsed_seconds": time.monotonic() - started_clock,
                        "failure_stage": stage, "failure_reason": f"{type(exc).__name__}: {exc}"})
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                attempts = manifest.setdefault("attempts", [])
                for index, saved in enumerate(attempts):
                    if saved.get("attempt_id") == attempt["attempt_id"]:
                        attempts[index] = attempt
                        break
                else:
                    attempts.append(attempt)
                manifest["status"] = "failed"
                manifest["error"] = attempt["failure_reason"]
                _write_json(manifest_path, manifest)
            except (OSError, json.JSONDecodeError):
                pass
        raise
    finally:
        try:
            info = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            info = {}
        if info.get("token") == token:
            lock_path.unlink(missing_ok=True)


def _fineweb_stream(dataset: dict[str, Any]) -> Iterable[dict[str, Any]]:
    stream = load_dataset(dataset["repository"], name=dataset["configuration"], split="train",
                          revision=dataset["revision"], streaming=True, token=get_hf_token())
    return stream.shuffle(seed=dataset["random_seed"], buffer_size=dataset["shuffle_buffer_size"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fineweb-partition-v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", default="data")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result = collect_evaluation_partition(config["dataset"], config["split"], run_id=args.run_id,
                                          output_root=args.output_root, stream_factory=_fineweb_stream)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
