import json
from pathlib import Path

import pandas as pd

from prompt2pages.data.verify_lineage import verify_lineage
from prompt2pages.schemas import DocumentRecord, stable_chunk_id


def make_fixture(tmp_path: Path):
    """Write one synthetic FineWeb source, canonical row, manifest, and chunk file."""
    data = tmp_path / "data"
    run_id = "ingest-1"
    source = {
        "id": "fineweb-id-1",
        "text": "alpha beta gamma",
        "url": "https://example.test/",
    }
    doc = DocumentRecord.from_fineweb(
        source,
        source="HuggingFaceFW/fineweb",
        dataset_config="sample-10BT",
        dataset_revision="revision-1",
        ingestion_run_id=run_id,
    ).to_dict()

    raw_path = data / "raw" / run_id / "source_records.jsonl"
    document_path = data / "processed" / run_id / "documents.parquet"
    manifest_path = data / "manifests" / f"{run_id}.json"
    chunk_path = data / "chunks" / "chunks.parquet"
    chunk_manifest_path = data / "manifests" / "chunking" / "chunk-run-1.json"
    for path in (raw_path, document_path, manifest_path, chunk_path, chunk_manifest_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(source) + "\n", encoding="utf-8")
    pd.DataFrame([doc]).to_parquet(document_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_repository": "HuggingFaceFW/fineweb",
                "dataset_configuration": "sample-10BT",
                "dataset_revision": "revision-1",
                "ingestion_run_id": run_id,
                "outputs": {
                    "raw_source_records": str(raw_path),
                    "canonical_documents": str(document_path),
                },
            }
        ),
        encoding="utf-8",
    )
    chunk = {
        "chunk_id": stable_chunk_id(doc["document_id"], "chunk-run-1", 0),
        "document_id": doc["document_id"],
        "ingestion_run_id": run_id,
        "chunk_index": 0,
        "text": source["text"],
        "token_count": 3,
        "tokenizer_name": "test-tokenizer",
        "tokenizer_revision": None,
        "add_special_tokens": False,
        "start_offset": 0,
        "end_offset": len(source["text"]),
        "chunking_run_id": "chunk-run-1",
        "chunking_config_reference": '{"add_special_tokens": false, "chunk_overlap": 0, "chunk_size": 10, "tokenizer_name": "test-tokenizer", "tokenizer_revision": null}',
    }
    pd.DataFrame([chunk]).to_parquet(chunk_path, index=False)
    effective_config = {
        "chunk_overlap": 0,
        "chunk_size": 10,
        "add_special_tokens": False,
        "tokenizer_name": "test-tokenizer",
        "tokenizer_revision": None,
    }
    chunk_manifest_path.write_text(json.dumps({
        "chunking_run_id": "chunk-run-1",
        "started_at": "2026-01-01T00:00:00+00:00",
        "completed_at": "2026-01-01T00:00:01+00:00",
        "status": "completed",
        "input_documents": {"path": str(document_path), "document_ids": [doc["document_id"]]},
        "ingestion_run_ids": [run_id],
        "tokenizer_name": "test-tokenizer",
        "tokenizer_revision": None,
        "chunk_size": 10,
        "chunk_overlap": 0,
        "effective_configuration": effective_config,
        "code_version": None,
        "outputs": {"chunks": str(chunk_path)},
        "document_count": 1,
        "chunk_count": 1,
    }), encoding="utf-8")
    return data, doc, chunk_path, manifest_path


def by_name(results):
    return {result.name: result for result in results}


def test_valid_lineage_passes_all_checks(tmp_path):
    data, doc, _, _ = make_fixture(tmp_path)

    results = verify_lineage(doc["document_id"], data)

    assert all(result.status == "PASS" for result in results)


def test_modified_document_text_fails_content_integrity(tmp_path):
    data, doc, _, _ = make_fixture(tmp_path)
    document_path = next((data / "processed").glob("*/documents.parquet"))
    frame = pd.read_parquet(document_path)
    frame.loc[0, "text"] = "modified canonical text"
    frame.to_parquet(document_path, index=False)

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Content integrity"].status == "FAIL"
    assert "hash" in results["Content integrity"].details or "differs" in results["Content integrity"].details


def test_incorrect_chunk_offsets_fail_chunk_integrity(tmp_path):
    data, doc, chunk_path, _ = make_fixture(tmp_path)
    frame = pd.read_parquet(chunk_path)
    frame.loc[0, "start_offset"] = 1
    frame.to_parquet(chunk_path, index=False)

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Chunk integrity"].status == "FAIL"
    assert "offset" in results["Chunk integrity"].details


def test_incorrect_parent_id_fails_parent_child_check(tmp_path):
    data, doc, chunk_path, _ = make_fixture(tmp_path)
    frame = pd.read_parquet(chunk_path)
    frame.loc[0, "document_id"] = "wrong-parent"
    frame.to_parquet(chunk_path, index=False)

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Parent-child integrity"].status == "FAIL"
    assert "parent IDs differ" in results["Parent-child integrity"].details


def test_duplicate_chunk_ids_fail_uniqueness(tmp_path):
    data, doc, chunk_path, _ = make_fixture(tmp_path)
    frame = pd.read_parquet(chunk_path)
    second = frame.iloc[0].copy()
    second["chunk_index"] = 1
    frame = pd.concat([frame, pd.DataFrame([second])], ignore_index=True)
    frame.to_parquet(chunk_path, index=False)

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Chunk ID uniqueness"].status == "FAIL"
    assert frame.iloc[0]["chunk_id"] in results["Chunk ID uniqueness"].details


def test_missing_manifest_is_incomplete(tmp_path):
    data, doc, _, manifest_path = make_fixture(tmp_path)
    manifest_path.unlink()

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Source identity"].status == "INCOMPLETE"
    assert results["Content integrity"].status == "INCOMPLETE"
    assert results["Provenance"].status == "INCOMPLETE"
    assert results["Historical integrity"].status == "INCOMPLETE"
    assert "missing manifest" in results["Provenance"].details


def test_missing_source_artifact_is_incomplete(tmp_path):
    data, doc, _, _ = make_fixture(tmp_path)
    next((data / "raw").glob("*/source_records.jsonl")).unlink()

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Source identity"].status == "INCOMPLETE"
    assert results["Content integrity"].status == "INCOMPLETE"
    assert results["Historical integrity"].status == "INCOMPLETE"
    assert "missing source artifact" in results["Source identity"].details


def test_different_tokenizers_across_runs_are_reported_not_failed(tmp_path):
    data, doc, first_path, _ = make_fixture(tmp_path)
    first = pd.read_parquet(first_path).iloc[0].to_dict()
    second = dict(first)
    second["chunk_id"] = stable_chunk_id(doc["document_id"], "chunk-run-2", 0)
    second["chunking_run_id"] = "chunk-run-2"
    second_config = {"add_special_tokens": False, "chunk_overlap": 0, "chunk_size": 20, "tokenizer_name": "other-tokenizer", "tokenizer_revision": None}
    second["chunking_config_reference"] = json.dumps(second_config, sort_keys=True)
    second["tokenizer_name"] = "other-tokenizer"
    pd.DataFrame([first]).to_parquet(first_path, index=False)
    second_path = data / "chunks" / "second.parquet"
    pd.DataFrame([second]).to_parquet(second_path, index=False)
    (data / "manifests" / "chunking" / "chunk-run-2.json").write_text(json.dumps({
        "chunking_run_id": "chunk-run-2", "status": "completed",
        "tokenizer_name": "other-tokenizer", "tokenizer_revision": None,
        "input_documents": {"document_ids": [doc["document_id"]]},
        "ingestion_run_ids": ["ingest-1"], "effective_configuration": second_config,
        "outputs": {"chunks": str(second_path)},
        "chunk_count": 1, "document_count": 1,
    }), encoding="utf-8")

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Provenance"].status == "PASS"
    assert "distinct tokenizers=2" in results["Provenance"].details
    assert "chunk-run-1" in results["Provenance"].details
    assert "chunk-run-2" in results["Provenance"].details


def test_conflicting_configs_within_one_run_fail_provenance(tmp_path):
    data, doc, first_path, _ = make_fixture(tmp_path)
    first = pd.read_parquet(first_path).iloc[0].to_dict()
    second = dict(first)
    second["chunking_config_reference"] = '{"chunk_size": 20, "overlap": 0, "tokenizer_name": "other-tokenizer"}'
    pd.DataFrame([first]).to_parquet(first_path, index=False)
    pd.DataFrame([second]).to_parquet(data / "chunks" / "second.parquet", index=False)

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Provenance"].status == "FAIL"
    assert "conflicting configs" in results["Provenance"].details


def test_wrong_chunk_ingestion_id_fails_parent_child_check(tmp_path):
    data, doc, chunk_path, _ = make_fixture(tmp_path)
    frame = pd.read_parquet(chunk_path)
    frame.loc[0, "ingestion_run_id"] = "ingest-wrong"
    frame.to_parquet(chunk_path, index=False)

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Parent-child integrity"].status == "FAIL"
    assert "does not match parent document provenance" in results["Parent-child integrity"].details


def test_new_chunk_without_manifest_fails_provenance(tmp_path):
    data, doc, _, _ = make_fixture(tmp_path)
    (data / "manifests" / "chunking" / "chunk-run-1.json").unlink()

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Provenance"].status == "FAIL"
    assert "missing chunking manifest" in results["Provenance"].details


def test_mismatched_chunk_manifest_fails_provenance(tmp_path):
    data, doc, _, _ = make_fixture(tmp_path)
    path = data / "manifests" / "chunking" / "chunk-run-1.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["input_documents"]["document_ids"] = ["another-document"]
    path.write_text(json.dumps(manifest), encoding="utf-8")

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Provenance"].status == "FAIL"
    assert "input lineage mismatch" in results["Provenance"].details


def test_historical_chunks_without_ingestion_lineage_are_incomplete(tmp_path):
    data, doc, chunk_path, _ = make_fixture(tmp_path)
    frame = pd.read_parquet(chunk_path).drop(columns=["ingestion_run_id"])
    frame.to_parquet(chunk_path, index=False)
    (data / "manifests" / "chunking" / "chunk-run-1.json").unlink()

    results = by_name(verify_lineage(doc["document_id"], data))

    assert results["Parent-child integrity"].status == "INCOMPLETE"
    assert results["Provenance"].status == "INCOMPLETE"
