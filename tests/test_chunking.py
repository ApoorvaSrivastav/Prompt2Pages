from prompt2pages.data.chunk import chunk_document

class SimpleTokenizer:
    def __call__(self,text,**kwargs):
        import re
        matches=list(re.finditer(r"\S+",text))
        return {"offset_mapping":[(m.start(),m.end()) for m in matches],"input_ids":list(range(len(matches)))}

def test_offsets_overlap_and_ids():
    doc={"document_id":"d","ingestion_run_id":"ingest-1","text":"aa bb cc dd"}
    cs=chunk_document(doc,chunk_size=2,overlap=1,tokenizer_name="simple",run_id="r",config_ref="c",tokenizer=SimpleTokenizer())
    assert [c.text for c in cs]==["aa bb","bb cc","cc dd"]
    assert all(doc["text"][c.start_offset:c.end_offset]==c.text for c in cs)
    assert [c.chunk_index for c in cs]==[0,1,2]
    assert cs[0].chunk_id!=chunk_document(doc,chunk_size=2,overlap=1,tokenizer_name="simple",run_id="other",config_ref="c",tokenizer=SimpleTokenizer())[0].chunk_id

def test_empty_and_short():
    args=dict(chunk_size=4,overlap=1,tokenizer_name="simple",run_id="r",config_ref="c",tokenizer=SimpleTokenizer())
    assert not chunk_document({"document_id":"d","ingestion_run_id":"i","text":""},**args)
    assert len(chunk_document({"document_id":"d","ingestion_run_id":"i","text":"one two"},**args))==1

def test_run_lineage_for_multiple_documents_and_rechunking():
    docs = [
        {"document_id": "d1", "ingestion_run_id": "ingest-a", "text": "one two three"},
        {"document_id": "d2", "ingestion_run_id": "ingest-a", "text": "four five six"},
    ]
    first_run = [
        c for doc in docs
        for c in chunk_document(doc, chunk_size=2, overlap=0, tokenizer_name="simple", run_id="chunk-a", config_ref="a", tokenizer=SimpleTokenizer())
    ]
    rechunked = chunk_document(
        docs[0], chunk_size=3, overlap=0, tokenizer_name="simple", run_id="chunk-b", config_ref="b", tokenizer=SimpleTokenizer()
    )
    assert {c.ingestion_run_id for c in first_run} == {"ingest-a"}
    assert {c.document_id for c in first_run} == {"d1", "d2"}
    assert {c.chunking_run_id for c in first_run} == {"chunk-a"}
    assert all(c.add_special_tokens is False for c in first_run)
    assert all(c.ingestion_run_id == "ingest-a" and c.chunking_run_id == "chunk-b" for c in rechunked)
    first_ids = {c.chunk_id for c in first_run if c.document_id == "d1"}
    assert first_ids.isdisjoint({c.chunk_id for c in rechunked})

def test_chunking_rejects_missing_historical_ingestion_id():
    import pytest

    with pytest.raises(ValueError, match="no ingestion_run_id"):
        chunk_document({"document_id": "legacy", "text": "one"}, chunk_size=2, overlap=0, tokenizer_name="simple", run_id="r", config_ref="c", tokenizer=SimpleTokenizer())

def test_chunking_cli_writes_run_manifest_for_multiple_inputs(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import yaml
    import pandas as pd
    from prompt2pages.data import chunk as chunk_module
    from prompt2pages.data.inspect_document import inspect
    from prompt2pages.data.verify_lineage import verify_lineage
    from prompt2pages.schemas import DocumentRecord

    root = tmp_path / "data"
    source = root / "processed" / "combined" / "documents.parquet"
    output = root / "chunks" / "chunks.parquet"
    config_path = tmp_path / "config.yaml"
    docs = []
    for run_id, source_id, text in [("ingest-a", "source-a", "alpha beta"), ("ingest-b", "source-b", "gamma delta")]:
        raw = {"id": source_id, "text": text}
        document = DocumentRecord.from_fineweb(
            raw, source="HuggingFaceFW/fineweb", dataset_config="sample-10BT",
            dataset_revision="rev-1", ingestion_run_id=run_id,
        ).to_dict()
        docs.append(document)
        raw_path = root / "raw" / run_id / "source_records.jsonl"
        canonical_path = root / "processed" / run_id / "documents.parquet"
        manifest_path = root / "manifests" / f"{run_id}.json"
        for path in (raw_path, canonical_path, manifest_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
        pd.DataFrame([document]).to_parquet(canonical_path, index=False)
        manifest_path.write_text(json.dumps({
            "dataset_repository": "HuggingFaceFW/fineweb", "dataset_configuration": "sample-10BT",
            "dataset_revision": "rev-1", "ingestion_run_id": run_id,
            "outputs": {"raw_source_records": str(raw_path), "canonical_documents": str(canonical_path)},
        }), encoding="utf-8")
    source.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(docs).to_parquet(source, index=False)
    config = {
        "chunking": {"chunk_size": 2, "chunk_overlap": 0, "tokenizer_name": "simple"},
        "output": {"processed_dir": str(root / "processed"), "chunks_dir": str(root / "chunks"), "manifests_dir": str(root / "manifests")},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    original = chunk_module.chunk_document

    def deterministic(document, **kwargs):
        kwargs["tokenizer"] = SimpleTokenizer()
        return original(document, **kwargs)

    monkeypatch.setattr(chunk_module, "chunk_document", deterministic)
    argv = ["run_chunking", "--config", str(config_path), "--input", str(source), "--output", str(output), "--run-id", "cache-test"]
    monkeypatch.setattr(sys, "argv", argv)
    chunk_module.main()

    written = pd.read_parquet(output)
    manifest_path = next((root / "manifests" / "chunking").glob("*.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(written.ingestion_run_id) == {"ingest-a", "ingest-b"}
    assert set(written.chunking_run_id) == {manifest["chunking_run_id"]}
    assert manifest["input_documents"]["document_ids"] == [doc["document_id"] for doc in docs]
    assert manifest["ingestion_run_ids"] == ["ingest-a", "ingest-b"]
    assert manifest["status"] == "completed"
    assert manifest["chunk_count"] == len(written)
    results = {item.name: item for item in verify_lineage(docs[0]["document_id"], root)}
    assert all(item.status == "PASS" for item in results.values()), results
    inspect(str(source), str(output), docs[0]["document_id"])
    assert "ingestion_run_id" in capsys.readouterr().out
    chunk_module.main()
    assert "Reusing completed chunking run" in capsys.readouterr().out
    assert len(pd.read_parquet(output)) == len(written)
    config["chunking"]["chunk_overlap"] = 1
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    import pytest
    with pytest.raises(SystemExit):
        chunk_module.main()
    assert len(pd.read_parquet(output)) == len(written)
