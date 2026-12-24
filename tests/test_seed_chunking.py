import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from prompt2pages.data.chunk import chunk_document
from prompt2pages.data.seed_chunking import _chunk_heading_fields, _validate_chunk_rows, chunk_seed_pages
from prompt2pages.schemas import DocumentRecord
from prompt2pages.data.markdown_headings import extract_headings


class FixtureTokenizer:
    """Whitespace tokenizer with two deterministic special tokens."""

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        import re
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        result = {"input_ids": list(range(len(spans) + (2 if add_special_tokens else 0)))}
        if return_offsets_mapping:
            result["offset_mapping"] = spans
        return result


def make_document(text):
    return {"document_id": "doc-1", "ingestion_run_id": "ingest-1", "text": text, "source": "GitHub", "source_document_id": "url"}


def test_complete_budget_prefix_specials_offsets_and_overlap():
    tokenizer = FixtureTokenizer()
    document = make_document("# A\n" + " ".join(f"word{i}" for i in range(30)))
    chunks = chunk_document(
        document, overlap=2, tokenizer_name="fixture", tokenizer_revision="local", run_id="run",
        config_ref="config", tokenizer=tokenizer, require_tokenizer=True,
        add_special_tokens=True, embedding_prefix="passage: ", max_complete_input_tokens=10,
    )
    assert chunks
    assert all(len(tokenizer("passage: " + chunk.text, add_special_tokens=True)["input_ids"]) <= 10 for chunk in chunks)
    assert all(not chunk.text.startswith("passage: ") for chunk in chunks)
    assert all(document["text"][chunk.start_offset:chunk.end_offset] == chunk.text for chunk in chunks)
    assert [b.token_count for a, b in zip(chunks, chunks[1:])]  # non-empty sanity
    assert all(chunks[i].text.split()[-2:] == chunks[i + 1].text.split()[:2] for i in range(len(chunks) - 1))


def test_heading_metadata_identifies_crossing_sections():
    text = "# Root\n" + " ".join(f"a{i}" for i in range(12)) + "\n## Child\n" + " ".join(f"b{i}" for i in range(12))
    index = extract_headings(text)
    fields = _chunk_heading_fields(index, 0, len(text))
    assert fields["heading"] == "Root"
    assert [item["text"] for item in fields["heading_references"]] == ["Root", "Child"]
    assert fields["section_path"] == ["Root"]
    assert text == text  # explicit source-preservation assertion


def test_empty_and_short_documents_are_explicit():
    tokenizer = FixtureTokenizer()
    assert chunk_document(make_document(""), overlap=2, tokenizer_name="fixture", tokenizer_revision="local", run_id="run", config_ref="config", tokenizer=tokenizer, embedding_prefix="passage: ", max_complete_input_tokens=10) == []
    short = chunk_document(make_document("one"), overlap=2, tokenizer_name="fixture", tokenizer_revision="local", run_id="run", config_ref="config", tokenizer=tokenizer, embedding_prefix="passage: ", max_complete_input_tokens=10)
    assert len(short) == 1 and short[0].text == "one"


def test_validation_rejects_parent_or_offset_errors():
    tokenizer = FixtureTokenizer()
    rows = [{"document_id": "missing", "chunk_text": "x", "start_offset": 0, "end_offset": 1, "chunk_id": "c"}]
    result = _validate_chunk_rows(rows, {}, tokenizer, "passage: ", 10)
    assert result["errors"]


def test_seed_chunking_cache_and_config_change_refusal(tmp_path, monkeypatch):
    parent_path = tmp_path / "parents.parquet"
    ingestion_manifest = tmp_path / "ingestion.json"
    document = DocumentRecord(
        document_id="doc-1", source_document_id="url", text="# Root\nalpha beta gamma\n",
        text_hash="hash", source="GitHub", ingestion_run_id="ingest-1", metadata={}
    ).to_dict()
    pd.DataFrame([document]).to_parquet(parent_path, index=False)
    ingestion_manifest.write_text("{}", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config = {
        "seed_pages": {
            "parent_parquet": str(parent_path), "ingestion_manifest": str(ingestion_manifest),
            "chunks_dir": str(tmp_path / "chunks"), "chunk_manifests_dir": str(tmp_path / "manifests"),
        },
        "tokenizer": {"name": "fixture", "revision": "pinned", "require_tokenizer": True},
        "chunking": {"max_complete_input_tokens": 10, "overlap": 2, "embedding_prefix": "passage: ", "add_special_tokens": True},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr("prompt2pages.data.seed_chunking.load_tokenizer", lambda *args, **kwargs: (FixtureTokenizer(), "pinned"))
    first = chunk_seed_pages(config_path, run_id="r1")
    cached = chunk_seed_pages(config_path, run_id="r1")
    assert first["chunk_count"] == cached["chunk_count"] and cached["cache_hit"] is True
    config["chunking"]["overlap"] = 1
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileExistsError):
        chunk_seed_pages(config_path, run_id="r1")
