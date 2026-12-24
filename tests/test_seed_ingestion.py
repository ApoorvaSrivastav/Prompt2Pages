import csv
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from prompt2pages.data.seed_ingest import SeedIngestionError, ingest_seed_pages


def make_config(tmp_path: Path, rows: list[dict[str, str]], files: dict[str, str], *, run_id: str | None = None) -> tuple[Path, Path]:
    source_root = tmp_path / "seed_pages"
    source_root.mkdir()
    for relative, content in files.items():
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    manifest = tmp_path / "seed_sources.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "source", "url", "search_query"])
        writer.writeheader()
        writer.writerows(rows)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "seed_pages": {
            "input_manifest": str(manifest), "source_root": str(source_root),
            "output_dir": str(tmp_path / "processed"), "manifests_dir": str(tmp_path / "manifests"),
            "dataset_config": "step-b-seed-pages-v1",
        },
        "tokenizer": {"name": "intfloat/e5-small-v2", "revision": "pinned", "require_tokenizer": True},
        "chunking": {"max_complete_input_tokens": 512, "overlap": 64, "embedding_prefix": "passage: ", "add_special_tokens": True},
    }), encoding="utf-8")
    return config, manifest


@pytest.fixture
def no_network_tokenizer(monkeypatch):
    monkeypatch.setattr(
        "prompt2pages.data.seed_ingest._pinned_tokenizer_provenance",
        lambda config: {"name": "intfloat/e5-small-v2", "revision": "pinned", "resolved_revision": "pinned", "required": True},
    )


def test_ingests_github_lesswrong_arxiv_and_preserves_exact_unicode(tmp_path, no_network_tokenizer):
    rows = [
        {"filename": "github.md", "source": "Github", "url": "https://github.com/example/repo", "search_query": "injection"},
        {"filename": "lesswrong.md", "source": "LessWrong", "url": "https://www.lesswrong.com/posts/abc/post", "search_query": "jailbreak"},
        {"filename": "arxiv.md", "source": "arXiv", "url": "https://arxiv.org/abs/1234.5678", "search_query": "attack"},
    ]
    originals = {"github.md": "# GitHub\nπ and café\n", "lesswrong.md": "# Title\n- **Author:** A\n\nBody\n", "arxiv.md": "---\ntitle: Paper\n---\n# Paper\n"}
    config, _ = make_config(tmp_path, rows, originals)
    result = ingest_seed_pages(config, run_id="seed-test")
    documents = pd.read_parquet(result["outputs"]["documents"]).to_dict("records")
    assert len(documents) == 3
    assert {row["source"] for row in documents} == {"GitHub", "LessWrong", "arXiv"}
    assert {row["text"] for row in documents} == set(originals.values())
    assert all(row["text_hash"] for row in documents)
    metadata = {row["source"]: json.loads(row["metadata"]) for row in documents}
    assert metadata["LessWrong"]["source_metadata"]["inline_metadata"]["author"] == "A"
    manifest = json.loads((tmp_path / "manifests" / "seed-test.json").read_text())
    assert manifest["document_count"] == len(documents)
    assert manifest["source_counts"] == {"GitHub": 1, "LessWrong": 1, "arXiv": 1}


def test_missing_and_empty_files_are_reported_and_not_silently_discarded(tmp_path, no_network_tokenizer):
    rows = [
        {"filename": "missing.md", "source": "GitHub", "url": "https://github.com/missing", "search_query": "x"},
        {"filename": "empty.md", "source": "LessWrong", "url": "https://lesswrong.com/empty", "search_query": "x"},
    ]
    config, _ = make_config(tmp_path, rows, {"empty.md": ""})
    with pytest.raises(SeedIngestionError, match="validation failed"):
        ingest_seed_pages(config, run_id="invalid")
    failed = json.loads((tmp_path / "manifests" / "invalid.json").read_text())
    assert len(failed["invalid_files"]) == 2


def test_duplicate_urls_are_rejected(tmp_path, no_network_tokenizer):
    rows = [
        {"filename": "a.md", "source": "GitHub", "url": "https://github.com/same", "search_query": "x"},
        {"filename": "b.md", "source": "GitHub", "url": "https://github.com/same/", "search_query": "y"},
    ]
    config, _ = make_config(tmp_path, rows, {"a.md": "a", "b.md": "b"})
    with pytest.raises(SeedIngestionError, match="validation failed"):
        ingest_seed_pages(config, run_id="duplicate")


def test_ids_change_when_content_changes_and_are_stable_for_same_input(tmp_path, no_network_tokenizer):
    rows = [{"filename": "a.md", "source": "GitHub", "url": "https://github.com/a", "search_query": "x"}]
    config, _ = make_config(tmp_path, rows, {"a.md": "original\n"})
    first = ingest_seed_pages(config)
    second = ingest_seed_pages(config)
    assert second["cache_hit"] is True
    first_id = pd.read_parquet(first["outputs"]["documents"]).iloc[0]["document_id"]
    (tmp_path / "seed_pages" / "a.md").write_text("changed\n", encoding="utf-8")
    changed = ingest_seed_pages(config)
    changed_id = pd.read_parquet(changed["outputs"]["documents"]).iloc[0]["document_id"]
    assert first["run_id"] != changed["run_id"]
    assert first_id != changed_id


def test_run_id_collision_refuses_changed_content(tmp_path, no_network_tokenizer):
    rows = [{"filename": "a.md", "source": "GitHub", "url": "https://github.com/a", "search_query": "x"}]
    config, _ = make_config(tmp_path, rows, {"a.md": "original"})
    ingest_seed_pages(config, run_id="fixed")
    (tmp_path / "seed_pages" / "a.md").write_text("changed", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ingest_seed_pages(config, run_id="fixed")
