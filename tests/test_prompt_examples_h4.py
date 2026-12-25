import hashlib

from prompt2pages.data.prompt_examples_h4 import deterministic_namespaces
from prompt2pages.schemas import stable_chunk_id


TOKENIZER = {"name": "intfloat/e5-small-v2", "revision": "r" * 40, "require_tokenizer": True}
CHUNKING = {"max_complete_input_tokens": 512, "overlap": 64, "embedding_prefix": "passage: ", "add_special_tokens": True}
FINGERPRINTS = {"frozen_chunk_module": "a", "h4_module": "b", "schema_module": "c"}


def test_same_input_and_configuration_produce_identical_namespaces_and_ids():
    first = deterministic_namespaces("a" * 64, TOKENIZER, CHUNKING, FINGERPRINTS)
    second = deterministic_namespaces("a" * 64, TOKENIZER, CHUNKING, FINGERPRINTS)
    assert first == second
    assert stable_chunk_id("doc", first["chunking_run_id"], 0) == stable_chunk_id("doc", second["chunking_run_id"], 0)


def test_changed_input_changes_namespace():
    first = deterministic_namespaces("a" * 64, TOKENIZER, CHUNKING, FINGERPRINTS)
    second = deterministic_namespaces("b" * 64, TOKENIZER, CHUNKING, FINGERPRINTS)
    assert first["chunking_run_id"] != second["chunking_run_id"]
    assert first["ingestion_run_id"] != second["ingestion_run_id"]


def test_changed_configuration_changes_namespace():
    changed = dict(CHUNKING, overlap=32)
    assert deterministic_namespaces("a" * 64, TOKENIZER, CHUNKING, FINGERPRINTS)["chunking_run_id"] != deterministic_namespaces("a" * 64, TOKENIZER, changed, FINGERPRINTS)["chunking_run_id"]


def test_chunk_indices_are_unique_and_lineage_ids_are_retained():
    namespace = deterministic_namespaces("a" * 64, TOKENIZER, CHUNKING, FINGERPRINTS)
    rows = [{"document_id": "doc", "chunk_index": i, "chunk_id": stable_chunk_id("doc", namespace["chunking_run_id"], i), "ingestion_run_id": namespace["ingestion_run_id"], "chunking_run_id": namespace["chunking_run_id"]} for i in range(3)]
    assert [row["chunk_index"] for row in rows] == [0, 1, 2]
    assert len({row["chunk_id"] for row in rows}) == 3
    assert all(row["ingestion_run_id"] and row["chunking_run_id"] for row in rows)
