import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from prompt2pages.reproducibility import (
    fineweb_document_partition,
    partition_provenance,
)
from prompt2pages.schemas import DocumentRecord, stable_document_id

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs" / "fineweb-partition-v1.yaml"


@pytest.fixture
def config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def assign(document_id, split):
    return fineweb_document_partition(
        document_id,
        namespace=split["namespace"],
        seed_threshold_numerator=split["seed_threshold_numerator"],
        seed_threshold_denominator=split["seed_threshold_denominator"],
    )


def test_partition_is_deterministic_and_matches_reference(config):
    document_id = stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", "source-1", "text")
    split = config["split"]
    expected_input = b"prompt2pages:fineweb:split:v1\0" + document_id.encode("utf-8")
    value = int.from_bytes(hashlib.sha256(expected_input).digest(), "big", signed=False)
    threshold = (1 << 256) // 5
    expected = "seed" if value < threshold else "evaluation"

    assert assign(document_id, split) == expected
    assert assign(document_id, split) == assign(document_id, split)


def test_namespace_is_part_of_hash_input(config):
    document_id = "a" * 64
    split = config["split"]
    changed = {**split, "namespace": "another:protocol"}
    original_bytes = split["namespace"].encode() + b"\0" + document_id.encode()
    changed_bytes = changed["namespace"].encode() + b"\0" + document_id.encode()
    assert hashlib.sha256(original_bytes).digest() != hashlib.sha256(changed_bytes).digest()
    assert assign(document_id, changed) == (
        "seed" if int.from_bytes(hashlib.sha256(changed_bytes).digest(), "big") < (1 << 256) // 5 else "evaluation"
    )


def test_unicode_identifier_is_deterministic_when_schema_permits_it(config):
    # The canonical ID is a SHA-256 hex string; Unicode is invalid at the schema boundary.
    # Exercise Unicode encoding through the namespace, which is protocol text.
    split = {**config["split"], "namespace": "prompt2pages:café:v1"}
    document_id = stable_document_id("來源", "sample-10BT", "id-雪", "text")
    assert assign(document_id, split) in {"seed", "evaluation"}
    assert assign(document_id, split) == assign(document_id, split)


@pytest.mark.parametrize("value", [None, "", 123, "A" * 64, "g" * 64, "a" * 63])
def test_invalid_document_ids_fail_clearly(config, value):
    with pytest.raises((TypeError, ValueError), match="document_id"):
        assign(value, config["split"])


def test_order_and_batch_boundaries_do_not_change_assignments(config):
    ids = [stable_document_id("fw", "sample-10BT", f"source-{i}", f"text-{i}") for i in range(120)]
    expected = {doc_id: assign(doc_id, config["split"]) for doc_id in ids}
    reordered = list(reversed(ids))
    batched = [reordered[:7], reordered[7:61], reordered[61:]]
    actual = {doc_id: assign(doc_id, config["split"]) for batch in batched for doc_id in batch}
    assert actual == expected


def test_partition_is_stable_across_subprocesses(config):
    document_id = stable_document_id("fw", "sample-10BT", "subprocess-id", "text")
    split = config["split"]
    code = (
        "from prompt2pages.reproducibility import fineweb_document_partition; "
        f"print(fineweb_document_partition({document_id!r}, namespace={split['namespace']!r}, "
        f"seed_threshold_numerator={split['seed_threshold_numerator']!r}, "
        f"seed_threshold_denominator={split['seed_threshold_denominator']!r}))"
    )
    env = {**os.environ, "PYTHONHASHSEED": "random", "PYTHONPATH": str(ROOT / "src")}
    outputs = [subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip() for _ in range(2)]
    assert outputs[0] == outputs[1] == assign(document_id, split)


def test_threshold_boundary_semantics(config, monkeypatch):
    split = config["split"]
    threshold = (1 << 256) // 5

    class Digest:
        def __init__(self, value):
            self.value = value

        def digest(self):
            return self.value.to_bytes(32, "big")

    monkeypatch.setattr("prompt2pages.reproducibility.hashlib.sha256", lambda _: Digest(threshold - 1))
    assert assign("a" * 64, split) == "seed"
    monkeypatch.setattr("prompt2pages.reproducibility.hashlib.sha256", lambda _: Digest(threshold))
    assert assign("a" * 64, split) == "evaluation"


def test_provenance_is_manifest_ready_and_pinned(config):
    provenance = partition_provenance(config["dataset"], config["split"])
    assert provenance["dataset_revision"] == "9bb295ddab0e05d785b879661af7260fed5140fc"
    assert provenance["split"]["namespace"] == "prompt2pages:fineweb:split:v1"
    assert provenance["split"]["selection_policy"] == "first_unique_documents_in_pinned_stream"
    assert provenance["stream_config"] == {
        "streaming": True,
        "random_seed": 42,
        "shuffle_buffer_size": 10000,
        "batch_size": 1000,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("namespace", "another:protocol"),
        ("seed_threshold_numerator", 2),
        ("seed_threshold_denominator", 9),
        ("selection_policy", "random_sample"),
    ],
)
def test_v1_provenance_rejects_incompatible_frozen_settings(config, key, value):
    split = {**config["split"], key: value}
    with pytest.raises(ValueError, match="incompatible settings for partition protocol v1"):
        partition_provenance(config["dataset"], split)


@pytest.mark.parametrize("key", ["streaming", "random_seed", "shuffle_buffer_size", "batch_size"])
def test_provenance_rejects_missing_stream_configuration(config, key):
    dataset = {**config["dataset"]}
    del dataset[key]
    with pytest.raises(ValueError, match=key):
        partition_provenance(dataset, config["split"])


def test_partition_assignment_is_unchanged_by_provenance_hardening(config):
    document_id = stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", "source-1", "text")
    expected_input = b"prompt2pages:fineweb:split:v1\0" + document_id.encode("utf-8")
    hash_value = int.from_bytes(hashlib.sha256(expected_input).digest(), "big", signed=False)
    expected = "seed" if hash_value < (1 << 256) // 5 else "evaluation"
    assert assign(document_id, config["split"]) == expected


def test_existing_document_and_chunk_schemas_do_not_require_partition(config):
    source = {"id": "legacy-id", "text": "historical"}
    document = DocumentRecord.from_fineweb(
        source, source="HuggingFaceFW/fineweb", dataset_config="sample-10BT"
    )
    assert "partition" not in document.to_dict()
    assert document.document_id == stable_document_id(
        "HuggingFaceFW/fineweb", "sample-10BT", "legacy-id", "historical"
    )
    assert config["split"]["protocol_version"] == "v1"
