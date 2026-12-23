import json
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from prompt2pages.data.collect_seed_partition import collect_seed_partition
from prompt2pages.reproducibility import fineweb_document_partition
from prompt2pages.schemas import stable_document_id

ROOT = Path(__file__).parents[1]
BASE_CONFIG = yaml.safe_load((ROOT / "configs/fineweb-partition-v1.yaml").read_text(encoding="utf-8"))


def collection_config(target=5, batch_size=2):
    dataset = {**BASE_CONFIG["dataset"], "batch_size": batch_size}
    split = {
        **BASE_CONFIG["split"],
        "seed_target_documents": target,
        "evaluation_target_documents": target * 10,
    }
    return dataset, split


def row_for(source_id):
    return {"id": source_id, "text": f"body for {source_id}", "url": f"https://example.test/{source_id}"}


def partition(row, split):
    document_id = stable_document_id(
        "HuggingFaceFW/fineweb", "sample-10BT", row.get("id"), row["text"]
    )
    return fineweb_document_partition(
        document_id,
        namespace=split["namespace"],
        seed_threshold_numerator=split["seed_threshold_numerator"],
        seed_threshold_denominator=split["seed_threshold_denominator"],
    )


def make_stream(split, seed_count, evaluation_count=5, duplicate_seed=False):
    seeds = []
    candidate = 0
    while len(seeds) < seed_count:
        row = row_for(f"seed-source-{candidate}")
        candidate += 1
        if partition(row, split) == "seed":
            seeds.append(row)
    evaluations = []
    while len(evaluations) < evaluation_count:
        row = row_for(f"eval-source-{candidate}")
        candidate += 1
        if partition(row, split) == "evaluation":
            evaluations.append(row)
    ordered = []
    for index, seed in enumerate(seeds):
        ordered.append(seed)
        if index < len(evaluations):
            ordered.append(evaluations[index])
    ordered.extend(evaluations[len(seeds):])
    if duplicate_seed and seeds:
        ordered.insert(2, seeds[0])
    return ordered, seeds


def manifest_path(root, run_id):
    return root / "manifests" / f"fineweb-seed-5k-{run_id}.json"


def test_collects_exact_unique_seed_ids_and_reconciles_batches(tmp_path):
    dataset, split = collection_config()
    stream, _ = make_stream(split, seed_count=8, evaluation_count=6, duplicate_seed=True)
    result = collect_seed_partition(
        dataset, split, run_id="synthetic", output_root=tmp_path,
        stream_factory=lambda _: iter(stream),
    )

    output = pd.read_parquet(result["outputs"]["documents"])
    assert result["status"] == "completed"
    assert result["selected_documents"] == result["persisted_documents"] == 5
    assert result["duplicate_documents_skipped"] == 1
    assert len(output) == output.document_id.nunique() == 5
    assert [(batch["persisted_documents"]) for batch in result["batches"]] == [2, 2, 1]
    assert result["batch_count"] == 3
    assert all(
        fineweb_document_partition(
            document_id,
            namespace=split["namespace"],
            seed_threshold_numerator=split["seed_threshold_numerator"],
            seed_threshold_denominator=split["seed_threshold_denominator"],
        ) == "seed"
        for document_id in output.document_id
    )
    assert result["artifact_sha256"]["documents"]
    assert result["stream_records_examined"] >= result["selected_documents"]
    assert json.loads(manifest_path(tmp_path, "synthetic").read_text())["persisted_documents"] == 5


def test_collects_exact_5000_unique_seed_documents_in_five_batches(tmp_path):
    dataset, split = collection_config(target=5000, batch_size=1000)
    stream, _ = make_stream(split, seed_count=5001, evaluation_count=10)
    result = collect_seed_partition(
        dataset, split, run_id="synthetic-5000", output_root=tmp_path,
        stream_factory=lambda _: iter(stream),
    )
    output = pd.read_parquet(result["outputs"]["documents"])
    assert result["selected_documents"] == result["persisted_documents"] == 5000
    assert result["batch_count"] == 5
    assert [batch["persisted_documents"] for batch in result["batches"]] == [1000] * 5
    assert len(output) == output.document_id.nunique() == 5000
    assert result["stream_records_examined"] > 5000


def test_completed_run_is_cached_without_reopening_stream(tmp_path):
    dataset, split = collection_config(target=3, batch_size=2)
    stream, _ = make_stream(split, seed_count=5, evaluation_count=5)
    collect_seed_partition(
        dataset, split, run_id="cached", output_root=tmp_path,
        stream_factory=lambda _: iter(stream),
    )
    cached = collect_seed_partition(
        dataset, split, run_id="cached", output_root=tmp_path,
        stream_factory=lambda _: pytest.fail("completed cache must not reopen FineWeb"),
    )
    assert cached["cache_hit"] is True
    assert cached["persisted_documents"] == 3


def test_incomplete_run_resumes_by_replaying_and_skipping_committed_ids(tmp_path):
    dataset, split = collection_config(target=5, batch_size=2)
    stream, expected_seeds = make_stream(split, seed_count=8, evaluation_count=6, duplicate_seed=True)

    def interrupted(_):
        yield from stream[:4]
        raise RuntimeError("synthetic interruption")

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        collect_seed_partition(
            dataset, split, run_id="resume", output_root=tmp_path, stream_factory=interrupted
        )
    incomplete = json.loads(manifest_path(tmp_path, "resume").read_text())
    assert incomplete["status"] == "failed"
    assert incomplete["persisted_documents"] == 2

    resumed = collect_seed_partition(
        dataset, split, run_id="resume", output_root=tmp_path,
        stream_factory=lambda _: iter(stream),
    )
    baseline_root = tmp_path / "baseline"
    baseline = collect_seed_partition(
        dataset, split, run_id="baseline", output_root=baseline_root,
        stream_factory=lambda _: iter(stream),
    )
    resumed_ids = set(pd.read_parquet(resumed["outputs"]["documents"]).document_id)
    baseline_ids = set(pd.read_parquet(baseline["outputs"]["documents"]).document_id)
    expected_ids = {
        stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", row["id"], row["text"])
        for row in expected_seeds[:5]
    }
    assert resumed["status"] == "completed"
    assert resumed["resume_count"] == 1
    assert resumed["resume_records_replayed"] == 2
    assert resumed_ids == baseline_ids == expected_ids


def test_stream_exhaustion_marks_run_failed_not_completed(tmp_path):
    dataset, split = collection_config(target=5, batch_size=2)
    stream, _ = make_stream(split, seed_count=2, evaluation_count=1)
    with pytest.raises(RuntimeError, match="of 5 seed documents persisted"):
        collect_seed_partition(
            dataset, split, run_id="short", output_root=tmp_path,
            stream_factory=lambda _: iter(stream),
        )
    manifest = json.loads(manifest_path(tmp_path, "short").read_text())
    assert manifest["status"] == "failed"
    assert manifest["persisted_documents"] == 2


def test_run_id_collision_fails_without_overwriting(tmp_path):
    dataset, split = collection_config(target=1, batch_size=1)
    processed = tmp_path / "processed" / "fineweb-seed-5k-collision"
    processed.mkdir(parents=True)
    sentinel = processed / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        collect_seed_partition(
            dataset, split, run_id="collision", output_root=tmp_path,
            stream_factory=lambda _: iter(()),
        )
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_orphaned_committed_batches_are_reconciled_without_stream_replay(tmp_path):
    dataset, split = collection_config(target=3, batch_size=2)
    stream, _ = make_stream(split, seed_count=5, evaluation_count=2)
    original = collect_seed_partition(
        dataset, split, run_id="recover", output_root=tmp_path,
        stream_factory=lambda _: iter(stream),
    )
    path = manifest_path(tmp_path, "recover")
    manifest = json.loads(path.read_text())
    manifest.update({"status": "failed", "batches": [], "persisted_documents": 0})
    path.write_text(json.dumps(manifest), encoding="utf-8")

    recovered = collect_seed_partition(
        dataset, split, run_id="recover", output_root=tmp_path,
        stream_factory=lambda _: pytest.fail("all committed batches should reconcile offline"),
    )
    assert recovered["status"] == "completed"
    assert recovered["recovered_from_committed_batches"] is True
    assert "error" not in recovered
    assert "error" not in recovered
    assert recovered["artifact_sha256"]["documents"] == original["artifact_sha256"]["documents"]


def test_live_run_lock_prevents_same_run_concurrency(tmp_path):
    dataset, split = collection_config(target=1, batch_size=1)
    lock = tmp_path / "manifests" / "fineweb-seed-5k-locked.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "token": "another-process"}), encoding="utf-8")
    with pytest.raises(FileExistsError, match="already being collected"):
        collect_seed_partition(
            dataset, split, run_id="locked", output_root=tmp_path,
            stream_factory=lambda _: pytest.fail("locked run must not open a stream"),
        )
