import json
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from prompt2pages.collect_evaluation_partition import collect_evaluation_partition
from prompt2pages.reproducibility import fineweb_document_partition
from prompt2pages.schemas import stable_document_id

ROOT = Path(__file__).parents[1]
BASE = yaml.safe_load((ROOT / "configs/fineweb-partition-v1.yaml").read_text(encoding="utf-8"))


def config(target=5):
    return dict(BASE["dataset"]), {**BASE["split"], "evaluation_target_documents": target}


def row(index):
    return {"id": f"source-{index}", "text": f"synthetic document {index}", "url": f"https://example.test/{index}"}


def partition(item, split):
    document_id = stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", item["id"], item["text"])
    return fineweb_document_partition(document_id, namespace=split["namespace"],
                                      seed_threshold_numerator=split["seed_threshold_numerator"],
                                      seed_threshold_denominator=split["seed_threshold_denominator"])


def mixed_stream(split, evaluation_target, *, duplicate=False):
    result, eval_rows = [], []
    index = 0
    while len(eval_rows) < evaluation_target:
        item = row(index)
        index += 1
        if partition(item, split) == "evaluation":
            eval_rows.append(item)
            result.append(item)
        else:
            result.append(item)
    if duplicate:
        result.insert(3, eval_rows[0])
    return result, eval_rows


def manifest_path(root, run_id):
    return root / "manifests" / f"fineweb-eval-50k-a3-{run_id}.json"


def test_evaluation_selection_excludes_seed_keeps_encounter_order_and_reconciles(tmp_path):
    dataset, split = config(5)
    stream, expected = mixed_stream(split, 5, duplicate=True)
    result = collect_evaluation_partition(dataset, split, run_id="ordered", output_root=tmp_path,
                                          stream_factory=lambda _: iter(stream))
    frame = pd.read_parquet(result["outputs"]["documents"])
    actual_ids = frame["document_id"].tolist()
    expected_ids = [stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", x["id"], x["text"])
                    for x in expected]
    assert actual_ids == expected_ids
    assert result["status"] == "completed"
    assert result["selected_documents"] == result["persisted_documents"] == result["unique_document_ids"] == 5
    assert result["duplicate_documents_skipped"] == 1
    assert result["seed_partition_records_skipped"] > 0
    assert result["batch_count"] == 1
    batch = result["batches"][0]
    raw_rows = [json.loads(line) for line in Path(batch["outputs"]["raw_source_records"]).read_text().splitlines()]
    assert [item["id"] for item in raw_rows] == [item["id"] for item in expected]
    assert batch["sha256"]["documents"] and batch["sha256"]["raw_source_records"]
    assert result["throughput"]["numerator"] == "unique evaluation documents persisted"
    assert result["throughput"]["denominator"] == "successful completing attempt elapsed seconds"


def test_exact_50000_unique_records_in_50_batches(tmp_path):
    dataset, split = config(50_000)
    stream, expected = mixed_stream(split, 50_000)
    result = collect_evaluation_partition(dataset, split, run_id="fifty-k", output_root=tmp_path,
                                          stream_factory=lambda _: iter(stream))
    frame = pd.read_parquet(result["outputs"]["documents"])
    assert result["batch_count"] == len(result["batches"]) == 50
    assert [entry["persisted_documents"] for entry in result["batches"]] == [1000] * 50
    assert len(frame) == frame.document_id.nunique() == 50_000
    expected_ids = [stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", x["id"], x["text"])
                    for x in expected]
    assert frame.document_id.tolist() == expected_ids
    manifest = json.loads(manifest_path(tmp_path, "fifty-k").read_text())
    assert manifest["target_selected_documents"] == 50_000
    assert manifest["successful_selection_stream_records_examined"] == manifest["stream_records_examined"]
    assert manifest["artifact_sha256"]["documents"] and manifest["artifact_sha256"]["source_records"]


def test_interrupted_run_replays_prefix_and_records_failed_attempt_separately(tmp_path):
    dataset, split = config(2000)
    stream, expected = mixed_stream(split, 2000)

    def interrupted(_):
        selected = 0
        for item in stream:
            yield item
            if partition(item, split) == "evaluation":
                selected += 1
                if selected == 1000:
                    raise RuntimeError("synthetic interruption")

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        collect_evaluation_partition(dataset, split, run_id="resume", output_root=tmp_path,
                                     stream_factory=interrupted)
    failed = json.loads(manifest_path(tmp_path, "resume").read_text())
    assert failed["status"] == "failed"
    assert failed["attempts"][0]["status"] == "failed"
    assert failed["attempts"][0]["documents_persisted"] == 1000
    resumed = collect_evaluation_partition(dataset, split, run_id="resume", output_root=tmp_path,
                                           stream_factory=lambda _: iter(stream))
    frame = pd.read_parquet(resumed["outputs"]["documents"])
    expected_ids = [stable_document_id("HuggingFaceFW/fineweb", "sample-10BT", x["id"], x["text"])
                    for x in expected]
    assert frame.document_id.tolist() == expected_ids
    assert resumed["attempts"][0]["status"] == "failed"
    assert resumed["attempts"][1]["status"] == "completed"
    assert resumed["successful_selection_stream_records_examined"] == resumed["attempts"][1]["stream_records_examined"]


def test_complete_committed_batches_reconcile_without_reopening_stream(tmp_path):
    dataset, split = config(3)
    stream, _ = mixed_stream(split, 3)
    original = collect_evaluation_partition(dataset, split, run_id="offline", output_root=tmp_path,
                                            stream_factory=lambda _: iter(stream))
    manifest_path(tmp_path, "offline").write_text(json.dumps({**original, "status": "failed"}))
    result = collect_evaluation_partition(dataset, split, run_id="offline", output_root=tmp_path,
                                          stream_factory=lambda _: pytest.fail("must recover offline"))
    assert result["status"] == "completed"
    assert result["retry_encountered_existing_batches"] is True
    assert result["artifact_sha256"] == original["artifact_sha256"]


def test_live_lock_and_existing_output_collisions_fail_closed(tmp_path):
    dataset, split = config(1)
    lock = tmp_path / "manifests" / "fineweb-eval-50k-a3-locked.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "token": "owner"}))
    with pytest.raises(FileExistsError, match="already being collected"):
        collect_evaluation_partition(dataset, split, run_id="locked", output_root=tmp_path,
                                     stream_factory=lambda _: pytest.fail("lock must prevent stream open"))

    output = tmp_path / "processed" / "fineweb-eval-50k-a3-collision"
    output.mkdir(parents=True)
    (output / "keep.txt").write_text("preserve")
    with pytest.raises(FileExistsError, match="output path already exists"):
        collect_evaluation_partition(dataset, split, run_id="collision", output_root=tmp_path,
                                     stream_factory=lambda _: pytest.fail("collision must prevent stream open"))
    assert (output / "keep.txt").read_text() == "preserve"


def test_failed_attempt_retains_committed_batch_and_failure_reason(tmp_path):
    dataset, split = config(2000)
    stream, _ = mixed_stream(split, 2000)

    def broken(_):
        selected = 0
        for item in stream:
            yield item
            selected += partition(item, split) == "evaluation"
            if selected == 1000:
                raise OSError("synthetic source failure")

    with pytest.raises(OSError, match="synthetic source failure"):
        collect_evaluation_partition(dataset, split, run_id="failed", output_root=tmp_path,
                                     stream_factory=broken)
    manifest = json.loads(manifest_path(tmp_path, "failed").read_text())
    attempt = manifest["attempts"][0]
    assert attempt["failure_stage"] == "stream_open_and_selection"
    assert "synthetic source failure" in attempt["failure_reason"]
    assert attempt["artifacts_committed"] is True
    assert manifest["persisted_documents"] == 1000

