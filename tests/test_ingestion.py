import json
from pathlib import Path

import pandas as pd
import pytest

from prompt2pages.data import ingest as ingestion

SHA = "a" * 40


class Stream(list):
    def shuffle(self, *, seed, buffer_size):
        self.shuffle_args = (seed, buffer_size)
        return self


def synthetic_rows(count):
    return Stream({"id": f"source-{i}", "text": f"document body {i}", "url": f"https://example.test/{i}"} for i in range(count))


def configure(monkeypatch, rows, revisions=None):
    calls = []
    monkeypatch.setattr(ingestion, "load_dataset", lambda *args, **kwargs: calls.append(kwargs) or rows)
    revision_calls = []
    resolver = lambda repository: revision_calls.append(repository) or SHA
    return calls, revision_calls, resolver


def test_5k_continuous_stream_batches_lineage_and_cache(tmp_path, monkeypatch):
    rows = synthetic_rows(5_000)
    calls, revision_calls, resolver = configure(monkeypatch, rows)
    frame_sizes = []
    original_dataframe = pd.DataFrame
    def observed_dataframe(data=None, *args, **kwargs):
        frame_sizes.append(len(data) if data is not None else 0)
        return original_dataframe(data, *args, **kwargs)
    monkeypatch.setattr(ingestion.pd, "DataFrame", observed_dataframe)
    output = tmp_path / "data"
    result = ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", None, 5_000, 42,
        str(output), run_id="five-k", shuffle_buffer_size=10_000, batch_size=1_000,
        revision_resolver=resolver)

    assert len(calls) == 1
    assert calls[0]["revision"] == SHA
    assert revision_calls == ["HuggingFaceFW/fineweb"]
    assert rows.shuffle_args == (42, 10_000)
    assert result["status"] == "completed"
    assert result["selected_count"] == result["persisted_count"] == 5_000
    batches = result["batches"]
    assert len(batches) == 5
    assert frame_sizes == [1_000] * 5  # prior batch rows are cleared after each write
    assert len({batch["batch_id"] for batch in batches}) == 5
    assert {batch["ingestion_run_id"] for batch in batches} == {"five-k"}
    assert {batch["dataset_revision"] for batch in batches} == {SHA}
    assert [(b["batch_ordinal_start"], b["batch_ordinal_end"]) for b in batches] == [
        (0, 999), (1000, 1999), (2000, 2999), (3000, 3999), (4000, 4999)]
    assert all(
        json.loads(Path(b["manifest"]).read_text(encoding="utf-8"))["dataset_revision"] == SHA
        for b in batches
    )
    combined = pd.read_parquet(result["outputs"]["canonical_documents"])
    assert len(combined) == combined.document_id.nunique() == 5_000
    assert set(combined.ingestion_run_id) == {"five-k"}
    assert combined.batch_id.nunique() == 5
    assert set(combined.dataset_revision) == {SHA}
    assert result["dataset_revision"] == SHA
    assert result["revision_resolved_at"]
    assert not any(key in result for key in ("raw", "canonical"))
    cached = ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", SHA, 5_000, 42,
        str(output), run_id="five-k", shuffle_buffer_size=10_000, batch_size=1_000,
        revision_resolver=lambda _: pytest.fail("pinned run should not resolve revision again"))
    assert cached["cache_hit"] is True


def test_revision_resolved_once_and_loader_pinned_for_legacy_1k_size(tmp_path, monkeypatch):
    rows = synthetic_rows(2)
    calls, revision_calls, resolver = configure(monkeypatch, rows)
    result = ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", None, 2, 123,
        str(tmp_path / "data"), run_id="small", shuffle_buffer_size=20, batch_size=1,
        revision_resolver=resolver)
    assert revision_calls == ["HuggingFaceFW/fineweb"]
    assert calls[0]["revision"] == SHA
    assert result["selected_count"] == 2
    assert len(result["batches"]) == 2
    # Existing downstream interface remains one combined canonical Parquet path.
    assert len(pd.read_parquet(result["outputs"]["canonical_documents"])) == 2


def test_short_final_batch_is_valid_and_cacheable(tmp_path, monkeypatch):
    _, _, resolver = configure(monkeypatch, synthetic_rows(3))
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  sample_size=3, seed=42, output_root=str(tmp_path / "data"), run_id="short-final",
                  batch_size=2, revision_resolver=resolver)
    result = ingestion.ingest(**kwargs)
    assert [(b["batch_ordinal_start"], b["batch_ordinal_end"], b["persisted_count"])
            for b in result["batches"]] == [(0, 1, 2), (2, 2, 1)]
    assert ingestion.ingest(**kwargs)["cache_hit"] is True


def test_revision_resolution_failure_does_not_open_unpinned_stream(tmp_path, monkeypatch):
    rows = synthetic_rows(1)
    calls, _, _ = configure(monkeypatch, rows)
    with pytest.raises(RuntimeError, match="resolution failed"):
        ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", None, 1, 42,
            str(tmp_path / "data"), run_id="no-revision", revision_resolver=lambda _: (_ for _ in ()).throw(RuntimeError("resolution failed")))
    assert calls == []


def test_batch_failure_leaves_failed_parent_and_blocks_run_id_reuse(tmp_path, monkeypatch):
    rows = synthetic_rows(2)
    _, _, resolver = configure(monkeypatch, rows)
    monkeypatch.setattr(ingestion.pq, "write_table", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    root = tmp_path / "data"
    with pytest.raises(OSError, match="disk full"):
        ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", SHA, 2, 42,
            str(root), run_id="interrupted", batch_size=1, revision_resolver=resolver)
    parent = json.loads((root / "manifests/interrupted.json").read_text())
    assert parent["status"] == "failed"
    with pytest.raises(FileExistsError):
        ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", SHA, 2, 42,
            str(root), run_id="interrupted", batch_size=1, revision_resolver=resolver)


def test_corrupt_batch_invalidates_cache(tmp_path, monkeypatch):
    rows = synthetic_rows(2)
    _, _, resolver = configure(monkeypatch, rows)
    root = tmp_path / "data"
    result = ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", SHA, 2, 42,
        str(root), run_id="corrupt", batch_size=2, revision_resolver=resolver)
    Path = __import__("pathlib").Path
    Path(result["batches"][0]["outputs"]["documents"]).write_bytes(b"corrupted")
    with pytest.raises(FileExistsError):
        ingestion.ingest("HuggingFaceFW/fineweb", "sample-10BT", SHA, 2, 42,
            str(root), run_id="corrupt", batch_size=2, revision_resolver=resolver)


def test_postwrite_and_cache_validation_do_not_call_eager_parquet_apis(tmp_path, monkeypatch):
    _, _, resolver = configure(monkeypatch, synthetic_rows(3))
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  sample_size=3, seed=42, output_root=str(tmp_path / "data"), run_id="stream-check",
                  batch_size=2, revision_resolver=resolver)
    def forbidden(*args, **kwargs):
        pytest.fail("whole-file eager Parquet API called during validation")
    monkeypatch.setattr(ingestion.pd, "read_parquet", forbidden)
    monkeypatch.setattr(ingestion.pq, "read_table", forbidden)
    monkeypatch.setattr(ingestion.pd, "concat", forbidden)
    first = ingestion.ingest(**kwargs)
    second = ingestion.ingest(**kwargs)
    assert first["status"] == "completed"
    assert second["cache_hit"] is True


def test_audited_two_document_manifest_tamper_is_rejected_for_four_document_request(tmp_path, monkeypatch):
    rows = synthetic_rows(4)
    calls, _, resolver = configure(monkeypatch, rows)
    root = tmp_path / "data"
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  seed=42, output_root=str(root), run_id="tampered-count", batch_size=2,
                  revision_resolver=resolver)
    completed = ingestion.ingest(sample_size=2, **kwargs)

    valid_hit = ingestion.ingest(sample_size=2, **kwargs)
    assert valid_hit["cache_hit"] is True
    assert len(calls) == 1

    parent_path = root / "manifests/tampered-count.json"
    parent = json.loads(parent_path.read_text())
    parent["requested_count"] = 4
    parent_path.write_text(json.dumps(parent))  # preserve digest and artifacts exactly
    with pytest.raises(FileExistsError, match="already exists"):
        ingestion.ingest(sample_size=4, **kwargs)
    assert len(calls) == 1  # no loader call and no silent overwrite/rebuild
    assert len(pd.read_parquet(completed["outputs"]["canonical_documents"])) == 2


def test_requested_count_mismatch_is_rejected_even_with_current_identity_digest(tmp_path, monkeypatch):
    _, _, resolver = configure(monkeypatch, synthetic_rows(4))
    root = tmp_path / "data"
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  seed=42, output_root=str(root), run_id="count-vs-identity", batch_size=4,
                  revision_resolver=resolver)
    ingestion.ingest(sample_size=2, **kwargs)
    parent_path = root / "manifests/count-vs-identity.json"
    parent = json.loads(parent_path.read_text())
    inputs = dict(parent["cache_identity_inputs"])
    inputs["requested_count"] = 4
    parent["cache_identity_inputs"] = inputs
    parent["cache_identity"] = ingestion._cache_identity_digest(inputs)
    parent["requested_count"] = 4
    parent_path.write_text(json.dumps(parent))
    with pytest.raises(FileExistsError):
        ingestion.ingest(sample_size=4, **kwargs)


@pytest.mark.parametrize("identity_tamper", ["missing", "malformed", "digest", "invalid_json"])
def test_missing_malformed_or_mismatched_cache_identity_is_rejected(tmp_path, monkeypatch, identity_tamper):
    rows = synthetic_rows(2)
    _, _, resolver = configure(monkeypatch, rows)
    root = tmp_path / "data"
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  sample_size=2, seed=42, output_root=str(root), run_id="bad-identity", batch_size=2,
                  revision_resolver=resolver)
    ingestion.ingest(**kwargs)
    parent_path = root / "manifests/bad-identity.json"
    if identity_tamper == "invalid_json":
        parent_path.write_text("{not valid JSON")
        with pytest.raises(FileExistsError, match="unreadable manifest"):
            ingestion.ingest(**kwargs)
        return
    parent = json.loads(parent_path.read_text())
    if identity_tamper == "missing":
        parent.pop("cache_identity_inputs")
    elif identity_tamper == "malformed":
        parent["cache_identity_inputs"] = ["not", "an", "object"]
    else:
        parent["cache_identity"] = "0" * 64
    parent_path.write_text(json.dumps(parent))
    with pytest.raises(FileExistsError):
        ingestion.ingest(**kwargs)


@pytest.mark.parametrize("field", ["requested_count", "selected_count", "persisted_count"])
def test_parent_count_invariants_are_checked_independently(tmp_path, monkeypatch, field):
    _, _, resolver = configure(monkeypatch, synthetic_rows(4))
    root = tmp_path / "data"
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  sample_size=4, seed=42, output_root=str(root), run_id="bad-count", batch_size=2,
                  revision_resolver=resolver)
    ingestion.ingest(**kwargs)
    parent_path = root / "manifests/bad-count.json"
    parent = json.loads(parent_path.read_text())
    parent[field] = 3
    parent_path.write_text(json.dumps(parent))
    with pytest.raises(FileExistsError):
        ingestion.ingest(**kwargs)


@pytest.mark.parametrize("mutation", [
    "missing_parent_batch", "duplicate_id", "ordinal_gap", "ordinal_overlap",
    "wrong_revision", "wrong_resolution_time", "missing_batch_manifest",
    "missing_batch_artifact", "corrupt_batch_artifact", "corrupt_raw_artifact",
    "corrupt_combined_artifact", "wrong_batch_count", "legacy_identity",
])
def test_batch_manifest_and_artifact_invariants_fail_closed(tmp_path, monkeypatch, mutation):
    _, _, resolver = configure(monkeypatch, synthetic_rows(4))
    root = tmp_path / "data"
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  sample_size=4, seed=42, output_root=str(root), run_id="bad-batch", batch_size=2,
                  revision_resolver=resolver)
    result = ingestion.ingest(**kwargs)
    parent_path = root / "manifests/bad-batch.json"
    parent = json.loads(parent_path.read_text())
    if mutation == "missing_parent_batch":
        parent["batches"].pop()
    elif mutation == "legacy_identity":
        parent.pop("cache_identity_inputs")
        parent.pop("cache_identity")
    else:
        item = parent["batches"][1]
        batch_path = Path(item["manifest"])
        if mutation == "missing_batch_manifest":
            batch_path.unlink()
        elif mutation == "missing_batch_artifact":
            Path(item["outputs"]["documents"]).unlink()
        elif mutation == "corrupt_batch_artifact":
            Path(item["outputs"]["documents"]).write_bytes(b"corrupted")
        elif mutation == "corrupt_raw_artifact":
            Path(item["outputs"]["raw_source_records"]).write_bytes(b"corrupted")
        elif mutation == "corrupt_combined_artifact":
            Path(result["outputs"]["canonical_documents"]).write_bytes(b"corrupted")
        else:
            batch = json.loads(batch_path.read_text())
            if mutation == "duplicate_id":
                batch["batch_id"] = parent["batches"][0]["batch_id"]
            elif mutation == "ordinal_gap":
                batch["batch_ordinal_start"] = 3
            elif mutation == "ordinal_overlap":
                batch["batch_ordinal_start"] = 1
            elif mutation == "wrong_revision":
                batch["dataset_revision"] = "b" * 40
            elif mutation == "wrong_resolution_time":
                batch["revision_resolved_at"] = "2000-01-01T00:00:00Z"
            elif mutation == "wrong_batch_count":
                batch["persisted_count"] = 1
                item.update({key: value for key, value in batch.items()})
            batch_path.write_text(json.dumps(batch))
    parent_path.write_text(json.dumps(parent))
    with pytest.raises(FileExistsError):
        ingestion.ingest(**kwargs)
    assert result["status"] == "completed"


def test_missing_parent_manifest_refuses_to_treat_artifacts_as_cache(tmp_path, monkeypatch):
    _, _, resolver = configure(monkeypatch, synthetic_rows(2))
    root = tmp_path / "data"
    kwargs = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                  sample_size=2, seed=42, output_root=str(root), run_id="missing-parent", batch_size=2,
                  revision_resolver=resolver)
    result = ingestion.ingest(**kwargs)
    (root / "manifests/missing-parent.json").unlink()
    with pytest.raises(FileExistsError):
        ingestion.ingest(**kwargs)
    assert Path(result["outputs"]["canonical_documents"]).is_file()


@pytest.mark.parametrize("change", ["revision", "seed", "shuffle", "sample", "batch", "library", "code"])
def test_changed_cache_inputs_are_rejected(tmp_path, monkeypatch, change):
    rows = synthetic_rows(4)
    _, _, resolver = configure(monkeypatch, rows)
    root = tmp_path / "data"
    base = dict(repository="HuggingFaceFW/fineweb", configuration="sample-10BT", revision=SHA,
                sample_size=4, seed=42, output_root=str(root), run_id="identity", batch_size=2,
                shuffle_buffer_size=3, revision_resolver=resolver)
    ingestion.ingest(**base)
    changed = dict(base)
    if change == "revision":
        changed["revision"] = "b" * 40
    elif change == "seed":
        changed["seed"] = 43
    elif change == "shuffle":
        changed["shuffle_buffer_size"] = 4
    elif change == "sample":
        changed["sample_size"] = 3
    elif change == "batch":
        changed["batch_size"] = 1
    elif change == "library":
        monkeypatch.setattr(ingestion, "_versions", lambda: {"datasets": "changed"})
    else:
        monkeypatch.setattr(ingestion, "_code_fingerprint", lambda: "changed-code")
    with pytest.raises(FileExistsError):
        ingestion.ingest(**changed)
