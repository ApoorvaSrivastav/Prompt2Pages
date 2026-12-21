"""Bounded-memory Parquet integrity and reconciliation tests."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prompt2pages.data import ingest


def logical_row(index: int, *, batch_id: str = "batch-a", text_hash: str | None = None) -> dict:
    text_hash = text_hash or hashlib.sha256(f"text-{index}".encode()).hexdigest()
    return {
        "document_id": f"doc-{index:08d}",
        "text_hash": text_hash,
        "source_document_id": f"source-{index}",
        "batch_id": batch_id,
        "ingestion_run_id": "run-a",
        "dataset_revision": "a" * 40,
    }


def write_parquet(path: Path, rows: list[dict], *, row_group_size: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, row_group_size=row_group_size)


def test_valid_batches_reconcile_across_row_groups_and_short_final_batch(tmp_path):
    first = [logical_row(i, batch_id="batch-1") for i in range(5)]
    final = [logical_row(i, batch_id="batch-2") for i in range(5, 7)]
    first_path, final_path, combined = (tmp_path / name for name in ("first.parquet", "final.parquet", "combined.parquet"))
    write_parquet(first_path, first, row_group_size=2)
    write_parquet(final_path, final, row_group_size=1)
    write_parquet(combined, first + final, row_group_size=3)

    assert ingest._reconcile_batch_parquets(
        combined, [(first_path, "batch-1", 5), (final_path, "batch-2", 2)], 7, batch_rows=2
    )


def test_empty_artifact_fails_expected_nonempty_run(tmp_path):
    empty = tmp_path / "empty.parquet"
    write_parquet(empty, [])
    assert not ingest._reconcile_batch_parquets(empty, [(empty, "batch-a", 1)], 1, batch_rows=2)


@pytest.mark.parametrize("failure", ["missing", "unreadable", "truncated", "corrupt"])
def test_missing_or_unreadable_artifact_fails_closed(tmp_path, failure):
    rows = [logical_row(i) for i in range(3)]
    batch, combined = tmp_path / "batch.parquet", tmp_path / "combined.parquet"
    write_parquet(batch, rows)
    write_parquet(combined, rows)
    if failure == "missing":
        batch.unlink()
    elif failure == "unreadable":
        batch.write_bytes(b"not parquet")
    elif failure == "truncated":
        batch.write_bytes(batch.read_bytes()[:-16])
    else:
        batch.write_bytes(b"corrupted parquet bytes")
    assert not ingest._reconcile_batch_parquets(combined, [(batch, "batch-a", 3)], 3, batch_rows=2)


@pytest.mark.parametrize("failure", ["missing_column", "type_mismatch"])
def test_schema_mismatch_fails_closed(tmp_path, failure):
    rows = [logical_row(i) for i in range(3)]
    batch, combined = tmp_path / "batch.parquet", tmp_path / "combined.parquet"
    if failure == "missing_column":
        rows = [{key: value for key, value in row.items() if key != "text_hash"} for row in rows]
    else:
        rows = [{**row, "text_hash": index} for index, row in enumerate(rows)]
    write_parquet(batch, rows)
    write_parquet(combined, [logical_row(i) for i in range(3)])
    assert not ingest._reconcile_batch_parquets(combined, [(batch, "batch-a", 3)], 3, batch_rows=2)


@pytest.mark.parametrize("failure", ["count", "changed", "omitted", "reordered", "duplicate", "repeated"])
def test_logical_mismatch_and_count_errors_fail_closed(tmp_path, failure):
    source = [logical_row(i) for i in range(6)]
    batch_rows = source.copy()
    expected = 6
    if failure == "changed":
        batch_rows[3] = logical_row(3, text_hash="f" * 64)
    elif failure == "omitted":
        batch_rows.pop()
    elif failure == "reordered":
        batch_rows[2], batch_rows[3] = batch_rows[3], batch_rows[2]
    elif failure == "duplicate":
        batch_rows[2] = batch_rows[1]
    elif failure == "repeated":
        batch_rows[4] = batch_rows[1]
    elif failure == "count":
        expected = 5
    combined, batch = tmp_path / "combined.parquet", tmp_path / "batch.parquet"
    write_parquet(combined, source, row_group_size=2)
    write_parquet(batch, batch_rows, row_group_size=2)
    assert not ingest._reconcile_batch_parquets(combined, [(batch, "batch-a", len(batch_rows))], expected, batch_rows=2)


def test_required_batch_count_and_artifact_row_count_fail_closed(tmp_path):
    rows = [logical_row(i) for i in range(4)]
    combined, batch = tmp_path / "combined.parquet", tmp_path / "batch.parquet"
    write_parquet(combined, rows)
    write_parquet(batch, rows)
    assert not ingest._reconcile_batch_parquets(combined, [(batch, "batch-a", 3)], 4, batch_rows=2)
    assert not ingest._reconcile_batch_parquets(combined, [(batch, "batch-a", 4)], 5, batch_rows=2)


def test_validation_uses_bounded_batches_and_no_eager_dataframe_or_table_apis(tmp_path, monkeypatch):
    rows = [logical_row(i) for i in range(17)]
    combined, batch = tmp_path / "combined.parquet", tmp_path / "batch.parquet"
    write_parquet(combined, rows, row_group_size=3)
    write_parquet(batch, rows, row_group_size=4)
    seen_sizes = []
    original_iter = pq.ParquetFile.iter_batches

    def observed_iter(self, *args, **kwargs):
        assert kwargs["batch_size"] <= 3
        for record_batch in original_iter(self, *args, **kwargs):
            seen_sizes.append(record_batch.num_rows)
            assert record_batch.num_rows <= 3
            yield record_batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", observed_iter)
    monkeypatch.setattr(ingest.pd, "read_parquet", lambda *a, **k: pytest.fail("eager pandas read called"))
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: pytest.fail("eager Arrow table read called"))
    monkeypatch.setattr(ingest.pd, "concat", lambda *a, **k: pytest.fail("whole-dataset concat called"))
    assert ingest._reconcile_batch_parquets(combined, [(batch, "batch-a", 17)], 17, batch_rows=3)
    assert seen_sizes and max(seen_sizes) <= 3


def _write_large_fixture(combined_path: Path, batch_path: Path, count: int) -> None:
    schema = pa.schema([
        ("document_id", pa.string()), ("text_hash", pa.string()),
        ("source_document_id", pa.string()), ("batch_id", pa.string()),
        ("ingestion_run_id", pa.string()), ("dataset_revision", pa.string()),
    ])
    combined_writer = pq.ParquetWriter(combined_path, schema)
    batch_writer = pq.ParquetWriter(batch_path, schema)
    try:
        for start in range(0, count, 512):
            rows = [logical_row(i, batch_id="batch-large") for i in range(start, min(start + 512, count))]
            table = pa.Table.from_pylist(rows, schema=schema)
            combined_writer.write_table(table, row_group_size=512)
            batch_writer.write_table(table, row_group_size=512)
    finally:
        combined_writer.close()
        batch_writer.close()


def test_validation_rss_scales_sublinearly_in_subprocess(tmp_path):
    child = r'''import json, resource, sys
from pathlib import Path
from prompt2pages.data.ingest import _reconcile_batch_parquets
ok = _reconcile_batch_parquets(Path(sys.argv[1]), [(Path(sys.argv[2]), "batch-large", int(sys.argv[3]))], int(sys.argv[3]), batch_rows=256)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if sys.platform != "darwin": peak *= 1024
print(json.dumps({"ok": ok, "peak_rss_bytes": peak}))
'''
    measurements = []
    for count in (10_000, 100_000):
        combined, batch = tmp_path / f"combined-{count}.parquet", tmp_path / f"batch-{count}.parquet"
        _write_large_fixture(combined, batch, count)
        result = subprocess.run([sys.executable, "-c", child, str(combined), str(batch), str(count)],
                                check=True, capture_output=True, text=True)
        output = json.loads(result.stdout.strip().splitlines()[-1])
        assert output["ok"] is True
        measurements.append(output["peak_rss_bytes"])
        print(json.dumps({"rows": count, "combined_bytes": combined.stat().st_size,
                          "batch_bytes": batch.stat().st_size,
                          "peak_rss_bytes": output["peak_rss_bytes"], "batch_rows": 256}))
    # A 10x row increase should not cause proportional RSS growth; tolerate
    # process/runtime noise while detecting accidental whole-file materializing.
    assert measurements[1] <= measurements[0] * 1.5 + 32 * 1024 * 1024
