from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_step_k2_population_freeze import (
    partition_for_id,
    run,
    select,
    selection_key,
    sha256_file,
)


def test_selection_key_is_stable_and_tie_break_is_document_id():
    rows = [{"document_id": "b"}, {"document_id": "a"}, {"document_id": "c"}]
    assert selection_key("doc-1") == selection_key("doc-1")
    assert [row["document_id"] for row in select(rows, 3)] == sorted(
        (row["document_id"] for row in rows), key=lambda value: (selection_key(value), value)
    )


def test_partition_assignment_matches_sha256_threshold():
    assert partition_for_id("63095f8d19bb8233d97608d03ea78d79d63497ece8692c7709123ef4296841bf", "prompt2pages:fineweb:split:v1") == "evaluation"


def test_run_creates_nested_complement_and_reproducible_artifacts(tmp_path: Path):
    first = run(tmp_path / "first")
    second = run(tmp_path / "second")
    first_manifest = first["freeze"]
    second_manifest = second["freeze"]
    assert first_manifest["pilots"]["pilot_1k"]["count"] == 1_000
    assert first_manifest["pilots"]["pilot_5k"]["count"] == 5_000
    assert first_manifest["pilots"]["remaining"]["count"] == 45_000
    assert first_manifest["pilots"]["nesting_verified"] is True
    assert first_manifest["pilots"]["pilot_1k"]["sha256"] == second_manifest["pilots"]["pilot_1k"]["sha256"]
    assert first_manifest["pilots"]["pilot_5k"]["sha256"] == second_manifest["pilots"]["pilot_5k"]["sha256"]
    assert first_manifest["pilots"]["remaining"]["sha256"] == second_manifest["pilots"]["remaining"]["sha256"]


def test_missing_identity_rejected(tmp_path: Path):
    from scripts.run_step_k2_population_freeze import validate_identity

    with pytest.raises(ValueError, match="missing identity"):
        validate_identity([{"document_id": "x", "content_sha256": ""}], 1)


def test_manifest_checksum_is_valid(tmp_path: Path):
    result = run(tmp_path / "out")
    path = tmp_path / "out" / "k2_freeze_manifest.json"
    assert sha256_file(path) == result["report"]["freeze_manifest_sha256"]
    loaded = json.loads(path.read_text())
    assert loaded["readiness_decision"] == "READY_WITH_LIMITATIONS"
