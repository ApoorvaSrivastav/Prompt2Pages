from pathlib import Path

import pytest

from prompt2pages.data.step_o3_freeze import O3AuditError, _check_quantiles


def test_quantile_audit_rejects_changed_assignment() -> None:
    rows = [
        {"doc_id": "a", "centroid_margin": 0.0, "rel_max": 0.5, "unrel_max": 0.5, "centroid_quantile_band": "B2_LOW"},
        {"doc_id": "b", "centroid_margin": 1.0, "rel_max": 1.5, "unrel_max": 0.5, "centroid_quantile_band": "B2_LOW"},
        {"doc_id": "c", "centroid_margin": 2.0, "rel_max": 2.5, "unrel_max": 0.5, "centroid_quantile_band": "B4_HIGH"},
        {"doc_id": "d", "centroid_margin": 3.0, "rel_max": 3.5, "unrel_max": 0.5, "centroid_quantile_band": "B5_HIGHEST"},
        {"doc_id": "e", "centroid_margin": 4.0, "rel_max": 4.5, "unrel_max": 0.5, "centroid_quantile_band": "B5_HIGHEST"},
    ]
    manifest = {"j5_provenance": {"quantile_values": {"Q20": 0.8, "Q40": 1.6, "Q60": 2.4, "Q80": 3.2}}}
    with pytest.raises(O3AuditError, match="assignment mismatches"):
        _check_quantiles(rows, manifest)


def test_freeze_directory_is_not_overwritten(tmp_path: Path) -> None:
    from prompt2pages.data.step_o3_freeze import audit_step_o3

    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(O3AuditError, match="refusing to overwrite"):
        audit_step_o3(Path.cwd(), output)
