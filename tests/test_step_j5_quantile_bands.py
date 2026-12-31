import math

import pytest

from prompt2pages.data.step_j5_quantile_bands import (
    BAND_NAMES,
    J5IntegrityError,
    assign_j5_quantile_bands,
)


def _row(doc_id: str, margin: float, *, status: str = "success") -> dict:
    return {
        "doc_id": doc_id,
        "rel_max": margin + 0.5,
        "unrel_max": 0.5,
        "centroid_margin": margin,
        "embedding_status": status,
        "protectai_status": "failed",
        "pg2_status": "unavailable",
    }


def test_distinct_values_use_linear_quantiles_and_stable_assignment() -> None:
    rows = [_row(f"doc-{index:02d}", float(index)) for index in range(30)]
    first = assign_j5_quantile_bands(rows, provenance={"j4_sha256": "synthetic"})
    second = assign_j5_quantile_bands(list(reversed(rows)), provenance={"j4_sha256": "synthetic"})

    assert first.reconciliation["status"] == "PASS"
    assert first.provenance["quantile_values"] == pytest.approx(
        {"Q20": 5.8, "Q40": 11.6, "Q60": 17.4, "Q80": 23.2}
    )
    assert first.document_features == second.document_features
    assert [row["centroid_quantile_band"] for row in first.document_features[:6]] == [
        BAND_NAMES[0]
    ] * 6
    assert sum(item["document_count"] for item in first.band_summary) == 30


def test_tied_boundaries_keep_equal_scores_together_and_allow_empty_band() -> None:
    values = [0.0] * 50 + [1.0] * 30 + [2.0] * 20
    output = assign_j5_quantile_bands([_row(f"doc-{i:02d}", value) for i, value in enumerate(values)])
    assert output.reconciliation["quantile_boundary_ties"] >= 1
    assert output.reconciliation["empty_bands"]
    by_margin = {}
    for row in output.document_features:
        by_margin.setdefault(row["centroid_margin"], set()).add(row["centroid_quantile_band"])
    assert all(len(bands) == 1 for bands in by_margin.values())


def test_missing_invalid_and_failed_rows_are_retained() -> None:
    rows = [_row(f"good-{i}", float(i)) for i in range(25)]
    rows.extend(
        [
            {**_row("missing", 0.0), "centroid_margin": None},
            {**_row("nan", 0.0), "centroid_margin": math.nan},
            {**_row("failed", 0.0), "embedding_status": "failed"},
            {**_row("missing-max", 0.0), "rel_max": None},
            {**_row("inconsistent", 0.0), "rel_max": 1.0, "unrel_max": 0.0, "centroid_margin": 0.2},
        ]
    )
    output = assign_j5_quantile_bands(rows)
    statuses = {row["doc_id"]: row["centroid_band_status"] for row in output.document_features}
    assert len(output.document_features) == 30
    assert statuses["missing"] == "missing_centroid_margin"
    assert statuses["nan"] == "invalid_centroid_margin"
    assert statuses["failed"] == "embedding_failed"
    assert statuses["missing-max"] == "invalid_centroid_margin"
    assert statuses["inconsistent"] == "invalid_centroid_margin"


def test_small_population_is_exploratory_not_silent_success() -> None:
    output = assign_j5_quantile_bands([_row(f"doc-{i}", float(i)) for i in range(4)])
    assert output.reconciliation["status"] == "PASS_WITH_LIMITATIONS"
    assert output.provenance["quantile_values_are_exploratory"] is True
    assert {row["centroid_band_status"] for row in output.document_features} == {
        "insufficient_population"
    }


def test_duplicate_document_ids_fail_without_dropping_records() -> None:
    with pytest.raises(J5IntegrityError, match="duplicate document key"):
        assign_j5_quantile_bands([_row("same", 1.0), _row("same", 2.0)])
