from __future__ import annotations

from prompt2pages.data.step_j6_verification import run_synthetic_integration


def test_synthetic_j1_to_j5_integration_is_deterministic_and_retains_failures():
    output = run_synthetic_integration()

    assert len(output["source_documents"]) == 32
    assert output["reproducibility"]["all_exact_equal"] is True
    assert output["first_run"]["j4_reconciliation"]["output_documents"] == 32
    assert output["first_run"]["j5_reconciliation"]["output_documents"] == 32
    assert output["representative_documents"]["doc-05"]["j4"]["embedding_status"] == "failed"
    assert output["representative_documents"]["doc-05"]["j5"]["centroid_band_status"] == (
        "missing_centroid_margin"
    )
    assert output["failure_probes"]["j4_unavailable"] == {
        "embedding_status": "unavailable",
        "protectai_status": "unavailable",
        "pg2_status": "unavailable",
    }
    assert output["failure_probes"]["j4_no_valid_chunks"] == {
        "embedding_status": "no_valid_chunks",
        "protectai_status": "no_valid_chunks",
        "pg2_status": "no_valid_chunks",
    }
    assert output["failure_probes"]["j5_invalid_margin"]["status"] == (
        "invalid_centroid_margin"
    )
