from scripts.run_k1_1_a3_parquet_verification import verify


def test_a3_parquet_population_reconciles_independently():
    result = verify()

    assert result["status"] == "PASS"
    assert result["batch_count"] == 50
    assert {row["parquet_rows"] for row in result["batch_reports"]} == {1000}
    assert {row["raw_rows"] for row in result["batch_reports"]} == {1000}
    assert result["combined"]["parquet_rows"] == 50_000
    assert result["combined"]["raw_rows"] == 50_000
    assert result["raw_to_parquet"] == {
        "raw_rows": 50_000,
        "parquet_rows": 50_000,
        "missing_records": 0,
        "extra_records": 0,
    }
    assert result["field_discrepancies"] == []
    assert result["content_hash"] == {
        "recomputed": 50_000,
        "exact_matches": 50_000,
        "mismatches": 0,
        "missing_stored_hashes": 0,
    }
    assert result["duplicate_document_ids"] == []
    assert result["duplicate_text_hashes"] == []
    assert result["manifest_checks"] == {
        "missing": [],
        "size_mismatches": [],
        "hash_mismatches": [],
        "batch_manifest_mismatches": [],
    }
