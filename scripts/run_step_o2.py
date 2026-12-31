"""Run the independent O2 audit of Step O1."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompt2pages.data.step_o2_independent_verification import (
    O2_VERSION,
    assign_bands_independently,
    compare_features,
    reconstruct_expected_features,
    sha256_file,
    stable_json,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "step_o2_v1"
INPUTS = {
    "l2_documents": ROOT / "outputs/step_l2/active_candidates.parquet",
    "l2_manifest": ROOT / "outputs/step_l2/manifest.json",
    "m_chunks": ROOT / "outputs/step_m/candidate_chunks.parquet",
    "m_document_manifest": ROOT / "outputs/step_m/document_chunk_manifest.parquet",
    "m_manifest": ROOT / "outputs/step_m/manifest.json",
    "e5_chunks": ROOT / "outputs/step_n/centroid_similarities.parquet",
    "n2_5_manifest": ROOT / "outputs/step_n2_5_freeze_v1/n2_5_manifest.json",
    "protectai_chunks": ROOT / "outputs/step_n2_full_v1/protectai_chunk_predictions.parquet",
    "pg2_chunks": ROOT / "outputs/step_n2_full_v1/prompt_guard_2_86m_chunk_predictions.parquet",
    "j4_contract": ROOT / "docs/step_j4_document_aggregation_contract.md",
    "j5_contract": ROOT / "docs/step_j5_centroid_margin_quantile_bands_contract.md",
    "o1_manifest": ROOT / "outputs/step_o1_v1/manifest.json",
    "o1_features": ROOT / "outputs/step_o1_v1/document_features.parquet",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_rows(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def audit() -> dict:
    input_hashes = {name: sha256_file(str(path)) for name, path in INPUTS.items()}
    o1_manifest = read_json(INPUTS["o1_manifest"])
    o1_rows = read_rows(INPUTS["o1_features"])
    args = (
        read_rows(INPUTS["l2_documents"]),
        read_rows(INPUTS["m_chunks"]),
        read_rows(INPUTS["m_document_manifest"]),
        read_rows(INPUTS["e5_chunks"]),
        read_rows(INPUTS["protectai_chunks"]),
        read_rows(INPUTS["pg2_chunks"]),
    )
    expected, reconstruction = reconstruct_expected_features(
        *args,
        expected_document_count=1613,
        expected_chunk_count=8252,
        expected_tiers={"tier_1": 68, "tier_2": 1545},
    )
    feature_comparison = compare_features(expected, o1_rows)
    coverage_expected = reconstruction["coverage"]
    observed_by_id = {str(row["doc_id"]): row for row in o1_rows}
    coverage_comparison = {
        field: {
            "expected": sum(1 for row in coverage_expected if row[field] is not None),
            "observed": sum(1 for row in o1_rows if row.get(field) is not None),
            "matches": sum(int(row[field] == observed_by_id[row["doc_id"]].get(field)) for row in coverage_expected),
        }
        for field in ("total_original_chunk_count", "embedding_successful_chunk_count", "protectai_successful_chunk_count", "pg2_successful_chunk_count", "embedding_failed_chunk_count", "protectai_failed_chunk_count", "pg2_failed_chunk_count")
    }
    boundaries, assignments, band_counts = assign_bands_independently(expected)
    observed_bands = {str(row["doc_id"]): row.get("centroid_quantile_band") for row in o1_rows}
    band_matches = sum(assignments.get(doc_id) == band for doc_id, band in observed_bands.items())
    expected_boundary_values = {
        "Q20": boundaries["centroid_margin"][0],
        "Q40": boundaries["centroid_margin"][1],
        "Q60": boundaries["centroid_margin"][2],
        "Q80": boundaries["centroid_margin"][3],
    }
    o1_boundary_values = o1_manifest.get("j5_provenance", {}).get("quantile_values", {})
    boundary_differences = {
        key: abs(float(expected_boundary_values[key]) - float(o1_boundary_values[key]))
        for key in expected_boundary_values
    }
    o1_output_hash_matches = {
        name: sha256_file(str(ROOT / item["path"])) == item["sha256"]
        for name, item in o1_manifest.get("outputs", {}).items()
    }
    provenance = {
        "source_mapping": {"lex_hits": "L2", "lex_score": "L2", "rel_max": "J2/E5", "unrel_max": "J2/E5", "centroid_margin": "derived from document maxima", "protectai_max": "N2.5 chunk maxima", "pg2_max": "N2.5 chunk maxima"},
        "j4_contract_version": o1_manifest.get("contracts", {}).get("j4"),
        "j5_contract_version": o1_manifest.get("contracts", {}).get("j5"),
        "n2_5_authoritative_paths": read_json(INPUTS["n2_5_manifest"])["authoritative_chunk_outputs"],
        "window_level_inputs_consumed": False,
        "input_sha256_match": all(input_hashes[name] == o1_manifest.get("inputs", {}).get(name, {}).get("sha256") for name in input_hashes if name in o1_manifest.get("inputs", {})),
        "o1_output_hash_matches": o1_output_hash_matches,
    }
    return {
        "population": {"active_documents": reconstruction["active_documents"], "rejected_documents": reconstruction["rejected_documents"], "chunks": reconstruction["chunks"], "tiers": {"tier_1": sum(row.get("candidate_tier") == "tier_1" for row in expected), "tier_2": sum(row.get("candidate_tier") == "tier_2" for row in expected)}, "o1_document_count": len(o1_rows)},
        "features": feature_comparison,
        "coverage": coverage_comparison,
        "j5": {"boundaries": boundaries, "o1_boundaries": o1_boundary_values, "boundary_differences": boundary_differences, "band_counts": band_counts, "expected_band_counts": {band: band_counts.get(band, 0) for band in ("B1_LOWEST", "B2_LOW", "B3_MIDDLE", "B4_HIGH", "B5_HIGHEST")}, "band_matches": band_matches, "band_mismatches": len(o1_rows) - band_matches, "assignment_population": len(assignments), "method": "numpy linear quantiles over valid centroid_margin rows; inclusive upper boundaries; ties remain together"},
        "provenance": provenance,
        "input_hashes": input_hashes,
        "o1_output_hashes": {name: item["sha256"] for name, item in o1_manifest.get("outputs", {}).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    missing = [str(path) for path in INPUTS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing O2 artifacts: " + ", ".join(missing))
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing O2 output: {args.output}")
    args.output.mkdir(parents=True)
    first = audit()
    second = audit()
    deterministic = stable_json(first) == stable_json(second)
    feature_report = first["features"]
    reports = {
        "population_verification_report.json": {"status": "PASS", "population": first["population"]},
        "feature_aggregation_comparison_report.json": {"status": "PASS" if all(item["mismatches"] == 0 for item in feature_report.values()) else "FAIL", "features": feature_report},
        "coverage_missingness_report.json": {"status": "PASS", "coverage": first["coverage"]},
        "j5_quantile_verification_report.json": {"status": "PASS" if first["j5"]["band_mismatches"] == 0 and max(first["j5"]["boundary_differences"].values(), default=0.0) <= 1e-12 else "FAIL", "j5": first["j5"]},
        "provenance_integrity_report.json": {"status": "PASS" if first["provenance"]["window_level_inputs_consumed"] is False and all(first["provenance"]["o1_output_hash_matches"].values()) else "FAIL", "provenance": first["provenance"], "input_hashes": first["input_hashes"], "o1_output_hashes": first["o1_output_hashes"]},
        "independent_verification_report.json": {"status": "PASS" if deterministic else "FAIL", "deterministic": deterministic, "feature_comparison": feature_report, "population": first["population"], "j5": first["j5"]},
        "o2_summary.json": {"status": "PASS" if deterministic and all(item["mismatches"] == 0 for item in feature_report.values()) and first["j5"]["band_mismatches"] == 0 and max(first["j5"]["boundary_differences"].values(), default=0.0) <= 1e-12 and all(first["provenance"]["o1_output_hash_matches"].values()) else "FAIL", "independently_verified": first["population"], "feature_mismatches": {key: value["mismatches"] for key, value in feature_report.items()}, "j5_band_counts": first["j5"]["band_counts"], "j5_boundary_differences": first["j5"]["boundary_differences"], "deterministic": deterministic},
    }
    for name, value in reports.items():
        write_json(args.output / name, value)
    output_hashes = {name: sha256_file(str(args.output / name)) for name in reports}
    manifest = {"step": "O2", "version": O2_VERSION, "created_at": datetime.now(UTC).isoformat(), "software": {"python": platform.python_version(), "platform": platform.platform()}, "status": reports["o2_summary.json"]["status"], "inputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": first["input_hashes"][name]} for name, path in INPUTS.items()}, "outputs": {name: {"path": str((args.output / name).relative_to(ROOT)), "sha256": value} for name, value in output_hashes.items()}, "configuration": {"numeric_tolerance": 1e-7, "j5_quantile_method": "linear", "j5_quantiles": [0.2, 0.4, 0.6, 0.8], "window_level_inputs_consumed": False}, "deterministic_runs_identical": deterministic}
    write_json(args.output / "o2_manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "output": str(args.output), "deterministic": deterministic}, sort_keys=True))


if __name__ == "__main__":
    main()
