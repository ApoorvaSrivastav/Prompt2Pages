"""Run Step O1 document-level feature aggregation from frozen artifacts."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prompt2pages.data.step_o1_document_features import aggregate_o1, sha256_file  # noqa: I001


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "step_o1_v1"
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
}


def read_parquet(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def write_parquet(path: Path, rows: list[dict]) -> None:
    table = pa.Table.from_pylist(rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    missing = [str(path) for path in INPUTS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing O1 input artifacts: " + ", ".join(missing))
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing O1 output: {args.output}")
    args.output.mkdir(parents=True)

    input_hashes = {name: sha256_file(str(path)) for name, path in INPUTS.items()}
    result = aggregate_o1(
        read_parquet(INPUTS["l2_documents"]),
        read_parquet(INPUTS["m_chunks"]),
        read_parquet(INPUTS["m_document_manifest"]),
        read_parquet(INPUTS["e5_chunks"]),
        read_parquet(INPUTS["protectai_chunks"]),
        read_parquet(INPUTS["pg2_chunks"]),
        provenance={"input_sha256": input_hashes},
    )

    features_path = args.output / "document_features.parquet"
    provenance_path = args.output / "aggregation_provenance.parquet"
    summary_path = args.output / "summary.json"
    report_path = args.output / "verification_report.md"
    write_parquet(features_path, result.document_features)
    write_parquet(provenance_path, result.aggregation_provenance)

    features = result.document_features
    summary = {
        "step": "O1",
        "version": "o1-document-features-v1",
        "documents": len(features),
        "tiers": {
            tier: sum(row.get("candidate_tier") == tier for row in features)
            for tier in ("tier_1", "tier_2")
        },
        "chunk_count": sum(int(row["total_original_chunk_count"]) for row in features),
        "feature_availability": {
            feature: sum(row.get(feature) is not None for row in features)
            for feature in ("rel_max", "unrel_max", "centroid_margin", "protectai_max", "pg2_max")
        },
        "missingness": {
            feature: sum(row.get(feature) is None for row in features)
            for feature in ("rel_max", "unrel_max", "centroid_margin", "protectai_max", "pg2_max")
        },
        "coverage": {
            signal: {
                "minimum": min(row[f"{signal}_coverage"] for row in features),
                "maximum": max(row[f"{signal}_coverage"] for row in features),
                "mean": sum(row[f"{signal}_coverage"] for row in features) / len(features),
            }
            for signal in ("embedding", "protectai", "pg2")
        },
        "j5_band_counts": {
            band: sum(row.get("centroid_quantile_band") == band for row in features)
            for band in ("B1_LOWEST", "B2_LOW", "B3_MIDDLE", "B4_HIGH", "B5_HIGHEST")
        },
        "j4_reconciliation": result.j4_reconciliation,
        "j5_reconciliation": result.j5_reconciliation,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report_path.write_text(
        "# Step O1 — document-level feature aggregation\n\n"
        f"Status: **PASS**\n\n"
        f"- Documents: {summary['documents']} (tier 1={summary['tiers']['tier_1']}, tier 2={summary['tiers']['tier_2']})\n"
        f"- Original chunks: {summary['chunk_count']}\n"
        f"- Feature availability: `{json.dumps(summary['feature_availability'], sort_keys=True)}`\n"
        f"- Missingness: `{json.dumps(summary['missingness'], sort_keys=True)}`\n"
        f"- J5 bands: `{json.dumps(summary['j5_band_counts'], sort_keys=True)}`\n\n"
        "L2 `active_candidate` is the O1 population flag. The historical L2 `stage1_pass` field is preserved unchanged; the in-memory J4 adapter is documented in the O1 implementation. Window-level N2.5 outputs were not consumed.\n"
    )
    output_paths = {
        "document_features": features_path,
        "aggregation_provenance": provenance_path,
        "summary": summary_path,
        "verification_report": report_path,
    }
    output_hashes = {
        name: sha256_file(str(path)) for name, path in output_paths.items()
    }
    manifest = {
        "step": "O1",
        "version": "o1-document-features-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "software": {"python": platform.python_version(), "platform": platform.platform()},
        "inputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": input_hashes[name]} for name, path in INPUTS.items()},
        "input_counts": {"documents": len(features), "chunks": summary["chunk_count"]},
        "contracts": {
            "j4": "j4-document-aggregation-v1",
            "j5": "j5-centroid-margin-quantile-bands-v1",
            "feature_vector": ["lex_hits", "lex_score", "rel_max", "unrel_max", "centroid_margin", "protectai_max", "pg2_max"],
        },
        "quantiles": {"method": "linear", "probabilities": [0.2, 0.4, 0.6, 0.8], "bands": ["B1_LOWEST", "B2_LOW", "B3_MIDDLE", "B4_HIGH", "B5_HIGHEST"]},
        "outputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": output_hashes[name]} for name, path in output_paths.items()},
        "j4_provenance": result.j4_provenance,
        "j5_provenance": result.j5_provenance,
        "status": "PASS",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "documents": len(features), "chunks": summary["chunk_count"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
