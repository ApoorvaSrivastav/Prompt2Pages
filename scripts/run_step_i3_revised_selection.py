"""Create C-primary revised Step I3 review-prioritization artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from prompt2pages.data.step_i3 import classify_revised


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/step-i3-revised-selection.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_input(config: dict[str, Any]) -> tuple[Path, Path]:
    path = ROOT / config["input_candidate_path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = config["expected_input_sha256"]
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"frozen Contrast C hash mismatch: {actual} != {expected}")
    historical = ROOT / config["input_artifacts"]["original_i3_review"]["path"]
    historical_actual = sha256_file(historical)
    if historical_actual != config["input_artifacts"]["original_i3_review"]["sha256"]:
        raise ValueError(f"historical I3 hash mismatch: {historical_actual}")
    required = {
        "term_id", "normalized_term", "unit_type", "contrast_a_score", "contrast_b_score",
        "contrast_c_score", "contrast_c_support_status", "support_flags", "teaches_doc_freq",
        "discusses_doc_freq", "prompt_doc_freq", "fineweb_doc_freq",
    }
    missing = required - set(pq.ParquetFile(path).schema_arrow.names)
    if missing:
        raise ValueError(f"Contrast C table is missing required columns: {sorted(missing)}")
    return path, historical


def load_historical_i3(path: Path) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    columns = ["term_id", "candidate_group", "proposed_decision", "semantic_category"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=columns):
        for row in batch.to_pylist():
            lookup[str(row["term_id"])] = {key: row[key] for key in columns[1:]}
    return lookup


def validate_candidate_keys(path: Path) -> dict[str, int]:
    """Validate the C vocabulary without silently collapsing duplicate keys."""
    term_ids: set[str] = set()
    keys: set[tuple[str, str]] = set()
    rows = 0
    duplicates_by_id = 0
    duplicates_by_key = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=["term_id", "normalized_term", "unit_type"]):
        for row in batch.to_pylist():
            rows += 1
            term_id = str(row["term_id"])
            key = (str(row["unit_type"]), str(row["normalized_term"]))
            if term_id in term_ids:
                duplicates_by_id += 1
            if key in keys:
                duplicates_by_key += 1
            term_ids.add(term_id)
            keys.add(key)
    if duplicates_by_id or duplicates_by_key:
        raise ValueError(f"duplicate candidate identities: term_id={duplicates_by_id}, key={duplicates_by_key}")
    return {"rows": rows, "unique_term_ids": len(term_ids), "unique_candidate_keys": len(keys), "duplicate_term_ids": duplicates_by_id, "duplicate_candidate_keys": duplicates_by_key}


def write_outputs(config: dict[str, Any], candidate: Path, historical: Path, support: dict[str, Any]) -> dict[str, Any]:
    outputs = {name: ROOT / relative for name, relative in config["outputs"].items()}
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(f"refusing to overwrite revised I3 output: {path}")
    source_columns = pq.ParquetFile(candidate).schema_arrow.names
    key_validation = validate_candidate_keys(candidate)
    added_columns = [
        "historical_i3_candidate_group", "historical_i3_proposed_decision", "historical_i3_semantic_category",
        "revised_candidate_group", "revised_review_priority", "revised_contrast_evidence",
        "revised_c_positive", "revised_a_supported_positive", "revised_b_supported_positive",
        "revised_auxiliary_conflict", "revised_support_assessment", "revised_human_review_required",
    ]
    all_columns = source_columns + added_columns
    outputs["parquet"].parent.mkdir(parents=True, exist_ok=True)
    outputs["csv"].parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    csv_handle = outputs["csv"].open("w", encoding="utf-8", newline="")
    csv_writer: csv.DictWriter | None = None
    counts: Counter[str] = Counter()
    historical_lookup = load_historical_i3(historical)
    total = 0
    try:
        for batch in pq.ParquetFile(candidate).iter_batches(batch_size=8192, columns=source_columns):
            rows = []
            for row in batch.to_pylist():
                original = dict(row)
                if original["support_flags"] is None:
                    original["support_flags"] = {
                        "contrast_a_teaches": False,
                        "contrast_a_discusses": False,
                        "contrast_b_prompt": False,
                        "contrast_b_fineweb": False,
                    }
                else:
                    original["support_flags"] = json.loads(original["support_flags"])
                classified = classify_revised(original, support)
                output = dict(row)
                historical_fields = historical_lookup.get(str(row["term_id"]), {})
                output["historical_i3_candidate_group"] = historical_fields.get("candidate_group")
                output["historical_i3_proposed_decision"] = historical_fields.get("proposed_decision")
                output["historical_i3_semantic_category"] = historical_fields.get("semantic_category")
                output.update(classified)
                rows.append(output)
                counts[classified["revised_candidate_group"]] += 1
            frame = pd.DataFrame(rows, columns=all_columns)
            numeric_columns = [
                "teaches_count", "discusses_count", "teaches_doc_freq", "discusses_doc_freq",
                "teaches_chunk_freq", "discusses_chunk_freq", "contrast_a_score", "prompt_count",
                "fineweb_count", "prompt_doc_freq", "fineweb_doc_freq", "prompt_chunk_freq",
                "fineweb_chunk_freq", "contrast_b_score", "related_count", "unrelated_count",
                "related_chunk_freq", "unrelated_chunk_freq", "related_parent_document_freq",
                "unrelated_parent_document_freq", "contrast_c_score",
            ]
            for column in numeric_columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
            string_columns = [
                "term_id", "normalized_term", "unit_type", "support_flags", "source_examples",
                "historical_i3_candidate_group", "historical_i3_proposed_decision", "historical_i3_semantic_category",
                "contrast_c_score_statistic", "contrast_c_support_status",
                "contrast_c_insufficient_support_reason", "contrast_c_source_examples",
                "contrast_c_configuration_version", "revised_candidate_group",
                "revised_review_priority", "revised_contrast_evidence", "revised_support_assessment",
            ]
            for column in string_columns:
                frame[column] = frame[column].astype("string")
            for column in ("revised_c_positive", "revised_a_supported_positive", "revised_b_supported_positive", "revised_auxiliary_conflict", "revised_human_review_required"):
                frame[column] = frame[column].astype(bool)
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(outputs["parquet"], table.schema, compression="zstd")
            writer.write_table(table)
            if csv_writer is None:
                csv_writer = csv.DictWriter(csv_handle, fieldnames=all_columns, extrasaction="ignore")
                csv_writer.writeheader()
            csv_writer.writerows(rows)
            total += len(rows)
    finally:
        if writer is not None:
            writer.close()
        csv_handle.close()
    outputs["config_copy"].write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hashes = {name: sha256_file(path) for name, path in outputs.items() if name in {"parquet", "csv", "config_copy"}}
    return {"total": total, "group_counts": dict(counts), "hashes": hashes, "outputs": outputs, "key_validation": key_validation}


def write_report(config: dict[str, Any], result: dict[str, Any], input_hash: str) -> None:
    path = ROOT / config["outputs"]["report"]
    if path.exists():
        raise FileExistsError(path)
    lines = [
        "# Step I3 — Revised C-primary Candidate Classification", "",
        "**Status: REVIEW PRIORITIZATION ONLY — HUMAN REVIEW REQUIRED**", "",
        "This run preserves the frozen Contrast C table and all A/B/C evidence. It adds deterministic C-primary review tags; it does not select lexicon entries, modify historical I1/I2/I3 artifacts, tune a threshold, or use evaluation data.", "",
        f"- Contrast C input SHA-256: `{input_hash}`",
        f"- Candidates classified: **{result['total']}**",
        f"- Unique candidate keys: **{result['key_validation']['unique_candidate_keys']}**",
        f"- Duplicate candidate keys: **{result['key_validation']['duplicate_candidate_keys']}**", "",
        "## Classification policy", "",
        "Contrast C is primary. A and B are independent auxiliary tags using the existing support rules. Positive score means `score > 0` among rows with sufficient support; no new numeric cutoff is introduced and scores are never combined.", "",
        "| Revised group | Count |", "|---|---:|",
    ]
    for key, value in sorted(result["group_counts"].items()):
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Outputs", "", f"- Review Parquet SHA-256: `{result['hashes']['parquet']}`", f"- Review CSV SHA-256: `{result['hashes']['csv']}`", f"- Config copy SHA-256: `{result['hashes']['config_copy']}`", "", "## Limitations", "", "- These groups prioritize review; they are not human labels or lexicon inclusion decisions.", "- Contrast C is estimated from 377 related chunks and 173 unrelated chunks across the recorded parent-document supports; it is not a corpus-prevalence estimate.", "- Prompt concentration, missing Step E `source_name`, and the canonical-C5 text reconciliation limitation remain inherited from I2.1.", "- Revised I3.1 clustering and I4 human review remain pending.", "", "## Stop condition", "", "The revised I3 table is complete. No lexicon was frozen and no downstream filtering or evaluation was run."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    candidate, historical = verify_input(config)
    support = json.loads((ROOT / "data/lexicon/i1_processing_config.json").read_text(encoding="utf-8"))["support"]
    result = write_outputs(config, candidate, historical, support)
    write_report(config, result, sha256_file(candidate))
    reconciliation_path = result["outputs"]["reconciliation_report"]
    reconciliation_path.parent.mkdir(parents=True, exist_ok=True)
    reconciliation_lines = [
        "# Step I3 — Revised Candidate Reconciliation", "",
        "**Status: PASS_WITH_DOCUMENTED_LIMITATION**", "",
        f"- Candidate rows: **{result['total']}**",
        f"- Unique candidate keys: **{result['key_validation']['unique_candidate_keys']}**",
        f"- Duplicate candidate keys: **{result['key_validation']['duplicate_candidate_keys']}**",
        f"- Input Contrast C SHA-256: `{sha256_file(candidate)}`", "",
        "| Revised group | Count |", "|---|---:|",
    ]
    for key, value in sorted(result["group_counts"].items()):
        reconciliation_lines.append(f"| {key} | {value} |")
    reconciliation_lines += ["", "Every Contrast C row was emitted exactly once. Null scores were not converted to zero; sufficient-support non-positive scores are classified separately from insufficient-support rows. Historical I1/I2/I3 artifacts were not modified. The C5 text discrepancy remains documented in the upstream Contrast C manifest."]
    reconciliation_path.write_text("\n".join(reconciliation_lines) + "\n", encoding="utf-8")
    manifest_path = result["outputs"]["manifest"]
    manifest = {
        "step": "I3",
        "status": "PASS_WITH_DOCUMENTED_LIMITATION",
        "implementation_version": config["policy_version"],
        "classification_groups": ["C_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "C_A_B_SUPPORTED", "A_ONLY", "B_ONLY", "AMBIGUOUS_OR_CONFLICTING", "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT"],
        "classification_precedence": [
            "C_A_B_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "AMBIGUOUS_OR_CONFLICTING", "C_SUPPORTED",
            "A_ONLY", "B_ONLY", "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT",
        ],
        "input_artifacts": config["input_artifacts"],
        "input_candidate_sha256": sha256_file(candidate),
        "candidate_rows": result["total"],
        "unique_candidate_keys": result["key_validation"]["unique_candidate_keys"],
        "duplicate_candidate_keys": result["key_validation"]["duplicate_candidate_keys"],
        "group_counts": result["group_counts"],
        "output_hashes": {
            "parquet": result["hashes"]["parquet"],
            "csv": result["hashes"]["csv"],
            "config_copy": result["hashes"]["config_copy"],
            "audit_report": sha256_file(result["outputs"]["report"]),
            "reconciliation_report": sha256_file(reconciliation_path),
        },
        "scope_exclusions": ["clustering", "human_review", "lexicon_freeze", "evaluation_slice"],
        "historical_artifacts_mutated": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["hashes"]["manifest"] = sha256_file(manifest_path)
    result["hashes"]["audit_report"] = sha256_file(result["outputs"]["report"])
    result["hashes"]["reconciliation_report"] = sha256_file(reconciliation_path)
    print(json.dumps({"total": result["total"], "group_counts": result["group_counts"], "hashes": result["hashes"]}, sort_keys=True))


if __name__ == "__main__":
    main()
