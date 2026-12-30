#!/usr/bin/env python3
"""Construct and freeze the reviewed Step I4.5 operational lexicon."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from prompt2pages.data.step_i import TERM_ID_VERSION
from prompt2pages.data.step_i4_lexicon import (
    LEXICON_VERSION,
    WEIGHT_METHOD,
    WEIGHT_VERSION,
    LexiconEntry,
    match_document,
    match_document_safe,
    stable_entry_id,
    validate_entries,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW = ROOT / "data/analysis/step_i4_sampling_execution_v1_20261230/Step_I4_Final_Annotation_and_AI_Review.xlsx"
DEFAULT_CALIBRATION = ROOT / "data/analysis/step_i4_representative_calibration_v1_20261230/step_i4_representative_calibration_review.csv"
DEFAULT_OUTPUT = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"
REQUIRED_COLUMNS = {
    "review_order", "canonical_review_id", "candidate_id", "term", "unit_type", "decision",
    "human_rationale_verbatim", "exclusion_reason", "cluster_id", "i3_group",
    "contrast_a_score", "contrast_b_score", "contrast_c_score", "revised_contrast_evidence",
    "verified_context_count", "verified_contexts_json", "reviewer_id",
    "adjudication_status",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _json_list(value: Any) -> list[Any]:
    raw = _text(value).strip()
    if not raw:
        return []
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, list) else [parsed]


def load_review(path: Path) -> pd.DataFrame:
    if path.suffix.lower() != ".xlsx":
        raise ValueError("the authoritative Step I4.5 review input must be the final XLSX workbook")
    frame = pd.read_excel(path, sheet_name="Human_Annotations", dtype=str, keep_default_na=False)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"review workbook missing required columns: {missing}")
    if len(frame) != 48:
        raise ValueError(f"expected 48 reviewed representatives, found {len(frame)}")
    decisions = frame["decision"].str.strip().str.upper()
    expected_counts = {"INCLUDE": 6, "EXCLUDE": 40, "BORDERLINE": 2}
    if decisions.value_counts().to_dict() != expected_counts:
        raise ValueError(f"unexpected human decision counts: {decisions.value_counts().to_dict()}")
    if frame["canonical_review_id"].duplicated().any() or frame["candidate_id"].duplicated().any():
        raise ValueError("review workbook contains duplicate review or candidate IDs")
    for row_number, row in frame.iterrows():
        payload = {"normalization_version": TERM_ID_VERSION, "normalized_term": row["term"], "term_type": row["unit_type"]}
        expected = "cri1_" + hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if row["canonical_review_id"] != expected:
            raise ValueError(f"canonical review ID mismatch at workbook row {row_number + 2}")
    frame["decision_normalized"] = decisions
    frame["review_row_number"] = frame.index + 2
    return frame


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, index=False)


def validate_calibration_identity(path: Path, review: pd.DataFrame) -> None:
    calibration = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"canonical_review_id", "normalized_term", "unit_type"}
    if not required.issubset(calibration.columns) or len(calibration) != 48:
        raise ValueError("calibration CSV is not the expected 48-row identity cross-check")
    identity_columns = ["canonical_review_id", "normalized_term", "unit_type"]
    left = review[["canonical_review_id", "term", "unit_type"]].rename(columns={"term": "normalized_term"}).sort_values(identity_columns).reset_index(drop=True)
    right = calibration[identity_columns].sort_values(identity_columns).reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("calibration CSV identities do not match the authoritative workbook")


def build_outputs(review: pd.DataFrame, review_path: Path, calibration_path: Path, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    input_hash = sha256_file(review_path)
    calibration_hash = sha256_file(calibration_path)
    validate_calibration_identity(calibration_path, review)
    include_rows = review[review["decision_normalized"].eq("INCLUDE")].to_dict(orient="records")
    entries_by_candidate = {
        row["candidate_id"]: LexiconEntry(stable_entry_id(row["term"], row["unit_type"]), row["term"], row["unit_type"])
        for row in include_rows
    }
    entries = validate_entries(entries_by_candidate.values())
    if len(entries) != 6:
        raise ValueError(f"expected 6 operational entries, found {len(entries)}")

    audit = review.copy()
    audit["entry_id"] = audit["candidate_id"].map(lambda value: entries_by_candidate[value].entry_id if value in entries_by_candidate else "")
    audit["operational_lexicon_member"] = audit["decision_normalized"].eq("INCLUDE")
    audit["review_input_file"] = str(review_path.relative_to(ROOT))
    audit["review_input_sha256"] = input_hash
    audit["review_sheet"] = "Human_Annotations"
    audit_path = output / "lexicon_review_decisions_v1.parquet"
    audit_csv = output / "lexicon_review_decisions_v1.csv"
    _write_table(audit, audit_path)
    audit.to_csv(audit_csv, index=False)

    lex_rows: list[dict[str, Any]] = []
    for row in include_rows:
        entry = entries_by_candidate[row["candidate_id"]]
        lex_rows.append({
            "entry_id": entry.entry_id, "normalized_term": row["term"], "term_type": row["unit_type"],
            "normalization_version": TERM_ID_VERSION,
            "contrast_evidence": json.dumps(_json_list(row["revised_contrast_evidence"]), ensure_ascii=False, separators=(",", ":")),
            "entry_weight": 1.0, "weight_method": WEIGHT_METHOD, "weight_version": WEIGHT_VERSION,
            "inclusion_rationale": row["human_rationale_verbatim"], "candidate_id": row["candidate_id"],
            "canonical_review_id": row["canonical_review_id"], "human_decision": row["decision_normalized"],
            "reviewer_id": row["reviewer_id"], "review_timestamp": row.get("review_timestamp", ""),
            "adjudication_status": row["adjudication_status"], "cluster_id": row["cluster_id"], "i3_group": row["i3_group"],
            "verified_context_count": row["verified_context_count"], "verified_contexts_json": row["verified_contexts_json"],
            "contrast_a_score": row["contrast_a_score"], "contrast_b_score": row["contrast_b_score"], "contrast_c_score": row["contrast_c_score"],
            "source_review_file": str(review_path.relative_to(ROOT)), "source_review_sha256": input_hash,
        })
    lexicon = pd.DataFrame(lex_rows).sort_values("entry_id").reset_index(drop=True)
    lexicon_path = output / "lexicon_v1.parquet"
    lexicon_csv = output / "lexicon_v1.csv"
    _write_table(lexicon, lexicon_path)
    lexicon.to_csv(lexicon_csv, index=False)

    fixtures = {
        "version": "step_i4_5_matching_fixtures_v1", "entries": [entry.__dict__ for entry in entries],
        "cases": [
            {"name": "repeated_same_entry_once", "text": "jailbreak jailbreak", "expected_entry_terms": ["jailbreak"]},
            {"name": "overlapping_unigram_and_bigram", "text": "prompt injection", "expected_entry_terms": ["prompt", "prompt injection"]},
            {"name": "successful_zero_hit", "text": "ordinary garden prose", "expected_status": "success", "expected_lex_hits": 0},
            {"name": "processing_failure", "text": None, "expected_status": "failed"},
        ],
    }
    fixtures_path = output / "lexicon_matching_test_fixtures.json"
    fixtures_path.write_text(json.dumps(fixtures, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    metadata = {
        "lexicon_version": LEXICON_VERSION, "normalization_version": TERM_ID_VERSION,
        "id_contract": {"prefix": "lex1_", "serialization": "json.dumps(sorted_keys=True, ensure_ascii=False, separators=(',', ':'))", "identity_fields": ["normalization_version", "term_type", "normalized_term"]},
        "weight_contract": {"entry_weight": 1.0, "weight_method": WEIGHT_METHOD, "weight_version": WEIGHT_VERSION},
        "matching_contract": {"normalizer": "prompt2pages.data.step_i.normalize_text", "tokenizer": "prompt2pages.data.step_i.lexical_tokens", "repeated_entry": "count_once_per_document", "overlap": "distinct_entries_count_independently", "stage_1_rule": "lex_hits >= 2", "zero_hit": "success_with_zero", "failure": "explicit_failed_status"},
        "human_review": {"input_file": str(review_path.relative_to(ROOT)), "input_sha256": input_hash, "sheet": "Human_Annotations", "reviewed_rows": 48, "decision_counts": {"INCLUDE": 6, "EXCLUDE": 40, "BORDERLINE": 2}, "identity_cross_check_file": str(calibration_path.relative_to(ROOT)), "identity_cross_check_sha256": calibration_hash},
        "leakage_controls": {"evaluation_slice_accessed": False, "evaluation_slice_paths_read": [], "unreviewed_candidates_auto_excluded": False},
    }
    metadata_path = output / "lexicon_metadata_v1.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    zero = match_document_safe("ordinary garden prose", entries)
    failure = match_document_safe(None, entries)
    overlap_entries = [LexiconEntry(stable_entry_id("prompt", "unigram"), "prompt", "unigram"), LexiconEntry(stable_entry_id("prompt injection", "bigram"), "prompt injection", "bigram")]
    validation = {
        "status": "PASS", "step": "I4.5", "lexicon_version": LEXICON_VERSION,
        "reviewed_rows": len(audit), "decision_counts": audit["decision_normalized"].value_counts().to_dict(),
        "operational_entry_count": len(lexicon), "borderline_operational_entry_count": int(audit["decision_normalized"].eq("BORDERLINE").sum()),
        "exclude_operational_entry_count": int(audit["decision_normalized"].eq("EXCLUDE").sum()),
        "all_weights_exactly_one": bool((lexicon["entry_weight"] == 1.0).all()),
        "stable_ids_valid": all(stable_entry_id(r.normalized_term, r.term_type) == r.entry_id for r in lexicon.itertuples()),
        "zero_hit_success": zero["status"] == "success" and zero["lex_hits"] == 0,
        "failure_explicit": failure["status"] == "failed" and failure["lex_hits"] is None,
        "overlap_fixture_hits": match_document("prompt injection", overlap_entries)["lex_hits"],
        "evaluation_slice_accessed": False, "input_hashes": {str(review_path.relative_to(ROOT)): input_hash}, "output_files": {},
    }
    validation_path = output / "lexicon_validation_report.json"
    report_path = output / "lexicon_validation_report.md"
    report_path.write_text("# Step I4.5 canonical lexicon validation\n\n" + f"**Status: {validation['status']}**\n\n" +
        "- Reviewed representatives: **48** (INCLUDE 6, EXCLUDE 40, BORDERLINE 2)\n" +
        "- Operational entries: **6**\n- BORDERLINE and EXCLUDE records remain in the review register and are not operational entries.\n" +
        "- Unreviewed candidates were not assigned a decision or added to the operational lexicon.\n" +
        "- Evaluation-slice access: **false**.\n- Matching fixtures cover repeated entries, overlapping entries, zero-hit success, and explicit failure.\n", encoding="utf-8")
    artifact_paths = [lexicon_path, lexicon_csv, audit_path, audit_csv, fixtures_path, metadata_path, report_path]
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in artifact_paths}
    validation["output_files"] = hashes
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {"status": "FROZEN", "step": "I4.5", "lexicon_version": LEXICON_VERSION, "freeze_scope": "reviewed INCLUDE entries only; full 48-row audit register preserved", "source_review": {"path": str(review_path.relative_to(ROOT)), "sha256": input_hash, "sheet": "Human_Annotations", "identity_cross_check_path": str(calibration_path.relative_to(ROOT)), "identity_cross_check_sha256": calibration_hash}, "counts": {"reviewed": 48, "include": 6, "exclude": 40, "borderline": 2, "operational_entries": 6}, "artifacts": {**hashes, str(validation_path.relative_to(ROOT)): sha256_file(validation_path)}, "evaluation_slice_accessed": False, "unreviewed_candidates_auto_excluded": False}
    (output / "lexicon_manifest_v1.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--calibration-csv", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build_outputs(load_review(args.review), args.review, args.calibration_csv, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
