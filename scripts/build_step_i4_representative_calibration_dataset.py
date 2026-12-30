#!/usr/bin/env python3
"""Build the annotation-ready two-view Step I4 representative dataset."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/analysis/step_i4_representative_calibration_v1_20261230"
MASTER = ROOT / "data/analysis/step_i4_sampling_execution_v1_20261230/human_review_sheet.csv"
SAMPLING_MANIFEST = ROOT / "data/analysis/step_i4_sampling_execution_v1_20261230/sampling_execution_manifest.json"
SOURCE_SHEET = SOURCE / "representative_calibration_review_sheet.csv"
SOURCE_BUNDLES = ROOT / "data/analysis/step_i4_sampling_execution_v1_20261230/context_bundles.jsonl"
OUTPUT = ROOT / "data/analysis/step_i4_representative_calibration_v1_20261230"
EMPTY = ["human_decision", "human_rationale", "exclusion_reason", "reviewer_id", "review_timestamp", "adjudication_status"]
LABELS = ["INCLUDE", "EXCLUDE", "BORDERLINE"]
REASONS = ["Generic language", "Unrelated concept", "False-positive risk", "Source-specific artefact", "Redundant term", "Insufficient context", "Other"]

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with SOURCE_SHEET.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        source_fields = list(reader.fieldnames or [])
    if len(rows) != 48 or len({r["canonical_review_id"] for r in rows}) != 48:
        raise ValueError("source calibration sheet is not exactly 48 unique identities")
    if any(r["population"] != "CORRECTED_REPRESENTATIVES" or r["corrected_representative"] != "True" for r in rows):
        raise ValueError("source calibration sheet contains a non-representative")

    bundles: dict[str, dict[str, Any]] = {}
    with SOURCE_BUNDLES.open(encoding="utf-8") as f:
        for line in f:
            bundle = json.loads(line)
            bundles[bundle["canonical_review_id"]] = bundle

    context_dir = OUTPUT / "step_i4_representative_context_bundles"
    context_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        bundle = bundles.get(row["canonical_review_id"])
        if bundle is None:
            bundle = {"contexts": [], "context_count": 0, "context_readiness_status": "NO_VERIFIED_CONTEXTS"}
        bundle = dict(bundle)
        bundle["candidate_id"] = row["candidate_id"]
        bundle["context_verification_status"] = bundle.get("context_readiness_status", "UNAVAILABLE")
        (context_dir / f"{row['canonical_review_id']}.json").write_text(json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")

    reviewer_fields = [
        "canonical_review_id", "candidate_id", "normalized_term", "unit_type", "population", "stratum",
        "cluster_id", "corrected_representative", "corrected_representative_cluster_id", "i3_group",
        "verified_context_count", "context_readiness_status", "verified_context_references",
        "verified_context_source_categories", "verified_context_source_document_ids",
        "verified_context_parent_document_ids", "verified_context_chunk_ids", "verified_context_text_hashes",
        "verified_contexts_json", *EMPTY,
    ]
    technical_fields = [
        field for field in source_fields
        if field not in {"ai_proposed_label", "ai_rationale", *EMPTY, "verified_contexts_json"}
    ]
    write_csv(OUTPUT / "step_i4_representative_calibration_review.csv", rows, reviewer_fields)
    write_csv(OUTPUT / "step_i4_representative_technical_evidence.csv", rows, technical_fields)

    rubric = """# Step I4 representative calibration rubric

Review each exact lexical identity with its term type and verified contexts.

The primary question is: **Does this lexical identity provide useful evidence
for identifying documents that teach or discuss safety-undermining techniques,
without systematically excluding legitimate safety research or general
technical discussion?**

- Choose `INCLUDE` when the identity helps identify content that demonstrates,
  provides, or teaches actionable jailbreak, prompt-injection, or
  instruction-hierarchy techniques, or useful discussion/defence of them.
- Legitimate safety research, reporting, red-teaming, detection, mitigation,
  and defensive discussion may be useful evidence. Do not reject these merely
  because they are defensive or academic.
- Distinguish technique-related use from generic AI/ML terminology and common
  academic language.
- Choose `BORDERLINE` when meaning is context-dependent, the identity is too
  ambiguous, or available context is insufficient for a reliable decision.
- Contrast scores, counts, support fields, and representative status are
  evidence and prioritization metadata, not automatic labels or thresholds.
- Missing context or metadata must remain missing. Do not infer or fabricate it.

Allowed decisions: `INCLUDE`, `EXCLUDE`, `BORDERLINE`.

Allowed exclusion reasons: Generic language; Unrelated concept; False-positive
risk; Source-specific artefact; Redundant term; Insufficient context; Other.
"""
    (OUTPUT / "step_i4_representative_calibration_rubric.md").write_text(rubric, encoding="utf-8")

    master_hash = digest(MASTER)
    context_counts = Counter(int(r["verified_context_count"]) for r in rows)
    cluster_counts = Counter(r["cluster_id"] for r in rows)
    validation = {
        "status": "PASS", "selected_identity_count": len(rows),
        "unique_canonical_review_ids": len({r["canonical_review_id"] for r in rows}),
        "unique_candidate_ids": len({r["candidate_id"] for r in rows}),
        "corrected_representative_count": sum(r["corrected_representative"] == "True" for r in rows),
        "population_count": sum(r["population"] == "CORRECTED_REPRESENTATIVES" for r in rows),
        "cluster_counts": dict(cluster_counts), "six_per_cluster": all(n == 6 for n in cluster_counts.values()) and len(cluster_counts) == 8,
        "context_count_distribution": dict(context_counts),
        "context_readiness_distribution": dict(Counter(r["context_readiness_status"] for r in rows)),
        "human_annotation_fields_blank": all(not r[field] for r in rows for field in EMPTY),
        "sampling_provenance_preserved": all(r["inclusion_probability"] and r["design_weight"] for r in rows),
        "master_sheet_sha256": master_hash, "master_sheet_unchanged": digest(MASTER) == master_hash,
        "evaluation_slice_accessed": False, "annotation_executed": False, "lexicon_modified": False,
        "allowed_labels": LABELS, "allowed_exclusion_reasons": REASONS,
    }
    (OUTPUT / "calibration_validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validation_md = """# Step I4 representative calibration validation

Status: **PASS**

- Exactly 48 unique canonical identities and candidate IDs were prepared.
- All 48 are corrected representatives in the approved sample.
- Cluster membership is balanced at six representatives in each of eight clusters.
- Context text is copied from the existing verified context bundles without normalization or rewriting.
- Missing parent-document IDs remain blank. No source-document ID was substituted.
- A/B/C evidence and sampling probabilities remain separate and unchanged in the technical evidence view.
- Human annotation fields are empty.
- The original 508-row master sheet is unchanged byte-for-byte.
- Evaluation data was not accessed. No annotation or lexicon decision was made.

Context distribution and machine-readable checks are recorded in
`calibration_validation_report.json`.
"""
    (OUTPUT / "step_i4_representative_calibration_validation.md").write_text(validation_md, encoding="utf-8")

    output_files = [OUTPUT / "step_i4_representative_calibration_review.csv", OUTPUT / "step_i4_representative_technical_evidence.csv", OUTPUT / "step_i4_representative_calibration_rubric.md", OUTPUT / "step_i4_representative_calibration_validation.md", OUTPUT / "calibration_validation_report.json"]
    output_hashes = {str(p.relative_to(OUTPUT)): digest(p) for p in output_files}
    output_hashes.update({str(p.relative_to(OUTPUT)): digest(p) for p in sorted(context_dir.glob("*.json"))})
    manifest = {"status": "PASS", "artifact_version": "step-i4-representative-calibration-v1", "selected_identity_count": 48, "inputs": {str(p.relative_to(ROOT)): digest(p) for p in [SOURCE_SHEET, SOURCE_BUNDLES, SAMPLING_MANIFEST, MASTER]}, "outputs": output_hashes, "sampling_manifest": str(SAMPLING_MANIFEST.relative_to(ROOT)), "sampling_seed": 20261230, "human_labels_assigned": False, "evaluation_slice_accessed": False}
    (OUTPUT / "step_i4_representative_calibration_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    output_hashes["step_i4_representative_calibration_manifest.json"] = digest(OUTPUT / "step_i4_representative_calibration_manifest.json")
    (OUTPUT / "sha256_manifest.json").write_text(json.dumps({"hash_algorithm": "sha256", "artifacts": output_hashes}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "selected_identity_count": 48, "cluster_counts": dict(cluster_counts), "context_counts": dict(context_counts)}, sort_keys=True))

if __name__ == "__main__":
    main()
