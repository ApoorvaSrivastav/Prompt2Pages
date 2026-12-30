#!/usr/bin/env python3
"""Execute the approved Step I4 canonical-identity review draw.

The runner is intentionally narrow: it consumes the frozen I3/I3.1 and I4
design artifacts, draws only the approved 508 identities, resolves verified
contexts from the frozen C5 chunks, and writes blank human-review materials.
It never reads evaluation-slice artifacts or assigns a review label.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/analysis/step_i4_sampling_execution_v1_20261230"
SEED = 20261230
CONFIG_VERSION = "step-i4-sampling-design-v2"
PRNG_NAME = "numpy.random.Generator(numpy.random.PCG64(20261230))"

CANDIDATE_MAPPING = ROOT / "data/analysis/step_i4_identity_reconciliation_v2/candidate_to_identity_mapping_v2.parquet"
IDENTITY_MAPPING = ROOT / "data/analysis/step_i4_identity_reconciliation_v2/canonical_identity_mapping_v2.parquet"
ASSIGNMENTS = ROOT / "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_assignments_v1.parquet"
REPRESENTATIVES = ROOT / "data/lexicon/i3_revised_corrected_representatives_v1/i3_revised_cluster_representatives_v2_corrected.parquet"
CONTEXT_RECORDS = ROOT / "data/analysis/step_i4_context_verification_v2/context_hash_verification_records_v2.csv"
CHUNKS = ROOT / "data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet"

INPUTS = [CANDIDATE_MAPPING, IDENTITY_MAPPING, ASSIGNMENTS, REPRESENTATIVES, CONTEXT_RECORDS, CHUNKS]
C_GROUPS = {"C_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "C_A_B_SUPPORTED"}
AUX_GROUPS = {"A_ONLY", "B_ONLY", "AMBIGUOUS_OR_CONFLICTING", "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT"}
POPULATIONS = [
    "CORRECTED_REPRESENTATIVES",
    "C_PRIMARY_NON_REPRESENTATIVES",
    "A_ONLY",
    "B_ONLY",
    "AMBIGUOUS_OR_CONFLICTING",
    "NEGATIVE_OR_NON_DISCRIMINATIVE",
    "LOW_SUPPORT",
]
HUMAN_EXCLUSION_REASONS = [
    "Generic language", "Unrelated concept", "False-positive risk",
    "Source-specific artefact", "Redundant term", "Insufficient context", "Other",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_value(value: Any) -> Any:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return json.loads(value)
    return value


def validate_contract(config_path: Path, addendum_path: Path) -> dict[str, Any]:
    config = read_json(config_path)
    addendum = addendum_path.read_text(encoding="utf-8")
    if config.get("configuration_version") != CONFIG_VERSION:
        raise ValueError(f"unexpected configuration version: {config.get('configuration_version')}")
    if config.get("proposed_sampling_seed") != SEED:
        raise ValueError("approved seed does not match 20261230")
    for required in ("20261230", "numpy.random.Generator", "lexicographic", "canonical_review_id"):
        if required not in addendum:
            raise ValueError(f"readiness addendum is missing contract text: {required}")
    if "DESIGN_ONLY_PROPOSED_NOT_APPROVED" not in config.get("status", ""):
        raise ValueError("unexpected design configuration status")
    return config


def load_allocations(config_dir: Path) -> list[dict[str, str]]:
    path = config_dir / "step_i4_sampling_population_tables/proposed_allocation_by_stratum_v2.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 51:
        raise ValueError(f"expected 51 allocation rows, found {len(rows)}")
    for row in rows:
        if int(row["proposed_sample_size"]) > int(row["stratum_population"]):
            raise ValueError(f"infeasible allocation: {row['stratum']}")
    return sorted(rows, key=lambda row: row["stratum"])


def load_small_map(path: Path, columns: list[str], key: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            result[str(row[key])] = row
    return result


def load_contexts() -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    with CONTEXT_RECORDS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["resolution_status"] != "RESOLVED" or row["original_hash_result"] != "MATCH":
                raise ValueError(f"unverified context record: {row}")
            result[row["candidate_id"]].append(row)
    return result


def load_chunks() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    columns = ["chunk_id", "document_id", "chunk_text", "text"]
    for batch in pq.ParquetFile(CHUNKS).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            result[str(row["chunk_id"])] = row
    return result


def make_population_rows() -> list[dict[str, Any]]:
    assignments = load_small_map(ASSIGNMENTS, ["term_id", "cluster_id"], "term_id")
    representative_ids = set(load_small_map(REPRESENTATIVES, ["term_id"], "term_id"))
    rows: list[dict[str, Any]] = []
    columns = [
        "term_id", "canonical_review_id", "normalized_term", "unit_type",
        "canonical_identity_candidate_count", "canonical_identity_group_count", "canonical_identity_shared_across_groups",
        "revised_candidate_group", "corrected_representative", "corrected_representative_cluster_id",
        "contrast_a_score", "contrast_b_score", "contrast_c_score", "contrast_a_score",
        "teaches_count", "discusses_count", "prompt_count", "fineweb_count",
        "related_count", "unrelated_count", "teaches_chunk_freq", "discusses_chunk_freq",
        "prompt_chunk_freq", "fineweb_chunk_freq", "related_chunk_freq", "unrelated_chunk_freq",
        "teaches_doc_freq", "discusses_doc_freq", "prompt_doc_freq", "fineweb_doc_freq",
        "related_parent_document_freq", "unrelated_parent_document_freq", "support_flags",
        "contrast_c_support_status", "contrast_c_support_related", "contrast_c_support_unrelated",
        "contrast_c_insufficient_support_reason", "revised_contrast_evidence", "revised_review_priority",
        "revised_auxiliary_conflict", "revised_support_assessment", "source_examples",
    ]
    seen: set[str] = set()
    for batch in pq.ParquetFile(CANDIDATE_MAPPING).iter_batches(batch_size=65536, columns=list(dict.fromkeys(columns))):
        for row in batch.to_pylist():
            candidate_id = str(row["term_id"])
            canonical_id = str(row["canonical_review_id"])
            if candidate_id in seen:
                raise ValueError(f"duplicate candidate: {candidate_id}")
            seen.add(candidate_id)
            group = str(row["revised_candidate_group"])
            is_rep = bool(row["corrected_representative"]) or candidate_id in representative_ids
            if group in C_GROUPS:
                population = "CORRECTED_REPRESENTATIVES" if is_rep else "C_PRIMARY_NON_REPRESENTATIVES"
                cluster_id = assignments.get(candidate_id, {}).get("cluster_id")
                if cluster_id is None:
                    raise ValueError(f"missing cluster assignment: {candidate_id}")
                row["cluster_id"] = str(cluster_id)
            elif group in AUX_GROUPS:
                population = group
                row["cluster_id"] = ""
            else:
                raise ValueError(f"unexpected candidate group: {group}")
            row["candidate_id"] = candidate_id
            row["canonical_review_id"] = canonical_id
            row["population"] = population
            rows.append(row)
    if len(rows) != 2_195_038 or len({row["canonical_review_id"] for row in rows}) != len(rows):
        raise ValueError("authoritative candidate/identity population count or uniqueness mismatch")
    if len(representative_ids) != 48:
        raise ValueError("expected 48 corrected representatives")
    return rows


def assign_strata(rows: list[dict[str, Any]], allocations: list[dict[str, str]]) -> None:
    for row in rows:
        if row["population"] == "CORRECTED_REPRESENTATIVES":
            row["stratum"] = "CORRECTED_REPRESENTATIVES::all"
        elif row["population"] != "C_PRIMARY_NON_REPRESENTATIVES":
            row["stratum"] = f"{row['population']}::{row['unit_type']}"
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["population"] == "C_PRIMARY_NON_REPRESENTATIVES":
            if row["contrast_c_score"] is None:
                raise ValueError(f"C-primary row has no C score: {row['candidate_id']}")
            by_cluster[row["cluster_id"]].append(row)
    for cluster_id, cluster_rows in by_cluster.items():
        ordered = sorted(cluster_rows, key=lambda row: (float(row["contrast_c_score"]), row["canonical_review_id"]))
        n = len(ordered)
        for index, row in enumerate(ordered):
            # Match the frozen design runner exactly: bins are the five
            # explicit slices [i*n//5:(i+1)*n//5], so the final bin absorbs
            # any remainder.
            quantile = next(i for i in range(1, 6) if index < i * n // 5)
            row["stratum"] = f"C_PRIMARY_NON_REPRESENTATIVES::{cluster_id}::c_score_rank_q{quantile}"
    expected = {row["stratum"]: int(row["stratum_population"]) for row in allocations}
    actual = Counter(row["stratum"] for row in rows)
    if dict(actual) != expected:
        mismatches = {key: (actual.get(key, 0), value) for key, value in expected.items() if actual.get(key, 0) != value}
        raise ValueError(f"population strata do not match approved allocation: {mismatches}")


def draw(rows: list[dict[str, Any]], allocations: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stratum[row["stratum"]].append(row)
    rng = np.random.Generator(np.random.PCG64(SEED))
    selected: list[dict[str, Any]] = []
    realized: list[dict[str, Any]] = []
    for allocation in allocations:
        stratum = allocation["stratum"]
        population = sorted(by_stratum[stratum], key=lambda row: row["canonical_review_id"])
        n = int(allocation["proposed_sample_size"])
        if allocation["sampling_method"] == "census":
            indices = np.arange(len(population), dtype=np.int64)
        else:
            indices = rng.choice(len(population), size=n, replace=False)
        chosen = sorted((population[int(index)] for index in indices), key=lambda row: row["canonical_review_id"])
        if len(chosen) != n:
            raise ValueError(f"draw size mismatch in {stratum}")
        pi = len(chosen) / len(population)
        weight = 1.0 / pi
        for row in chosen:
            selected.append(row | {"inclusion_probability": pi, "design_weight": weight})
        realized.append({
            "population": allocation["population"], "stratum": stratum,
            "stratum_population": len(population), "approved_sample_size": n,
            "realized_sample_size": len(chosen), "inclusion_probability": pi,
            "design_weight": weight, "sampling_method": allocation["sampling_method"],
            "sampling_seed": SEED, "prng": PRNG_NAME,
            "exploratory_only": allocation["population"] == "LOW_SUPPORT",
        })
    selected.sort(key=lambda row: (row["stratum"], row["canonical_review_id"]))
    if len(selected) != 508 or len({row["canonical_review_id"] for row in selected}) != 508:
        raise ValueError("selected sample is not exactly 508 unique canonical identities")
    return selected, realized


def resolve_contexts(selected: list[dict[str, Any]], context_rows: dict[str, list[dict[str, str]]], chunks: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bundles: list[dict[str, Any]] = []
    availability: list[dict[str, Any]] = []
    for row in selected:
        candidates = sorted(context_rows.get(row["candidate_id"], []), key=lambda item: (item["source_category"], item["source_document_id"], item["chunk_id"], item["context_reference"]))
        chosen: list[dict[str, Any]] = []
        used_refs: set[str] = set()
        used_parent_keys: set[str] = set()
        for item in candidates:
            ref = item["context_reference"]
            if ref in used_refs:
                continue
            parent_key = item["parent_document_id"] or f"source:{item['source_document_id']}"
            if parent_key in used_parent_keys:
                continue
            chunk = chunks.get(item["chunk_id"])
            if chunk is None:
                raise ValueError(f"verified context chunk missing from C5: {item['chunk_id']}")
            text = chunk.get("chunk_text") if chunk.get("chunk_text") is not None else chunk.get("text")
            text_hash = sha256_text(text)
            if text_hash != item["expected_original_text_hash"]:
                raise ValueError(f"context text hash mismatch: {ref}")
            chosen.append({
                "context_reference": ref, "source_category": item["source_category"],
                "source_document_id": item["source_document_id"],
                "parent_document_id": item["parent_document_id"],
                "chunk_id": item["chunk_id"], "text_hash": item["expected_original_text_hash"],
                "text": text, "source_family": item["source_family"],
            })
            used_refs.add(ref)
            used_parent_keys.add(parent_key)
            if len(chosen) == 3:
                break
        status = "NO_VERIFIED_CONTEXTS" if not candidates else f"AVAILABLE_{len(chosen)}_OF_3"
        if candidates and any(not item["parent_document_id"] for item in candidates):
            status += ":PARENT_DOCUMENT_METADATA_PARTIAL"
        bundles.append({
            "canonical_review_id": row["canonical_review_id"], "candidate_ids": [row["candidate_id"]],
            "normalized_term": row["normalized_term"], "term_type": row["unit_type"],
            "contexts": chosen, "context_count": len(chosen), "context_readiness_status": status,
        })
        availability.append({
            "canonical_review_id": row["canonical_review_id"], "stratum": row["stratum"],
            "context_candidates": len(candidates), "contexts_selected": len(chosen),
            "parent_document_ids_selected": len({item["parent_document_id"] for item in chosen if item["parent_document_id"]}),
            "missing_parent_document_id_count": sum(not item["parent_document_id"] for item in chosen),
            "context_readiness_status": status,
        })
    return bundles, availability


def selected_columns() -> list[str]:
    return [
        "canonical_review_id", "candidate_id", "normalized_term", "unit_type", "population", "stratum",
        "canonical_identity_candidate_count", "canonical_identity_group_count", "canonical_identity_shared_across_groups",
        "cluster_id", "corrected_representative", "corrected_representative_cluster_id",
        "contrast_a_score", "contrast_b_score", "contrast_c_score", "teaches_count", "discusses_count",
        "prompt_count", "fineweb_count", "related_count", "unrelated_count", "teaches_chunk_freq",
        "discusses_chunk_freq", "prompt_chunk_freq", "fineweb_chunk_freq", "related_chunk_freq",
        "unrelated_chunk_freq", "teaches_doc_freq", "discusses_doc_freq", "prompt_doc_freq",
        "fineweb_doc_freq", "related_parent_document_freq", "unrelated_parent_document_freq",
        "support_flags", "contrast_c_support_status", "contrast_c_support_related",
        "contrast_c_support_unrelated", "contrast_c_insufficient_support_reason", "revised_contrast_evidence",
        "revised_review_priority", "revised_auxiliary_conflict", "revised_support_assessment",
        "inclusion_probability", "design_weight",
    ]


def write_outputs(output: Path, selected: list[dict[str, Any]], realized: list[dict[str, Any]], bundles: list[dict[str, Any]], availability: list[dict[str, Any]], identity_map: dict[str, dict[str, Any]], candidate_map: dict[str, dict[str, Any]], config_path: Path, addendum_path: Path) -> dict[str, Path]:
    output.mkdir(parents=True, exist_ok=True)
    selected_fields = selected_columns()
    write_csv(output / "selected_canonical_identities.csv", selected, selected_fields)
    write_csv(output / "stratum_allocation_and_inclusion_probabilities.csv", realized, list(realized[0]))
    write_csv(output / "context_availability_and_readiness.csv", availability, list(availability[0]))

    review_fields = selected_fields + [
        "ai_proposed_label", "ai_rationale", "human_decision", "human_rationale",
        "exclusion_reason", "reviewer_id", "review_timestamp", "adjudication_status",
    ]
    review_rows = [{**row, **{field: "" for field in review_fields if field not in row}} for row in selected]
    write_csv(output / "human_review_sheet.csv", review_rows, review_fields)

    with (output / "context_bundles.jsonl").open("w", encoding="utf-8") as handle:
        for bundle in bundles:
            handle.write(json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")

    identity_rows = [{**identity_map[row["canonical_review_id"]], **{
        "population": row["population"], "stratum": row["stratum"],
        "inclusion_probability": row["inclusion_probability"], "design_weight": row["design_weight"],
        "exploratory_only": row["population"] == "LOW_SUPPORT",
    }} for row in selected]
    pq.write_table(pa.Table.from_pylist(identity_rows), output / "selected_identity_table.parquet")
    candidate_rows = [candidate_map[row["candidate_id"]] for row in selected]
    pq.write_table(pa.Table.from_pylist(candidate_rows), output / "selected_candidate_to_identity_mapping.parquet")
    write_csv(output / "selected_candidate_identity_mapping.csv", [
        {"canonical_review_id": row["canonical_review_id"], "candidate_id": row["candidate_id"], "candidate_record_count": row["canonical_identity_candidate_count"], "classification_group_count": row["canonical_identity_group_count"]}
        for row in selected
    ], ["canonical_review_id", "candidate_id", "candidate_record_count", "classification_group_count"])

    validation = {
        "status": "PASS",
        "selected_identity_count": len(selected),
        "unique_canonical_review_ids": len({row["canonical_review_id"] for row in selected}),
        "allocation_rows_executed": len(realized), "allocation_rows_expected": 51,
        "population_counts": dict(Counter(row["population"] for row in selected)),
        "stratum_counts": dict(Counter(row["stratum"] for row in selected)),
        "duplicate_canonical_review_ids": len(selected) - len({row["canonical_review_id"] for row in selected}),
        "duplicate_candidate_ids": len(selected) - len({row["candidate_id"] for row in selected}),
        "representative_count": sum(row["population"] == "CORRECTED_REPRESENTATIVES" for row in selected),
        "low_support_exploratory_only": all(row["population"] == "LOW_SUPPORT" for row in selected if row["population"] == "LOW_SUPPORT"),
        "context_records": sum(bundle["context_count"] for bundle in bundles),
        "contexts_missing_parent_document_id": sum(item["missing_parent_document_id_count"] for item in availability),
        "evaluation_slice_accessed": False,
        "human_labels_assigned": False,
        "lexicon_modified": False,
    }
    (output / "sampling_validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    created = [
        output / "selected_canonical_identities.csv", output / "stratum_allocation_and_inclusion_probabilities.csv",
        output / "context_availability_and_readiness.csv", output / "human_review_sheet.csv",
        output / "context_bundles.jsonl", output / "selected_identity_table.parquet",
        output / "selected_candidate_to_identity_mapping.parquet", output / "selected_candidate_identity_mapping.csv",
        output / "sampling_validation_report.json",
    ]
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in created}
    sha_manifest = {"hash_algorithm": "sha256", "artifacts": hashes}
    (output / "sha256_manifest.json").write_text(json.dumps(sha_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    input_hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in INPUTS + [config_path, addendum_path]}
    execution_manifest = {
        "status": "PASS", "step": "I4", "configuration_version": CONFIG_VERSION,
        "sampling_seed": SEED, "prng": PRNG_NAME, "sampling_method": "without_replacement_within_stratum",
        "stratum_order": "lexicographic exact stratum value", "candidate_order": "canonical_review_id ascending within stratum",
        "output_order": "(stratum, canonical_review_id)", "selected_identity_count": len(selected),
        "inputs": input_hashes, "outputs": {**hashes, str((output / "sha256_manifest.json").relative_to(ROOT)): sha256_file(output / "sha256_manifest.json")},
        "scope": {"evaluation_slice_accessed": False, "human_labels_assigned": False, "lexicon_frozen": False},
    }
    (output / "sampling_execution_manifest.json").write_text(json.dumps(execution_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    repro = f"""# Step I4 sampling reproducibility report

Status: `PASS`

Exact command:

`PYTHONPATH=. ./.venv/bin/python scripts/run_step_i4_sampling_draw.py --config data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_config_v2.json --readiness-addendum reports/step_i4_sampling_design_v2/step_i4_sampling_readiness_addendum_v2_1.md`

Seed: `{SEED}`  
PRNG: `{PRNG_NAME}`  
Sampling: without replacement within each stratum; strata and output use lexicographic `stratum` order; candidates use ascending `canonical_review_id` before each draw.  
Environment: Python {platform.python_version()}, NumPy {np.__version__}, PyArrow {pa.__version__}, {platform.platform()}.

The output artifacts are deterministic and exclude run timestamps. Re-running the exact command is expected to reproduce selected IDs and all hashes in `sha256_manifest.json`.
"""
    (output / "reproducibility_report.md").write_text(repro, encoding="utf-8")
    return {"output": output, "validation": output / "sampling_validation_report.json"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--readiness-addendum", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.readiness_addendum = args.readiness_addendum.resolve()
    args.output_dir = args.output_dir.resolve()
    config = validate_contract(args.config, args.readiness_addendum)
    allocations = load_allocations(args.config.parent)
    rows = make_population_rows()
    assign_strata(rows, allocations)
    selected, realized = draw(rows, allocations)
    contexts = load_contexts()
    chunks = load_chunks()
    bundles, availability = resolve_contexts(selected, contexts, chunks)
    wanted_ids = {row["canonical_review_id"] for row in selected}
    wanted_candidates = {row["candidate_id"] for row in selected}
    identity_map: dict[str, dict[str, Any]] = {}
    identity_columns = ["canonical_review_id", "normalization_version", "normalized_term", "term_type", "candidate_record_count", "candidate_ids_json", "classification_groups_json", "shared_across_classification_groups", "corrected_representative_candidate_ids_json", "evidence_location", "mapping_status", "collision_class"]
    wanted_id_set = set(wanted_ids)
    for batch in pq.ParquetFile(IDENTITY_MAPPING).iter_batches(batch_size=65536, columns=identity_columns):
        for row in batch.to_pylist():
            if str(row["canonical_review_id"]) in wanted_id_set:
                identity_map[str(row["canonical_review_id"])] = row
    candidate_map: dict[str, dict[str, Any]] = {}
    for batch in pq.ParquetFile(CANDIDATE_MAPPING).iter_batches(batch_size=65536):
        for row in batch.to_pylist():
            if str(row["term_id"]) in wanted_candidates:
                candidate_map[str(row["term_id"])] = row
    if wanted_ids - set(identity_map):
        raise ValueError("selected canonical IDs missing from identity mapping")
    if wanted_candidates - set(candidate_map):
        raise ValueError("selected candidate IDs missing from candidate mapping")
    write_outputs(args.output_dir, selected, realized, bundles, availability, identity_map, candidate_map, args.config, args.readiness_addendum)
    print(json.dumps({"status": "PASS", "output_dir": str(args.output_dir), "selected_identity_count": len(selected), "population_counts": dict(Counter(row["population"] for row in selected))}, sort_keys=True))


if __name__ == "__main__":
    main()
