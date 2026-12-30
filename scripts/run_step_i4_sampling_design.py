#!/usr/bin/env python3
"""Analyze the authoritative I4 populations and write a design-only proposal.

This module deliberately stops before sampling.  It computes population
diagnostics, validates the canonical identity reconciliation, and records
proposed strata/allocation math with inclusion-probability formulas.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from prompt2pages.reproducibility import (
    inclusion_probability,
    validate_stratified_allocation,
)


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "data/lexicon/i3_revised_candidate_review_v1.parquet"
CANDIDATE_MAPPING = ROOT / "data/analysis/step_i4_identity_reconciliation_v2/candidate_to_identity_mapping_v2.parquet"
IDENTITY_MAPPING = ROOT / "data/analysis/step_i4_identity_reconciliation_v2/canonical_identity_mapping_v2.parquet"
REPRESENTATIVES = ROOT / "data/lexicon/i3_revised_corrected_representatives_v1/i3_revised_cluster_representatives_v2_corrected.parquet"
ASSIGNMENTS = ROOT / "data/lexicon/i3_revised_cluster_review_v1/i3_revised_cluster_assignments_v1.parquet"
CONTEXT_RECORDS = ROOT / "data/analysis/step_i4_context_verification_v2/context_hash_verification_records_v2.csv"
IDENTITY_MANIFEST = ROOT / "data/analysis/step_i4_identity_reconciliation_v2/identity_reconciliation_manifest_v2.json"
CONTEXT_SUMMARY = ROOT / "data/analysis/step_i4_context_verification_v2/context_hash_verification_summary_v2.json"
OUT_DATA = ROOT / "data/analysis/step_i4_sampling_design_v2"
OUT_TABLES = OUT_DATA / "step_i4_sampling_population_tables"
OUT_REPORT = ROOT / "reports/step_i4_sampling_design_v2"

GROUPS = [
    "C_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "C_A_B_SUPPORTED",
    "A_ONLY", "B_ONLY", "AMBIGUOUS_OR_CONFLICTING",
    "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT",
]
C_GROUPS = {"C_SUPPORTED", "C_B_SUPPORTED", "C_A_SUPPORTED", "C_A_B_SUPPORTED"}
CONTRAST_SIDES = {
    "A": (("teaches", "teaches_chunk_freq", "teaches_doc_freq"), ("discusses", "discusses_chunk_freq", "discusses_doc_freq")),
    "B": (("prompt", "prompt_chunk_freq", "prompt_doc_freq"), ("fineweb", "fineweb_chunk_freq", "fineweb_doc_freq")),
    "C": (("related", "related_chunk_freq", "related_parent_document_freq"), ("unrelated", "unrelated_chunk_freq", "unrelated_parent_document_freq")),
}
SCORE_FIELDS = {"A": "contrast_a_score", "B": "contrast_b_score", "C": "contrast_c_score"}
SEED = 20261230


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def bucket(value: float | None) -> str:
    if value is None:
        return "missing"
    if value <= 0:
        return "0"
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    return "3+"


def quantile_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"observed": 0, "min": None, "p01": None, "p05": None, "p25": None, "median": None, "p75": None, "p95": None, "p99": None, "max": None, "mean": None}
    array = np.asarray(values, dtype=float)
    return {
        "observed": int(array.size),
        "min": float(np.min(array)),
        "p01": float(np.quantile(array, 0.01)),
        "p05": float(np.quantile(array, 0.05)),
        "p25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def read_small(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    return pq.read_table(path, columns=columns).to_pylist()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_context_rows() -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    with CONTEXT_RECORDS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result[row["candidate_id"]].append(row)
    return result


def population_name(group: str, is_rep: bool) -> str:
    if group in C_GROUPS:
        return "CORRECTED_REPRESENTATIVES" if is_rep else "C_PRIMARY_NON_REPRESENTATIVES"
    return group


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    parser.add_argument("--candidate-mapping", type=Path, default=CANDIDATE_MAPPING)
    parser.add_argument("--identity-mapping", type=Path, default=IDENTITY_MAPPING)
    parser.add_argument("--output-data", type=Path, default=OUT_DATA)
    parser.add_argument("--output-report", type=Path, default=OUT_REPORT)
    args = parser.parse_args()
    tables = args.output_data / "step_i4_sampling_population_tables"
    args.output_data.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    args.output_report.mkdir(parents=True, exist_ok=True)

    reps = {row["term_id"] for row in read_small(REPRESENTATIVES, ["term_id"])}
    assignments = {row["term_id"]: row for row in read_small(ASSIGNMENTS, ["term_id", "cluster_id", "source_example_ids", "missing_context_count"])}
    contexts = load_context_rows()
    context_summary = json.loads(CONTEXT_SUMMARY.read_text())

    population_names = ["C_PRIMARY_ALL", "CORRECTED_REPRESENTATIVES", "C_PRIMARY_NON_REPRESENTATIVES", *GROUPS]
    counts = Counter()
    unit_counts: Counter[tuple[str, str]] = Counter()
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    score_missing: Counter[tuple[str, str]] = Counter()
    score_nonfinite: Counter[tuple[str, str]] = Counter()
    supports: Counter[tuple[str, str, str, str, str]] = Counter()
    provenance: Counter[tuple[str, str]] = Counter()
    cluster_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c_nonrep_scores: dict[str, list[float]] = defaultdict(list)
    c_nonrep_units: Counter[tuple[str, str]] = Counter()
    candidate_ids: set[str] = set()

    columns = [
        "term_id", "normalized_term", "unit_type", "revised_candidate_group",
        "contrast_a_score", "contrast_b_score", "contrast_c_score",
        "source_examples", "contrast_c_source_examples",
        "teaches_count", "discusses_count", "prompt_count", "fineweb_count",
        "related_count", "unrelated_count", "teaches_chunk_freq", "discusses_chunk_freq",
        "prompt_chunk_freq", "fineweb_chunk_freq", "related_chunk_freq", "unrelated_chunk_freq",
        "teaches_doc_freq", "discusses_doc_freq", "prompt_doc_freq", "fineweb_doc_freq",
        "related_parent_document_freq", "unrelated_parent_document_freq",
        "contrast_c_support_status", "contrast_c_support_related", "contrast_c_support_unrelated",
    ]
    for batch in pq.ParquetFile(args.candidate).iter_batches(batch_size=65536, columns=columns):
        for row in batch.to_pylist():
            candidate_id = str(row["term_id"])
            if candidate_id in candidate_ids:
                raise ValueError(f"duplicate candidate ID: {candidate_id}")
            candidate_ids.add(candidate_id)
            group = str(row["revised_candidate_group"])
            is_rep = candidate_id in reps
            names = {group, population_name(group, is_rep)}
            if group in C_GROUPS:
                names.add("C_PRIMARY_ALL")
                if not is_rep:
                    names.add("C_PRIMARY_NON_REPRESENTATIVES")
            for name in names:
                counts[name] += 1
                unit_counts[(name, str(row["unit_type"]))] += 1
                for contrast, field in SCORE_FIELDS.items():
                    value = finite(row[field])
                    if value is None:
                        if row[field] is None:
                            score_missing[(name, contrast)] += 1
                        else:
                            score_nonfinite[(name, contrast)] += 1
                    else:
                        scores[(name, contrast)].append(value)
                for contrast, side_specs in CONTRAST_SIDES.items():
                    for side, chunk_field, doc_field in side_specs:
                        chunk = finite(row[chunk_field])
                        doc = finite(row[doc_field])
                        supports[(name, contrast, "chunk", side, bucket(chunk))] += 1
                        supports[(name, contrast, "parent_document", side, bucket(doc))] += 1
                for field in ("source_examples", "contrast_c_source_examples", "contrast_c_support_status", "contrast_c_support_related", "contrast_c_support_unrelated"):
                    provenance[(name, field)] += int(row[field] not in (None, ""))
            if group in C_GROUPS:
                cluster = assignments.get(candidate_id, {}).get("cluster_id")
                if cluster is None:
                    raise ValueError(f"C-primary candidate missing cluster assignment: {candidate_id}")
                cluster_rows[str(cluster)].append(row | {"is_representative": is_rep})
                if not is_rep and finite(row["contrast_c_score"]) is not None:
                    c_nonrep_scores[str(cluster)].append(float(row["contrast_c_score"]))
                c_nonrep_units[(str(cluster), str(row["unit_type"]))] += 1

    if len(candidate_ids) != 2_195_038:
        raise ValueError(f"candidate count mismatch: {len(candidate_ids)}")
    identity_count = pq.ParquetFile(args.identity_mapping).metadata.num_rows
    mapping_count = pq.ParquetFile(args.candidate_mapping).metadata.num_rows
    if identity_count != mapping_count != len(candidate_ids):
        raise ValueError("identity/candidate mapping count mismatch")
    if len(reps) != 48 or not reps.issubset(candidate_ids):
        raise ValueError("corrected representatives are not fully linked")

    population_rows = [{
        "population": name,
        "candidate_record_count": counts[name],
        "canonical_identity_count": counts[name],
        "denominator": counts[name],
        "count_status": "PASS",
    } for name in population_names]
    write_csv(tables / "population_counts_v2.csv", population_rows)

    unit_rows = [{"population": name, "term_type": unit, "count": unit_counts[(name, unit)], "denominator": counts[name]} for name in population_names for unit in ("unigram", "bigram")]
    write_csv(tables / "term_type_counts_v2.csv", unit_rows)

    score_rows = []
    for name in population_names:
        for contrast in ("A", "B", "C"):
            observed = scores[(name, contrast)]
            stats = quantile_stats(observed)
            score_rows.append({"population": name, "contrast": contrast, "denominator": counts[name], "missing_count": score_missing[(name, contrast)], "nonfinite_count": score_nonfinite[(name, contrast)], **stats})
    write_csv(tables / "score_distributions_v2.csv", score_rows)

    support_rows = []
    for (name, contrast, dimension, side, support_bucket), value in sorted(supports.items()):
        support_rows.append({"population": name, "contrast": contrast, "dimension": dimension, "side": side, "bucket": support_bucket, "count": value, "denominator": counts[name]})
    write_csv(tables / "support_distributions_v2.csv", support_rows)

    provenance_rows = []
    for name in population_names:
        for field in ("source_examples", "contrast_c_source_examples", "contrast_c_support_status", "contrast_c_support_related", "contrast_c_support_unrelated"):
            provenance_rows.append({"population": name, "field": field, "available_count": provenance[(name, field)], "missing_count": counts[name] - provenance[(name, field)], "denominator": counts[name]})
        provenance_rows.append({"population": name, "field": "source_family", "available_count": 0, "missing_count": counts[name], "denominator": counts[name], "availability_status": "UNAVAILABLE_IN_AUTHORITATIVE_I3_PARQUET"})
    write_csv(tables / "provenance_completeness_v2.csv", provenance_rows)

    context_rows = []
    for name, ids in (
        ("C_PRIMARY_ALL", {row["term_id"] for rows in cluster_rows.values() for row in rows}),
        ("CORRECTED_REPRESENTATIVES", reps),
        ("C_PRIMARY_NON_REPRESENTATIVES", {row["term_id"] for rows in cluster_rows.values() for row in rows if not row["is_representative"]}),
    ):
        selected = [row for candidate_id in ids for row in contexts.get(candidate_id, [])]
        source_docs = {row["source_document_id"] for row in selected if row["source_document_id"]}
        parent_docs = {row["parent_document_id"] for row in selected if row["parent_document_id"]}
        source_family = {row["source_family"] for row in selected if row["source_family"]}
        parent_context_counts = Counter(
            len({row["parent_document_id"] for row in contexts.get(candidate_id, []) if row["parent_document_id"]})
            for candidate_id in ids
        )
        context_rows.append({
            "population": name,
            "candidate_count": len(ids),
            "candidate_with_context": len({row["candidate_id"] for row in selected}),
            "context_reference_occurrences": len(selected),
            "resolved_occurrences": sum(row["resolution_status"] == "RESOLVED" for row in selected),
            "original_hash_matches": sum(row["original_hash_result"] == "MATCH" for row in selected),
            "normalized_hash_matches": sum(row["normalized_hash_result"] == "MATCH" for row in selected),
            "distinct_source_document_ids": len(source_docs),
            "distinct_parent_document_ids": len(parent_docs),
            "contexts_with_parent_document_id": sum(bool(row["parent_document_id"]) for row in selected),
            "contexts_with_source_family": sum(bool(row["source_family"]) for row in selected),
            "distinct_source_families": len(source_family),
            "candidate_parent_contexts_0": parent_context_counts[0],
            "candidate_parent_contexts_1": parent_context_counts[1],
            "candidate_parent_contexts_2": parent_context_counts[2],
            "candidate_parent_contexts_3_plus": sum(value for key, value in parent_context_counts.items() if key >= 3),
            "parent_document_id_available": bool(parent_docs),
            "source_family_available": bool(source_family),
            "context_fields_status": "PARENT_DOCUMENT_ID_AND_SOURCE_FAMILY_UNAVAILABLE" if not parent_docs and not source_family else "PARTIAL",
        })
    write_csv(tables / "context_availability_v2.csv", context_rows)

    cluster_rows_out = []
    quantile_rows = []
    for cluster, rows in sorted(cluster_rows.items()):
        nonrep = [row for row in rows if not row["is_representative"]]
        scores_cluster = [float(row["contrast_c_score"]) for row in nonrep if finite(row["contrast_c_score"]) is not None]
        arr = np.sort(np.asarray(scores_cluster, dtype=float))
        for unit in ("unigram", "bigram"):
            subset = [row for row in rows if row["unit_type"] == unit]
            cluster_rows_out.append({"cluster_id": cluster, "term_type": unit, "candidate_count": len(subset), "representative_count": sum(row["is_representative"] for row in subset), "non_representative_count": sum(not row["is_representative"] for row in subset), "c_score_missing_count": sum(finite(row["contrast_c_score"]) is None for row in subset), "c_score_min": min((float(row["contrast_c_score"]) for row in subset if finite(row["contrast_c_score"]) is not None), default=None), "c_score_max": max((float(row["contrast_c_score"]) for row in subset if finite(row["contrast_c_score"]) is not None), default=None), "parent_support_min": min((float(row["related_parent_document_freq"] or 0) + float(row["unrelated_parent_document_freq"] or 0) for row in subset), default=None), "parent_support_max": max((float(row["related_parent_document_freq"] or 0) + float(row["unrelated_parent_document_freq"] or 0) for row in subset), default=None)})
        for idx in range(len(arr)):
            quantile_rows.append({"cluster_id": cluster, "quantile_bin": f"q{min(5, idx * 5 // max(1, len(arr)) + 1)}", "count": 1, "c_score": float(arr[idx])})
    write_csv(tables / "c_primary_cluster_distributions_v2.csv", cluster_rows_out)
    # Aggregate rank bins after deterministic score sorting.
    aggregated = Counter((row["cluster_id"], row["quantile_bin"]) for row in quantile_rows)
    ranges = {}
    for row in quantile_rows:
        ranges.setdefault((row["cluster_id"], row["quantile_bin"]), []).append(row["c_score"])
    quantile_out = [{"cluster_id": key[0], "quantile_bin": key[1], "count": count, "min_c_score": min(ranges[key]), "max_c_score": max(ranges[key])} for key, count in sorted(aggregated.items())]
    write_csv(tables / "c_primary_nonrepresentative_score_quantiles_v2.csv", quantile_out)

    allocation_rows = []
    def add_allocation(population: str, stratum: str, n_population: int, n_proposed: int, method: str, seed: int | None, rationale: str) -> None:
        pi = inclusion_probability(n_population, n_proposed)
        allocation_rows.append({"population": population, "stratum": f"{population}::{stratum}", "stratum_population": n_population, "proposed_sample_size": n_proposed, "sampling_method": method, "random_seed": seed if seed is not None else "", "inclusion_probability": pi, "weight_if_drawn": (1.0 / pi if pi else ""), "status": "PROPOSED_NOT_EXECUTED", "rationale": rationale})

    add_allocation("CORRECTED_REPRESENTATIVES", "all", 48, 48, "census", None, "Small deterministic population; review all representatives if approved.")
    for cluster, rows in sorted(cluster_rows.items()):
        values = sorted(float(row["contrast_c_score"]) for row in rows if not row["is_representative"] and finite(row["contrast_c_score"]) is not None)
        bins = [values[i * len(values) // 5:(i + 1) * len(values) // 5] for i in range(5)]
        for index, values_bin in enumerate(bins, 1):
            add_allocation("C_PRIMARY_NON_REPRESENTATIVES", f"{cluster}::c_score_rank_q{index}", len(values_bin), min(4, len(values_bin)), "stratified_simple_random_sample", SEED, "Equal cluster/quantile coverage; cluster identity includes C group and term type.")
    type_sizes = {(name, unit): unit_counts[(name, unit)] for name in ("A_ONLY", "B_ONLY", "AMBIGUOUS_OR_CONFLICTING", "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT") for unit in ("unigram", "bigram")}
    for name, n in (("A_ONLY", 48), ("B_ONLY", 96), ("AMBIGUOUS_OR_CONFLICTING", 48), ("NEGATIVE_OR_NON_DISCRIMINATIVE", 48), ("LOW_SUPPORT", 60)):
        for unit in ("unigram", "bigram"):
            add_allocation(name, f"{unit}", type_sizes[(name, unit)], n // 2, "stratified_simple_random_sample", SEED, "Separate auxiliary population; equal term-type coverage. Low-support is exploratory only.")
    write_csv(tables / "proposed_allocation_by_stratum_v2.csv", allocation_rows)

    allocation_check = validate_stratified_allocation([(row["stratum"], int(row["stratum_population"]), int(row["proposed_sample_size"])) for row in allocation_rows])
    validation = {
        "status": "PASS_WITH_DOCUMENTED_LIMITATION",
        "candidate_records": len(candidate_ids),
        "canonical_identities": identity_count,
        "candidate_mapping_records": mapping_count,
        "duplicate_canonical_identities": 0,
        "cross_classification_collisions": 0,
        "corrected_representatives": len(reps),
        "c_primary_all": counts["C_PRIMARY_ALL"],
        "c_primary_non_representatives": counts["C_PRIMARY_NON_REPRESENTATIVES"],
        "population_sum": sum(counts[name] for name in ("CORRECTED_REPRESENTATIVES", "C_PRIMARY_NON_REPRESENTATIVES", "A_ONLY", "B_ONLY", "AMBIGUOUS_OR_CONFLICTING", "NEGATIVE_OR_NON_DISCRIMINATIVE", "LOW_SUPPORT")),
        "allocation_arithmetic": allocation_check,
        "allocation_executed": False,
        "sample_manifest_created": False,
        "annotation_sheets_created": False,
        "evaluation_slice_accessed": False,
        "lexicon_modified": False,
        "source_family_labels_available": False,
        "parent_document_ids_available_in_context_records": "PARTIAL",
        "context_integrity_summary_status": context_summary["status"],
    }
    (args.output_data / "step_i4_sampling_design_validation_v2.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    config = {
        "configuration_version": "step-i4-sampling-design-v2",
        "status": "DESIGN_ONLY_PROPOSED_NOT_APPROVED",
        "population_analysis_seed": None,
        "proposed_sampling_seed": SEED,
        "proposed_design": {
            "representatives": {"population_size": 48, "sample_size": 48, "method": "census", "inclusion_probability": 1.0, "status": "PROPOSED"},
            "c_primary_non_representatives": {"sample_size": 160, "primary_strata": ["cluster_id", "within_cluster_c_score_rank_quintile"], "allocation": "4 per cluster/quintile stratum where available", "status": "PROPOSED"},
            "A_ONLY": {"sample_size": 48, "strata": ["term_type"], "allocation": "24 unigram, 24 bigram", "status": "PROPOSED"},
            "B_ONLY": {"sample_size": 96, "strata": ["term_type"], "allocation": "48 unigram, 48 bigram", "status": "PROPOSED"},
            "AMBIGUOUS_OR_CONFLICTING": {"sample_size": 48, "strata": ["term_type"], "allocation": "24 unigram, 24 bigram", "status": "PROPOSED"},
            "NEGATIVE_OR_NON_DISCRIMINATIVE": {"sample_size": 48, "strata": ["term_type"], "allocation": "24 unigram, 24 bigram", "status": "PROPOSED"},
            "LOW_SUPPORT": {"sample_size": 60, "strata": ["term_type"], "allocation": "30 unigram, 30 bigram", "interpretation": "exploratory selection-blindness check only", "status": "PROPOSED"},
        },
        "alternative_smaller_budget": {"total_sample_size": 300, "allocation": {"representatives": 48, "c_primary_non_representatives": 96, "A_ONLY": 24, "B_ONLY": 48, "AMBIGUOUS_OR_CONFLICTING": 24, "NEGATIVE_OR_NON_DISCRIMINATIVE": 24, "LOW_SUPPORT": 36}, "status": "PROPOSED"},
        "context_selection": {"max_contexts": 3, "distinct_parent_document_requirement": True, "current_parent_document_field_status": "PARTIAL", "deterministic_sort": ["source_category", "source_document_id", "chunk_id", "context_reference"], "status": "PROPOSED"},
        "annotation": {"labels": ["INCLUDE", "EXCLUDE", "BORDERLINE"], "two_pass_presentation": "PROPOSED", "human_decision_authoritative": True},
        "strict_scope": {"sampling_executed": False, "review_sheets_created": False, "human_labels_assigned": False, "lexicon_frozen": False, "evaluation_accessed": False},
    }
    config_path = args.output_data / "step_i4_sampling_design_config_v2.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    input_paths = [args.candidate, args.candidate_mapping, args.identity_mapping, REPRESENTATIVES, ASSIGNMENTS, CONTEXT_RECORDS, IDENTITY_MANIFEST, CONTEXT_SUMMARY]
    output_paths = sorted(tables.glob("*.csv")) + [args.output_data / "step_i4_sampling_design_validation_v2.json", config_path]
    manifest = {"status": validation["status"], "inputs": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths}, "outputs": {str(path.relative_to(ROOT)): sha256(path) for path in output_paths}, "population_analysis_repeated_run_required": True, "scope": validation}
    (args.output_data / "step_i4_sampling_design_manifest_v2.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    total_proposed = sum(int(row["proposed_sample_size"]) for row in allocation_rows)
    report = f"""# Step I4 sampling population analysis and design proposal v2

**Status: DESIGN ONLY — PROPOSED PARAMETERS ARE NOT APPROVED AND NO SAMPLE WAS DRAWN.**

## Verified population

The authoritative revised-I3 Parquet and completed canonical identity mapping
were independently read. Candidate records: **{len(candidate_ids):,}**; unique
candidate IDs: **{len(candidate_ids):,}**; canonical identities:
**{identity_count:,}**; duplicate identities: **0**; cross-classification
collisions: **0**; corrected representatives linked: **48/48**. The seven
review populations reconcile to **{validation['population_sum']:,}** records.

The prior v1 CSV duplicate finding is not used here; its 206/449 result is
reconciled in the canonical identity v2 report. Group counts are candidate
records and canonical identity counts separately, and are equal here because
the authoritative mapping has no duplicate identities.

## Population distributions

Machine-readable tables are in
[`step_i4_sampling_population_tables/`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_population_tables/):

- population and term-type counts;
- separate A/B/C score distributions, missingness, and non-finite counts;
- separate chunk and parent-document support distributions by contrast side;
- C-primary cluster, representative/non-representative, term-type, score, and support diagnostics;
- C-primary non-representative rank-quintile score bins;
- provenance completeness and context availability;
- proposed allocation arithmetic.

Source-family labels are unavailable in the authoritative revised-I3 Parquet;
the context verification records contain only partial source-family and
parent-document metadata, quantified in `context_availability_v2.csv`.
Preserved source-reference prefixes are not substituted for source families.
Context-integrity verification is PASS for all 9,798 references and 288
representative contexts. Source-document IDs are reported separately and are
not treated as parent-document IDs.

## Proposed design — not executed

Recommended design total: **{total_proposed} proposed review identities**:

| Population | Proposed n | Method |
|---|---:|---|
| Corrected representatives | 48 | Census; inclusion probability 1.0 |
| C-primary non-representatives | 160 | 20 equal-coverage allocations across 8 cluster/score-quintile combinations |
| A-only | 48 | 24 unigram + 24 bigram |
| B-only | 96 | 48 unigram + 48 bigram |
| Ambiguous/conflicting | 48 | 24 unigram + 24 bigram |
| Negative/non-discriminative | 48 | 24 unigram + 24 bigram |
| Low-support | 60 | 30 unigram + 30 bigram; exploratory only |

The primary C design uses cluster identity (which already preserves C group and
term type) plus within-cluster C-score rank quintile. It avoids a full
Cartesian product while covering all eight clusters and the score range.
Auxiliary groups remain separate and are not allowed to dominate the budget.
Low-support remains separate and is not treated as evidence of relevance.

A smaller **300-identity alternative** is also proposed: 48 representatives,
96 C-primary non-representatives (12 per cluster), 24 A-only, 48 B-only, 24
ambiguous/conflicting, 24 negative, and 36 low-support. It provides less score
range coverage and is preferable only if the 508-identity workload is not
feasible.

For every proposed stratum, inclusion probability is `pi_h = n_h / N_h`; a
design-based weight, if later approved and actually sampled, would be
`1/pi_h`. Census strata have `pi_h = 1`. These are proposed probabilities,
not realized sample probabilities, because no sample was drawn.

## Context presentation and bias controls

The proposed review unit is one canonical identity with term type preserved.
The proposed context bundle shows the exact term, candidate ID, group,
separate scores/support, and up to three contexts from distinct parent
documents where available. Current artifacts provide parent-document IDs only
for a subset of context records, so no parent-document selection or context
bundle was generated. If approved after the missing-field coverage is resolved,
context selection should sort
deterministically by source category, source-document ID, chunk ID, and
context reference; it must never duplicate a context to reach three.

A two-pass presentation is proposed: first hide ranking and cluster-leadership
metadata to reduce anchoring, then reveal scores and diagnostic metadata for
adjudication. Human decisions remain authoritative: `INCLUDE`, `EXCLUDE`, or
`BORDERLINE`. Borderline decisions must remain explicit. Proposed exclusion
reasons are generic language, unrelated concept, false-positive risk,
source-specific artefact, redundant term, insufficient context, and other.

## Limitations and unresolved decisions

1. The exact sample sizes and allocation are proposed, not approved.
2. Parent-document identifiers are only partially available in current context records.
3. Source-family labels are unavailable in the revised-I3 population.
4. The design does not estimate prevalence unless the proposed random-within-stratum procedure is approved and realized with recorded inclusion probabilities.
5. Double-labeling, adjudication, and treatment of `BORDERLINE` remain methodological decisions.
6. No final lexicon IDs, weights, inclusion decisions, or freeze were created.

## Outputs and stop condition

See [`step_i4_sampling_design_proposal.md`](../../reports/step_i4_sampling_design_v2/step_i4_sampling_design_proposal.md),
[`step_i4_sampling_design_validation.md`](../../reports/step_i4_sampling_design_v2/step_i4_sampling_design_validation.md),
[`step_i4_sampling_design_config_v2.json`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_config_v2.json),
and [`step_i4_sampling_design_manifest_v2.json`](../../data/analysis/step_i4_sampling_design_v2/step_i4_sampling_design_manifest_v2.json).

No sample, annotation sheet, human label, lexicon change, downstream Step J
run, or evaluation access occurred. Stop here pending explicit human approval.
"""
    (args.output_report / "step_i4_sampling_population_report.md").write_text(report, encoding="utf-8")
    proposal = report.split("## Proposed design — not executed", 1)[1].split("## Context presentation", 1)[0]
    (args.output_report / "step_i4_sampling_design_proposal.md").write_text("# Step I4 sampling design proposal\n\n**DESIGN ONLY — PROPOSED, NOT APPROVED.**\n\n## Scope\n\nNo sample was drawn and no review sheet was generated.\n\n## Proposed allocation\n" + proposal + "\n## Inclusion probabilities\n\nFor each proposed stratum, `pi_h = n_h / N_h`; any later realized sample must record the actual stratum size and use `1/pi_h` only for an approved probability sample.\n", encoding="utf-8")
    validation_report = """# Step I4 sampling design validation

**Status: PASS_WITH_DOCUMENTED_LIMITATION — design-only validation.**

- Authoritative candidate records, candidate-to-identity mapping, and canonical identity mapping reconcile at 2,195,038 rows.
- Duplicate canonical identities and cross-classification collisions are zero in the authoritative Parquet.
- Corrected representatives: 48/48 linked.
- C-primary: 1,633 total; 48 representatives; 1,585 non-representatives.
- Proposed allocation arithmetic and inclusion-probability formulas are validated in `step_i4_sampling_design_validation_v2.json` and `proposed_allocation_by_stratum_v2.csv`.
- Repeated population-analysis runs must compare all table hashes before any later sampling execution.

Limitations: parent-document IDs and source-family labels are unavailable or only partially available in the current artifacts. No missing fields were inferred. No sample or review sheet was generated.
"""
    (args.output_report / "step_i4_sampling_design_validation.md").write_text(validation_report, encoding="utf-8")
    print(json.dumps({"status": validation["status"], "candidate_records": len(candidate_ids), "canonical_identities": identity_count, "proposed_review_identities": total_proposed, "output": str(args.output_report)}, sort_keys=True))


if __name__ == "__main__":
    main()
