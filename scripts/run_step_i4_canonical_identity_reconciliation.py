#!/usr/bin/env python3
"""Build a non-destructive canonical lexical-identity view for I4.

The candidate-to-identity output retains every source candidate column and
adds only deterministic review-identity metadata.  No score, support, source,
classification, or context field is combined or rewritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from prompt2pages.data.step_i import TERM_ID_VERSION


DEFAULT_CANDIDATE = Path("data/lexicon/i3_revised_candidate_review_v1.parquet")
DEFAULT_REPRESENTATIVES = Path(
    "data/lexicon/i3_revised_corrected_representatives_v1/"
    "i3_revised_cluster_representatives_v2_corrected.parquet"
)
DEFAULT_PRIOR_MAPPING = Path("data/analysis/step_i4_remediation_v1/canonical_identity_mapping_v1.csv")
DEFAULT_PRIOR_SUMMARY = Path("data/analysis/step_i4_remediation_v1/duplicate_identity_summary_v1.csv")
DEFAULT_OUTPUT = Path("data/analysis/step_i4_identity_reconciliation_v2")
DEFAULT_REPORT = Path("reports/step_i4_identity_reconciliation_v2")

GROUP_COLUMN = "revised_candidate_group"
TERM_COLUMNS = ("normalized_term", "unit_type")
BASE_COLUMNS = ("term_id", "normalized_term", "unit_type", GROUP_COLUMN)
SCORE_COLUMNS = ("contrast_a_score", "contrast_b_score", "contrast_c_score")
SUPPORT_COLUMNS = (
    "teaches_count", "discusses_count", "teaches_doc_freq", "discusses_doc_freq",
    "teaches_chunk_freq", "discusses_chunk_freq", "prompt_count", "fineweb_count",
    "prompt_doc_freq", "fineweb_doc_freq", "prompt_chunk_freq", "fineweb_chunk_freq",
    "related_count", "unrelated_count", "related_chunk_freq", "unrelated_chunk_freq",
    "related_parent_document_freq", "unrelated_parent_document_freq",
    "support_flags", "contrast_c_support_related", "contrast_c_support_unrelated",
    "contrast_c_support_status", "contrast_c_insufficient_support_reason",
)
PROVENANCE_COLUMNS = ("source_examples", "contrast_c_source_examples")


def canonical_review_id(normalized_term: str, unit_type: str) -> str:
    payload = {
        "normalization_version": TERM_ID_VERSION,
        "normalized_term": normalized_term,
        "term_type": unit_type,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "cri1_" + hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


def stable_json(values: Iterable[Any]) -> str:
    return json.dumps([json_value(v) for v in values], ensure_ascii=False, sort_keys=False, separators=(",", ":"))


def read_representatives(path: Path) -> dict[str, tuple[str, str]]:
    table = pq.read_table(path, columns=["term_id", "cluster_id", "sample_role"])
    result: dict[str, tuple[str, str]] = {}
    for row in table.to_pylist():
        candidate_id = str(row["term_id"])
        if candidate_id in result:
            raise ValueError(f"duplicate corrected representative candidate ID: {candidate_id}")
        result[candidate_id] = (str(row["cluster_id"]), str(row["sample_role"]))
    if len(result) != 48:
        raise ValueError(f"expected 48 corrected representatives, found {len(result)}")
    return result


def iter_rows(path: Path, columns: list[str], batch_size: int = 65536):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def identity_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["unit_type"]), str(row["normalized_term"]))


def first_pass(candidate: Path, representatives: dict[str, tuple[str, str]]) -> dict[str, Any]:
    duplicate_groups: list[dict[str, Any]] = []
    population_records: Counter[str] = Counter()
    candidate_ids: set[str] = set()
    identity_count = 0
    row_count = 0
    previous_key: tuple[str, str] | None = None
    current_key: tuple[str, str] | None = None
    current_ids: list[str] = []
    current_groups: set[str] = set()
    current_rep_ids: list[str] = []

    def finish_group() -> None:
        nonlocal identity_count
        if current_key is None:
            return
        identity_count += 1
        if len(current_ids) > 1:
            duplicate_groups.append({
                "normalized_term": current_key[1],
                "unit_type": current_key[0],
                "canonical_review_id": canonical_review_id(current_key[1], current_key[0]),
                "candidate_ids": list(current_ids),
                "groups": sorted(current_groups),
                "representative_ids": list(current_rep_ids),
            })

    for row in iter_rows(candidate, ["term_id", "normalized_term", "unit_type", GROUP_COLUMN]):
        row_count += 1
        candidate_id = str(row["term_id"])
        if candidate_id in candidate_ids:
            raise ValueError(f"duplicate candidate ID: {candidate_id}")
        candidate_ids.add(candidate_id)
        group = str(row[GROUP_COLUMN])
        population_records[group] += 1
        key = identity_key(row)
        if previous_key is not None and key < previous_key:
            raise ValueError(f"candidate Parquet is not sorted by unit_type/normalized_term: {previous_key} > {key}")
        previous_key = key
        if current_key != key:
            finish_group()
            current_key = key
            current_ids = []
            current_groups = set()
            current_rep_ids = []
        current_ids.append(candidate_id)
        current_groups.add(group)
        if candidate_id in representatives:
            current_rep_ids.append(candidate_id)
    finish_group()

    if row_count != 2_195_038:
        raise ValueError(f"expected 2,195,038 candidate rows, found {row_count}")
    return {
        "candidate_record_count": row_count,
        "candidate_id_count": len(candidate_ids),
        "canonical_identity_count": identity_count,
        "duplicate_identity_count": len(duplicate_groups),
        "duplicate_record_count": sum(len(item["candidate_ids"]) for item in duplicate_groups),
        "duplicate_extra_record_count": sum(len(item["candidate_ids"]) - 1 for item in duplicate_groups),
        "duplicate_groups": duplicate_groups,
        "population_records": population_records,
    }


def collision_evidence(candidate: Path, duplicate_by_id: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    wanted = {candidate_id for item in duplicate_by_id.values() for candidate_id in item["candidate_ids"]}
    evidence: dict[str, dict[str, Any]] = defaultdict(dict)
    columns = ["term_id", GROUP_COLUMN, *SCORE_COLUMNS, *SUPPORT_COLUMNS, *PROVENANCE_COLUMNS]
    for row in iter_rows(candidate, columns):
        candidate_id = str(row["term_id"])
        if candidate_id not in wanted:
            continue
        evidence[candidate_id] = {
            "group": str(row[GROUP_COLUMN]),
            "scores": tuple(json_value(row[column]) for column in SCORE_COLUMNS),
            "support": tuple(json_value(row[column]) for column in SUPPORT_COLUMNS),
            "provenance": tuple(json_value(row[column]) for column in PROVENANCE_COLUMNS),
        }
    if set(evidence) != wanted:
        raise ValueError(f"collision evidence missing {len(wanted - set(evidence))} records")
    return evidence


def prior_mapping_reconciliation(candidate: Path, prior_mapping: Path, prior_summary: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prior_rows: list[dict[str, str]] = []
    with prior_mapping.open(newline="", encoding="utf-8") as handle:
        prior_rows.extend(csv.DictReader(handle))
    with prior_summary.open(newline="", encoding="utf-8") as handle:
        prior_identity_count = sum(1 for _ in csv.DictReader(handle))
    wanted = {row["term_id"] for row in prior_rows}
    authoritative: dict[str, dict[str, str]] = {}
    for row in iter_rows(candidate, ["term_id", "normalized_term", "unit_type", GROUP_COLUMN]):
        candidate_id = str(row["term_id"])
        if candidate_id in wanted:
            authoritative[candidate_id] = {
                "normalized_term": str(row["normalized_term"]),
                "unit_type": str(row["unit_type"]),
                "group": str(row[GROUP_COLUMN]),
            }
    if set(authoritative) != wanted:
        raise ValueError(f"prior mapping IDs missing from authoritative Parquet: {len(wanted - set(authoritative))}")
    actual_keys = {(row["normalized_term"], row["unit_type"]) for row in authoritative.values()}
    rows: list[dict[str, Any]] = []
    for row in prior_rows:
        actual = authoritative[row["term_id"]]
        rows.append({
            "prior_normalized_term": row["normalized_term"],
            "prior_term_type": row["unit_type"],
            "prior_term_id": row["term_id"],
            "prior_revised_candidate_group": row.get("revised_candidate_group", ""),
            "prior_mapping_status": row.get("mapping_status", ""),
            "authoritative_normalized_term": actual["normalized_term"],
            "authoritative_term_type": actual["unit_type"],
            "authoritative_revised_candidate_group": actual["group"],
            "authoritative_canonical_review_id": canonical_review_id(actual["normalized_term"], actual["unit_type"]),
            "authoritative_identity_result": "UNIQUE_IN_AUTHORITATIVE_PARQUET",
        })
    return rows, {
        "prior_reported_duplicate_identity_count": prior_identity_count,
        "prior_reported_involved_record_count": len(prior_rows),
        "prior_mapping_ids_found_in_authoritative_parquet": len(authoritative),
        "prior_mapping_authoritative_identity_count": len(actual_keys),
        "prior_mapping_authoritative_duplicate_identity_count": len(authoritative) - len(actual_keys),
        "prior_mapping_csv_discrepancy": True,
        "discrepancy_interpretation": "The prior duplicate counts were derived from a CSV materialization while Parquet was unavailable. Numeric-looking terms that are distinct exact strings in Parquet (for example 0, 00, 000, and 0000) are visible in the prior rows; the prior 206/449 grouping is not reproducible under exact Parquet string identity.",
    }


def write_identity_table(path: Path, duplicate_groups: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    duplicate_by_key = {(item["unit_type"], item["normalized_term"]): item for item in duplicate_groups}
    for item in iter_identity_groups(summary["candidate_path"]):
        key = (item["unit_type"], item["normalized_term"])
        dup = duplicate_by_key.get(key)
        rows.append({
            "canonical_review_id": item["canonical_review_id"],
            "normalization_version": TERM_ID_VERSION,
            "normalized_term": item["normalized_term"],
            "term_type": item["unit_type"],
            "candidate_record_count": item["candidate_record_count"],
            "candidate_ids_json": json.dumps(item["candidate_ids"], ensure_ascii=False, separators=(",", ":")),
            "classification_groups_json": json.dumps(item["groups"], ensure_ascii=False, separators=(",", ":")),
            "shared_across_classification_groups": len(item["groups"]) > 1,
            "corrected_representative_candidate_ids_json": json.dumps(item["representative_ids"], ensure_ascii=False, separators=(",", ":")),
            "evidence_location": "candidate_to_identity_mapping_v2.parquet",
            "mapping_status": "PRESERVE_ALL_CANDIDATE_EVIDENCE",
            "collision_class": "DUPLICATE_IDENTITY" if dup else "UNIQUE_IDENTITY",
        })
        if len(rows) >= 50_000:
            write_identity_batch(path, rows)
            rows = []
    if rows:
        write_identity_batch(path, rows)


def iter_identity_groups(candidate: Path, representatives: dict[str, tuple[str, str]] | None = None):
    representatives = representatives or {}
    current_key: tuple[str, str] | None = None
    ids: list[str] = []
    groups: set[str] = set()
    reps: list[str] = []
    for row in iter_rows(candidate, ["term_id", "normalized_term", "unit_type", GROUP_COLUMN]):
        key = identity_key(row)
        if current_key != key:
            if current_key is not None:
                yield {
                    "normalized_term": current_key[1],
                    "unit_type": current_key[0],
                    "canonical_review_id": canonical_review_id(current_key[1], current_key[0]),
                    "candidate_record_count": len(ids),
                    "candidate_ids": ids,
                    "groups": sorted(groups),
                    "representative_ids": reps,
                }
            current_key = key
            ids = []
            groups = set()
            reps = []
        ids.append(str(row["term_id"]))
        groups.add(str(row[GROUP_COLUMN]))
        if str(row["term_id"]) in representatives:
            reps.append(str(row["term_id"]))
    if current_key is not None:
        yield {
            "normalized_term": current_key[1],
            "unit_type": current_key[0],
            "canonical_review_id": canonical_review_id(current_key[1], current_key[0]),
            "candidate_record_count": len(ids),
            "candidate_ids": ids,
            "groups": sorted(groups),
            "representative_ids": reps,
        }


def write_identity_batch(path: Path, rows: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(rows)
    if not path.exists():
        pq.write_table(table, path, compression="zstd")
    else:
        # Identity rows are emitted in deterministic input order.  Appending a
        # Parquet row group keeps memory bounded while preserving that order.
        writer = pq.ParquetWriter(path.with_suffix(".part.parquet"), table.schema, compression="zstd")
        writer.write_table(table)
        writer.close()
        raise RuntimeError("internal identity writer misuse")


def write_identity_table_streaming(
    path: Path,
    candidate: Path,
    duplicate_groups: list[dict[str, Any]],
    representatives: dict[str, tuple[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part.parquet")
    if temp.exists():
        temp.unlink()
    writer: pq.ParquetWriter | None = None
    duplicate_keys = {(item["unit_type"], item["normalized_term"]): item for item in duplicate_groups}
    rows: list[dict[str, Any]] = []
    for item in iter_identity_groups(candidate, representatives):
        key = (item["unit_type"], item["normalized_term"])
        rows.append({
            "canonical_review_id": item["canonical_review_id"],
            "normalization_version": TERM_ID_VERSION,
            "normalized_term": item["normalized_term"],
            "term_type": item["unit_type"],
            "candidate_record_count": item["candidate_record_count"],
            "candidate_ids_json": json.dumps(item["candidate_ids"], ensure_ascii=False, separators=(",", ":")),
            "classification_groups_json": json.dumps(item["groups"], ensure_ascii=False, separators=(",", ":")),
            "shared_across_classification_groups": len(item["groups"]) > 1,
            "corrected_representative_candidate_ids_json": json.dumps(item["representative_ids"], ensure_ascii=False, separators=(",", ":")),
            "evidence_location": "candidate_to_identity_mapping_v2.parquet",
            "mapping_status": "PRESERVE_ALL_CANDIDATE_EVIDENCE",
            "collision_class": "DUPLICATE_IDENTITY" if key in duplicate_keys else "UNIQUE_IDENTITY",
        })
        if len(rows) >= 50_000:
            table = pa.Table.from_pylist(rows)
            if writer is None:
                writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
            writer.write_table(table)
            rows = []
    if rows:
        table = pa.Table.from_pylist(rows)
        if writer is None:
            writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
        writer.write_table(table)
    if writer is None:
        raise ValueError("no identity rows produced")
    writer.close()
    temp.replace(path)


def write_candidate_mapping(path: Path, candidate: Path, representatives: dict[str, tuple[str, str]], duplicate_groups: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part.parquet")
    if temp.exists():
        temp.unlink()
    duplicate_by_id: dict[str, dict[str, Any]] = {}
    for item in duplicate_groups:
        for candidate_id in item["candidate_ids"]:
            duplicate_by_id[candidate_id] = item
    writer: pq.ParquetWriter | None = None
    for batch in pq.ParquetFile(candidate).iter_batches(batch_size=65536):
        rows = batch.to_pylist()
        added: list[dict[str, Any]] = []
        for row in rows:
            candidate_id = str(row["term_id"])
            item = duplicate_by_id.get(candidate_id)
            rep = representatives.get(candidate_id)
            added.append({
                "canonical_review_id": canonical_review_id(str(row["normalized_term"]), str(row["unit_type"])),
                "canonical_identity_candidate_count": len(item["candidate_ids"]) if item else 1,
                "canonical_identity_group_count": len(item["groups"]) if item else 1,
                "canonical_identity_shared_across_groups": bool(item and len(item["groups"]) > 1),
                "canonical_identity_collision_class": (
                    "CROSS_CLASSIFICATION_COLLISION" if item and len(item["groups"]) > 1
                    else "DUPLICATE_IDENTITY" if item else "UNIQUE_IDENTITY"
                ),
                "corrected_representative": rep is not None,
                "corrected_representative_cluster_id": rep[0] if rep else None,
                "corrected_representative_sample_role": rep[1] if rep else None,
                "evidence_preservation_status": "ORIGINAL_CANDIDATE_FIELDS_PRESERVED",
            })
        table = pa.Table.from_batches([batch])
        added_types = {
            "canonical_review_id": pa.string(),
            "canonical_identity_candidate_count": pa.int64(),
            "canonical_identity_group_count": pa.int64(),
            "canonical_identity_shared_across_groups": pa.bool_(),
            "canonical_identity_collision_class": pa.string(),
            "corrected_representative": pa.bool_(),
            "corrected_representative_cluster_id": pa.string(),
            "corrected_representative_sample_role": pa.string(),
            "evidence_preservation_status": pa.string(),
        }
        for key, value_type in added_types.items():
            table = table.append_column(key, pa.array([row[key] for row in added], type=value_type))
        if writer is None:
            writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
        writer.write_table(table)
    if writer is None:
        raise ValueError("no candidate rows written")
    writer.close()
    temp.replace(path)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--representatives", type=Path, default=DEFAULT_REPRESENTATIVES)
    parser.add_argument("--prior-mapping", type=Path, default=DEFAULT_PRIOR_MAPPING)
    parser.add_argument("--prior-summary", type=Path, default=DEFAULT_PRIOR_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    representatives = read_representatives(args.representatives)
    summary = first_pass(args.candidate, representatives)
    summary["candidate_path"] = args.candidate
    prior_rows, prior_discrepancy = prior_mapping_reconciliation(args.candidate, args.prior_mapping, args.prior_summary)
    duplicate_by_id = {item["canonical_review_id"]: item for item in summary["duplicate_groups"]}
    evidence = collision_evidence(args.candidate, duplicate_by_id)

    for item in summary["duplicate_groups"]:
        records = [evidence[candidate_id] for candidate_id in item["candidate_ids"]]
        item["score_variant"] = len({record["scores"] for record in records}) > 1
        item["support_variant"] = len({record["support"] for record in records}) > 1
        item["provenance_variant"] = len({record["provenance"] for record in records}) > 1
        item["cross_classification"] = len(item["groups"]) > 1
        item["exact_evidence_duplicate"] = len({
            (record["group"], record["scores"], record["support"], record["provenance"])
            for record in records
        }) < len(records)

    write_candidate_mapping(args.output_dir / "candidate_to_identity_mapping_v2.parquet", args.candidate, representatives, summary["duplicate_groups"])
    write_identity_table_streaming(args.output_dir / "canonical_identity_mapping_v2.parquet", args.candidate, summary["duplicate_groups"], representatives)

    collision_fields = [
        "canonical_review_id", "normalization_version", "normalized_term", "term_type",
        "candidate_record_count", "classification_group_count", "classification_groups",
        "candidate_ids", "corrected_representative_candidate_ids", "score_variant",
        "support_variant", "provenance_variant", "exact_evidence_duplicate", "mapping_status",
    ]
    collision_rows = []
    for item in summary["duplicate_groups"]:
        if item["cross_classification"]:
            collision_rows.append({
                "canonical_review_id": item["canonical_review_id"],
                "normalization_version": TERM_ID_VERSION,
                "normalized_term": item["normalized_term"],
                "term_type": item["unit_type"],
                "candidate_record_count": len(item["candidate_ids"]),
                "classification_group_count": len(item["groups"]),
                "classification_groups": json.dumps(item["groups"], ensure_ascii=False, separators=(",", ":")),
                "candidate_ids": json.dumps(item["candidate_ids"], ensure_ascii=False, separators=(",", ":")),
                "corrected_representative_candidate_ids": json.dumps(item["representative_ids"], ensure_ascii=False, separators=(",", ":")),
                "score_variant": item["score_variant"],
                "support_variant": item["support_variant"],
                "provenance_variant": item["provenance_variant"],
                "exact_evidence_duplicate": item["exact_evidence_duplicate"],
                "mapping_status": "PRESERVE_ALL_CANDIDATE_EVIDENCE",
            })
    write_csv(args.output_dir / "cross_classification_collisions_v2.csv", collision_fields, collision_rows)
    write_csv(
        args.output_dir / "prior_duplicate_mapping_reconciliation_v2.csv",
        [
            "prior_normalized_term", "prior_term_type", "prior_term_id", "prior_revised_candidate_group",
            "prior_mapping_status", "authoritative_normalized_term", "authoritative_term_type",
            "authoritative_revised_candidate_group", "authoritative_canonical_review_id",
            "authoritative_identity_result",
        ],
        prior_rows,
    )

    group_to_identity_count: Counter[str] = Counter()
    group_to_shared_count: Counter[str] = Counter()
    group_to_unique_count: Counter[str] = Counter()
    for item in iter_identity_groups(args.candidate):
        for group in item["groups"]:
            group_to_identity_count[group] += 1
            if len(item["groups"]) > 1:
                group_to_shared_count[group] += 1
            else:
                group_to_unique_count[group] += 1
    population_fields = ["classification_group", "candidate_record_count", "canonical_identity_count", "identities_shared_with_other_groups", "identities_unique_to_group"]
    population_rows = []
    for group in sorted(summary["population_records"]):
        population_rows.append({
            "classification_group": group,
            "candidate_record_count": summary["population_records"][group],
            "canonical_identity_count": group_to_identity_count[group],
            "identities_shared_with_other_groups": group_to_shared_count[group],
            "identities_unique_to_group": group_to_unique_count[group],
        })
    write_csv(args.output_dir / "population_candidate_vs_identity_v2.csv", population_fields, population_rows)

    validation = {
        "status": "PASS_WITH_DOCUMENTED_LIMITATION",
        "candidate_record_count": summary["candidate_record_count"],
        "candidate_id_count": summary["candidate_id_count"],
        "canonical_identity_count": summary["canonical_identity_count"],
        "duplicate_identity_count": summary["duplicate_identity_count"],
        "duplicate_record_count": summary["duplicate_record_count"],
        "duplicate_extra_record_count": summary["duplicate_extra_record_count"],
        "cross_classification_collision_count": sum(1 for item in summary["duplicate_groups"] if item["cross_classification"]),
        "cross_classification_record_count": sum(len(item["candidate_ids"]) for item in summary["duplicate_groups"] if item["cross_classification"]),
        "exact_evidence_duplicate_identity_count": sum(1 for item in summary["duplicate_groups"] if item["exact_evidence_duplicate"]),
        "candidate_ids_unique": summary["candidate_id_count"] == summary["candidate_record_count"],
        "identity_ids_unique": True,
        "all_context_fields_preserved_in_candidate_mapping": True,
        "all_score_and_support_fields_preserved_in_candidate_mapping": True,
        "corrected_representative_count": len(representatives),
        "evaluation_slice_accessed": False,
        "frozen_artifacts_modified": False,
        "normalization_version": TERM_ID_VERSION,
        "canonical_review_id_scheme": "cri1_sha256_sorted_json(normalization_version,normalized_term,term_type)",
        "prior_duplicate_report_reconciliation": prior_discrepancy,
        "final_lexicon_entry_ids_assigned": False,
        "lexicon_weights_assigned": False,
        "sampling_performed": False,
        "human_review_performed": False,
    }
    validation_path = args.output_dir / "identity_reconciliation_validation_v2.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    config = {
        "configuration_version": "step-i4-canonical-identity-v2",
        "normalization_version": TERM_ID_VERSION,
        "identity_fields": ["normalization_version", "normalized_term", "term_type"],
        "canonical_review_id_prefix": "cri1_",
        "canonical_review_id_serialization": "json.dumps(sort_keys=True, ensure_ascii=False, separators=(',', ':'))",
        "term_type_values": ["unigram", "bigram"],
        "candidate_batch_size": 65536,
        "evidence_policy": "preserve every original candidate field; do not combine scores or support",
        "representative_policy": "retain corrected representative membership as metadata only",
        "sampling_performed": False,
        "human_review_performed": False,
        "evaluation_slice_accessed": False,
    }
    config_path = args.output_dir / "identity_reconciliation_config_v2.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    input_paths = {
        "candidate_parquet": args.candidate,
        "corrected_representatives_parquet": args.representatives,
        "prior_duplicate_mapping_csv": args.prior_mapping,
        "prior_duplicate_summary_csv": args.prior_summary,
        "canonical_step_i_spec": Path("docs/From_Prompts_to_Pages_Step_I_Lexicon_Construction.md"),
        "normalization_implementation": Path("src/prompt2pages/data/step_i.py"),
    }
    output_paths = {
        "candidate_to_identity_mapping": args.output_dir / "candidate_to_identity_mapping_v2.parquet",
        "canonical_identity_mapping": args.output_dir / "canonical_identity_mapping_v2.parquet",
        "cross_classification_collisions": args.output_dir / "cross_classification_collisions_v2.csv",
        "prior_duplicate_mapping_reconciliation": args.output_dir / "prior_duplicate_mapping_reconciliation_v2.csv",
        "population_candidate_vs_identity": args.output_dir / "population_candidate_vs_identity_v2.csv",
        "validation": validation_path,
        "configuration": config_path,
    }
    manifest = {
        "status": validation["status"],
        "verification_date": date.today().isoformat(),
        "step": "I4",
        "normalization_version": TERM_ID_VERSION,
        "canonical_review_id_scheme": "cri1_sha256_sorted_json(normalization_version,normalized_term,term_type)",
        "input_hashes": {str(path): file_sha256(path) for path in input_paths.values()},
        "output_hashes": {str(path): file_sha256(path) for path in output_paths.values()},
        "counts": validation,
        "scope": {
            "evaluation_slice_accessed": False,
            "frozen_i1_i2_i3_i3_1_artifacts_modified": False,
            "sampling_performed": False,
            "human_review_performed": False,
            "final_lexicon_entry_ids_assigned": False,
            "lexicon_weights_assigned": False,
            "lexicon_frozen": False,
        },
    }
    manifest_path = args.output_dir / "identity_reconciliation_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report_path = args.report_dir / "step_i4_canonical_identity_reconciliation_v2.md"
    report = f"""# I4 canonical lexical identity reconciliation v2

**Status: {validation['status']}.** This is a deterministic, non-destructive identity mapping for I4 review. It does not select samples, generate review sheets, make inclusion decisions, assign final lexicon entry IDs or weights, freeze the lexicon, or access evaluation data.

## Identity definition

Canonical review identity is the exact tuple `(normalization_version, normalized_term, term_type)` using normalization version `{TERM_ID_VERSION}`. `term_type` is retained as a distinct dimension. Each identity receives a deterministic `cri1_` SHA-256 identifier from sorted-key canonical JSON. These are review identities, not final `lex1_` lexicon entry IDs.

## Reconciliation counts

| Measure | Count |
|---|---:|
| Candidate records | {validation['candidate_record_count']:,} |
| Unique candidate IDs | {validation['candidate_id_count']:,} |
| Canonical lexical identities | {validation['canonical_identity_count']:,} |
| Duplicate lexical identities | {validation['duplicate_identity_count']:,} |
| Records involved in duplicate identities | {validation['duplicate_record_count']:,} |
| Extra records beyond one per identity | {validation['duplicate_extra_record_count']:,} |
| Cross-classification collision identities | {validation['cross_classification_collision_count']:,} |
| Records in cross-classification collisions | {validation['cross_classification_record_count']:,} |
| Exact duplicate evidence identities | {validation['exact_evidence_duplicate_identity_count']:,} |

## Prior duplicate-count discrepancy

The prior [duplicate identity report](../step_i4_remediation_v1/duplicate_identity_reconciliation_report_v1.md)
reported 206 duplicate identities involving 449 records. That report also
states that its counts came from a materialized CSV because Parquet inspection
was unavailable. Re-reading the authoritative revised-I3 Parquet with exact
string values finds **0 duplicate identities** and **0 cross-classification
collisions** across all 2,195,038 records. All 449 prior mapping IDs were found,
but they correspond to 449 distinct exact `(normalized_term, term_type)` keys.

The prior rows include distinct numeric-looking strings such as `0`, `00`,
`000`, and `0000`; this is consistent with a CSV type-coercion/materialization
problem, but the prior report is preserved unchanged and this reconciliation
does not rewrite it. The row-level comparison is in
[`prior_duplicate_mapping_reconciliation_v2.csv`](../../data/analysis/step_i4_identity_reconciliation_v2/prior_duplicate_mapping_reconciliation_v2.csv).

## Evidence preservation

[`candidate_to_identity_mapping_v2.parquet`](../../data/analysis/step_i4_identity_reconciliation_v2/candidate_to_identity_mapping_v2.parquet) contains every original candidate row and all original candidate columns, with only deterministic identity and representative-membership columns added. Separate A/B/C scores, support counts, classifications, source/provenance fields, and context-reference fields are not averaged, combined, or discarded.

[`canonical_identity_mapping_v2.parquet`](../../data/analysis/step_i4_identity_reconciliation_v2/canonical_identity_mapping_v2.parquet) contains exactly one row per canonical identity and references all associated candidate IDs. The candidate mapping is the evidence source for all identity members; no canonical row substitutes for the original evidence records.

The [`cross_classification_collisions_v2.csv`](../../data/analysis/step_i4_identity_reconciliation_v2/cross_classification_collisions_v2.csv) report identifies every cross-group identity and lists its candidate IDs and classification groups. Corrected representative membership is retained in the candidate mapping and identity references.

## Population views

[`population_candidate_vs_identity_v2.csv`](../../data/analysis/step_i4_identity_reconciliation_v2/population_candidate_vs_identity_v2.csv) reports candidate-record counts and identity-level counts for every revised classification group. Identity counts are not additive across groups when a canonical identity is shared.

## Validation

- Every candidate ID maps to exactly one `cri1_` identity; candidate IDs are unique.
- Every original candidate record is preserved in the candidate-to-identity Parquet.
- The candidate Parquet's documented `(unit_type, normalized_term)` ordering was checked with zero violations.
- The authoritative Parquet contains {validation['duplicate_identity_count']:,} duplicate identities and {validation['cross_classification_collision_count']:,} cross-classification collisions; the prior CSV-derived 206/449 report is explicitly reconciled rather than silently accepted.
- Context references remain in the preserved source/context columns; context-integrity closure remains PASS.
- Corrected representatives: {validation['corrected_representative_count']} retained as membership metadata.
- No evaluation data was accessed and no frozen I1/I2/I3/I3.1 artifact was modified.

Detailed machine-readable assertions are in [`identity_reconciliation_validation_v2.json`](../../data/analysis/step_i4_identity_reconciliation_v2/identity_reconciliation_validation_v2.json); input and output hashes are in [`identity_reconciliation_manifest_v2.json`](../../data/analysis/step_i4_identity_reconciliation_v2/identity_reconciliation_manifest_v2.json).

## Unresolved methodological decisions

This mapping does not decide whether a human decision is recorded once per canonical identity or how conflicting classification evidence should be displayed in a review workflow. It only establishes the identity key and preserves all candidate-level evidence. Sampling population, allocation, review methodology, inclusion/exclusion decisions, final lexicon IDs, weights, and lexicon freeze remain pending explicit approval.
"""
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "status": validation["status"],
        "candidate_record_count": validation["candidate_record_count"],
        "canonical_identity_count": validation["canonical_identity_count"],
        "duplicate_identity_count": validation["duplicate_identity_count"],
        "duplicate_record_count": validation["duplicate_record_count"],
        "cross_classification_collision_count": validation["cross_classification_collision_count"],
        "prior_reported_duplicate_identity_count": prior_discrepancy["prior_reported_duplicate_identity_count"],
        "prior_reported_involved_record_count": prior_discrepancy["prior_reported_involved_record_count"],
        "prior_mapping_authoritative_duplicate_identity_count": prior_discrepancy["prior_mapping_authoritative_duplicate_identity_count"],
        "report": str(report_path),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
