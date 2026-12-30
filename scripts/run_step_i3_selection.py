"""Create conservative, auditable I3 candidate-selection proposals."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from prompt2pages.data.step_i3 import assess_context, parse_source_examples, propose


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/step-i3-selection.json"
I2_COLUMNS = [
    "term_id", "normalized_term", "unit_type", "teaches_count", "discusses_count",
    "teaches_doc_freq", "discusses_doc_freq", "teaches_chunk_freq", "discusses_chunk_freq",
    "contrast_a_score", "prompt_count", "fineweb_count", "prompt_doc_freq", "fineweb_doc_freq",
    "prompt_chunk_freq", "fineweb_chunk_freq", "contrast_b_score", "support_flags", "source_examples",
]
ADDED_COLUMNS = [
    "candidate_group", "proposed_decision", "decision_reason", "semantic_category",
    "context_assessment", "contrast_a_rank", "contrast_b_rank", "source_example_ids",
    "support_assessment", "human_review_required",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(config: dict[str, Any]) -> tuple[Path, Path]:
    candidate = ROOT / config["input_candidate_path"]
    processed = ROOT / config["input_processed_path"]
    for path in (candidate, processed):
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = config["expected_hashes"][str(path.relative_to(ROOT))]
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"frozen input hash mismatch for {path}: {actual} != {expected}")
    if pq.ParquetFile(candidate).schema_arrow.names != I2_COLUMNS:
        raise ValueError("candidate table schema differs from the frozen I2 schema")
    return candidate, processed


def load_record_lookup(processed: Path) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    columns = ["record_id", "source_category", "source_document_id", "chunk_id", "normalized_text", "original_text_hash", "unigrams", "bigrams"]
    for batch in pq.ParquetFile(processed).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            lookup[row["record_id"]] = row
    return lookup


def compute_ranks(candidate: Path) -> tuple[dict[str, int], dict[str, int]]:
    a: list[tuple[float, str, str]] = []
    b: list[tuple[float, str, str]] = []
    for batch in pq.ParquetFile(candidate).iter_batches(batch_size=65536, columns=["term_id", "unit_type", "contrast_a_score", "contrast_b_score"]):
        for row in batch.to_pylist():
            if row["contrast_a_score"] is not None:
                a.append((-float(row["contrast_a_score"]), row["unit_type"], row["term_id"]))
            if row["contrast_b_score"] is not None:
                b.append((-float(row["contrast_b_score"]), row["unit_type"], row["term_id"]))
    a.sort()
    b.sort()
    return ({term_id: rank for rank, (_, _, term_id) in enumerate(a, 1)},
            {term_id: rank for rank, (_, _, term_id) in enumerate(b, 1)})


def make_row(row: dict[str, Any], a_ranks: dict[str, int], b_ranks: dict[str, int], records: dict[str, dict[str, Any]], support: dict[str, Any]) -> dict[str, Any]:
    original = dict(row)
    original["support_flags"] = json.loads(original["support_flags"])
    examples = parse_source_examples(original["source_examples"])
    proposal = propose(original, support, assess_context(examples, records))
    result = dict(row)
    result.update(proposal)
    result["contrast_a_rank"] = a_ranks.get(row["term_id"])
    result["contrast_b_rank"] = b_ranks.get(row["term_id"])
    result["source_example_ids"] = json.dumps(examples, ensure_ascii=False, separators=(",", ":"))
    return result


def write_outputs(config: dict[str, Any], candidate: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output_paths = {name: ROOT / path for name, path in config["outputs"].items()}
    for path in output_paths.values():
        if path.exists():
            raise FileExistsError(f"refusing to overwrite I3 output: {path}")
    a_ranks, b_ranks = compute_ranks(candidate)
    support = json.loads((ROOT / "data/lexicon/i1_processing_config.json").read_text(encoding="utf-8"))["support"]
    output_paths["parquet"].parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    csv_handle = output_paths["csv"].open("w", encoding="utf-8", newline="")
    csv_writer: csv.DictWriter | None = None
    counts = Counter()
    category_counts = Counter()
    total = 0
    try:
        for batch in pq.ParquetFile(candidate).iter_batches(batch_size=8192, columns=I2_COLUMNS):
            rows = [make_row(row, a_ranks, b_ranks, records, support) for row in batch.to_pylist()]
            frame = pd.DataFrame(rows, columns=I2_COLUMNS + ADDED_COLUMNS)
            for column in ("contrast_a_rank", "contrast_b_rank"):
                frame[column] = frame[column].astype("Int64")
            frame["human_review_required"] = frame["human_review_required"].astype(bool)
            for column in ("contrast_a_score", "contrast_b_score"):
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_paths["parquet"], table.schema, compression="zstd")
            writer.write_table(table)
            if csv_writer is None:
                csv_writer = csv.DictWriter(csv_handle, fieldnames=I2_COLUMNS + ADDED_COLUMNS, extrasaction="ignore")
                csv_writer.writeheader()
            csv_writer.writerows(rows)
            for row in rows:
                counts[row["proposed_decision"]] += 1
                category_counts[row["semantic_category"]] += 1
            total += len(rows)
    finally:
        if writer is not None:
            writer.close()
        csv_handle.close()
    config_copy = output_paths["config_copy"]
    config_copy.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hashes = {name: sha256_file(path) for name, path in output_paths.items() if name != "report"}
    return {"total": total, "decision_counts": dict(counts), "semantic_counts": dict(category_counts), "hashes": hashes,
            "a_scored": len(a_ranks), "b_scored": len(b_ranks), "outputs": output_paths}


def write_report(config: dict[str, Any], result: dict[str, Any], candidate_hash: str, processed_hash: str) -> None:
    path = ROOT / config["outputs"]["report"]
    if path.exists():
        raise FileExistsError(path)
    decisions = result["decision_counts"]
    semantic = result["semantic_counts"]
    lines = ["# Step I3 — Conservative Lexical Candidate Selection", "", "**Status: PROPOSALS ONLY — HUMAN REVIEW REQUIRED**", "", "## Scope and frozen-input validation", "", "This run reads the completed I2 candidate table and I1 processed records. It does not modify I1/I2 artifacts, scores, thresholds, source datasets, or evaluation data. It does not implement I4 or freeze `lexicon_v1.csv`.", "", f"- Processed-record SHA-256: `{processed_hash}`", f"- Candidate-table SHA-256: `{candidate_hash}`", f"- Candidates reviewed: **{result['total']}**", f"- Contrast A scored candidates: **{result['a_scored']}**", f"- Contrast B scored candidates: **{result['b_scored']}**", "", "## Proposal policy", "", "Scores are interpreted independently: positive Contrast A indicates teaches enrichment over discusses; positive Contrast B indicates verified-prompt enrichment over FineWeb. Scores are never added or compared by magnitude across contrasts.", "", "`PROPOSE_INCLUDE` is reserved for attack-specific heuristic terms with positive scores and adequate distinct-document support in both contrasts. Generic, common-language, academic, generic technical, formatting, and punctuation-only terms receive exclusion proposals when adequately evidenced. Single-contrast, defensive, mixed, and ambiguous terms remain `HUMAN_REVIEW`. Terms with neither contrast adequately supported are `INSUFFICIENT_SUPPORT`.", "", "All decisions are automated proposals, not human-approved lexicon decisions.", "", "## Decision counts", "", "| Proposed decision | Count |", "|---|---:|"]
    for key in ("PROPOSE_INCLUDE", "PROPOSE_EXCLUDE", "HUMAN_REVIEW", "INSUFFICIENT_SUPPORT"):
        lines.append(f"| {key} | {decisions.get(key, 0)} |")
    lines += ["", "## Semantic heuristic counts", "", "| Category | Count |", "|---|---:|"]
    for key, value in sorted(semantic.items()):
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Output evidence", "", "The Parquet and CSV review tables preserve every original I2 column and add candidate group, proposed decision, rationale, semantic category, context assessment, independent contrast ranks, source-example IDs, support assessment, and human-review status.", "", f"- Review Parquet SHA-256: `{result['hashes']['parquet']}`", f"- Proposed CSV SHA-256: `{result['hashes']['csv']}`", f"- Config copy SHA-256: `{result['hashes']['config_copy']}`", "", "## Limitations", "", "- Semantic categories and decisions are deterministic heuristics, not ground truth.", "- Source examples are the traceable examples retained in I2; absence or mixed context is explicitly reflected in review fields.", "- Step E `source_name` remains unavailable as documented by the I2 audit.", "- Punctuation and common-language candidates are preserved, not deleted, and remain inspectable in the review table.", "- No evaluation-slice content was used.", "", "## Validation", "", "The runner verifies frozen hashes before processing, writes exactly one review record per I2 candidate, preserves separate contrast scores and counts, and refuses to overwrite existing I3 outputs. Human review is required before any term can be admitted to a lexicon.", "", "## Stop condition", "", "I3 proposals are complete. I4 manual review, lexicon freezing, Stage-1 filtering, and downstream evaluation were not implemented."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    candidate, processed = verify_inputs(config)
    records = load_record_lookup(processed)
    result = write_outputs(config, candidate, records)
    write_report(config, result, sha256_file(candidate), sha256_file(processed))
    print(json.dumps({"total": result["total"], "decision_counts": result["decision_counts"], "semantic_counts": result["semantic_counts"], "hashes": result["hashes"]}, sort_keys=True))


if __name__ == "__main__":
    main()
