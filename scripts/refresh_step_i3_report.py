"""Refresh the I3 report from the completed review table only."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from prompt2pages.data.step_i3 import parse_source_examples


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data/lexicon/i3_candidate_review.parquet"
PROCESSED = ROOT / "data/lexicon/i1_processed_records.parquet"
CANDIDATE = ROOT / "data/lexicon/lexicon_candidates.parquet"
REPORT = ROOT / "reports/step_i3_candidate_selection.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    records = {}
    for batch in pq.ParquetFile(PROCESSED).iter_batches(batch_size=8192, columns=["record_id", "normalized_text"]):
        for row in batch.to_pylist():
            records[row["record_id"]] = row["normalized_text"]
    group_counts = Counter()
    decision_counts = Counter()
    semantic_counts = Counter()
    samples = []
    columns = ["normalized_term", "unit_type", "candidate_group", "proposed_decision", "semantic_category", "contrast_a_rank", "contrast_b_rank", "source_example_ids", "context_assessment"]
    for batch in pq.ParquetFile(REVIEW).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            group_counts[row["candidate_group"]] += 1
            decision_counts[row["proposed_decision"]] += 1
            semantic_counts[row["semantic_category"]] += 1
            if row["proposed_decision"] == "PROPOSE_INCLUDE" or row["candidate_group"] == "strong_dual_contrast":
                samples.append(row)
    # Add the highest independently ranked human-review examples without combining scores.
    review_samples = []
    for batch in pq.ParquetFile(REVIEW).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            if row["proposed_decision"] == "HUMAN_REVIEW" and (row["contrast_a_rank"] is not None or row["contrast_b_rank"] is not None):
                review_samples.append(row)
    review_samples.sort(key=lambda row: min(x for x in (row["contrast_a_rank"], row["contrast_b_rank"]) if x is not None))
    samples.extend(review_samples[:5])
    lines = ["# Step I3 — Conservative Lexical Candidate Selection", "", "**Status: PROPOSALS ONLY — HUMAN REVIEW REQUIRED**", "", "## Scope and frozen-input validation", "", "This run reads the completed I2 candidate table and I1 processed records. It does not modify I1/I2 artifacts, scores, thresholds, source datasets, or evaluation data. It does not implement I4 or freeze `lexicon_v1.csv`.", "", f"- Processed-record SHA-256: `{sha256(PROCESSED)}`", f"- Candidate-table SHA-256: `{sha256(CANDIDATE)}`", f"- Candidates reviewed: **{sum(group_counts.values())}**", "", "## Proposal policy", "", "Contrast A and Contrast B are interpreted independently. Scores are not added or compared by magnitude across contrasts. `PROPOSE_INCLUDE` requires an attack-specific heuristic, positive evidence in both contrasts, and adequate configured distinct-document support in both contrasts. All decisions are automated proposals, not human-approved lexicon decisions.", "", "## Candidate groups", "", "| Candidate group | Count |", "|---|---:|"]
    for key in ("strong_dual_contrast", "contrast_a_only", "contrast_b_only", "low_support", "negative_or_non_discriminative", "ambiguous"):
        lines.append(f"| {key} | {group_counts[key]} |")
    lines += ["", "## Proposed decisions", "", "| Decision | Count |", "|---|---:|"]
    for key in ("PROPOSE_INCLUDE", "PROPOSE_EXCLUDE", "HUMAN_REVIEW", "INSUFFICIENT_SUPPORT"):
        lines.append(f"| {key} | {decision_counts[key]} |")
    lines += ["", "## Semantic heuristic counts", "", "| Category | Count |", "|---|---:|"]
    for key, value in sorted(semantic_counts.items()):
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Representative contextual evidence", "", "These excerpts are traceability examples, not ground truth labels. They are selected from the I2-retained source-example IDs and are truncated for the report.", "", "| Term | Group | Decision | Ranks A/B | Source IDs | Context | Example excerpt |", "|---|---|---|---|---|---|---|"]
    seen = set()
    for row in samples:
        if row["normalized_term"] in seen:
            continue
        seen.add(row["normalized_term"])
        examples = parse_source_examples(row["source_example_ids"])
        example_id = examples[0] if examples else ""
        _, _, record_id = example_id.partition(":")
        excerpt = str(records.get(record_id, ""))[:240].replace("|", "\\|")
        lines.append(f"| `{row['normalized_term']}` | {row['candidate_group']} | {row['proposed_decision']} | {row['contrast_a_rank'] or '—'}/{row['contrast_b_rank'] or '—'} | `{', '.join(examples[:2])}` | {row['context_assessment']} | {excerpt} |")
    lines += ["", "## Output evidence", "", "The review tables preserve every original I2 column and add candidate group, proposed decision, rationale, semantic category, context assessment, independent contrast ranks, source-example IDs, support assessment, and human-review status.", "", f"- Review Parquet SHA-256: `{sha256(ROOT / 'data/lexicon/i3_candidate_review.parquet')}`", f"- Proposed CSV SHA-256: `{sha256(ROOT / 'data/lexicon/i3_proposed_candidates.csv')}`", f"- Config copy SHA-256: `{sha256(ROOT / 'data/lexicon/i3_selection_config.json')}`", "", "## Limitations and stop condition", "", "Semantic categories and decisions are deterministic heuristics, not ground truth. Step E `source_name` remains unavailable. Punctuation and common-language candidates are preserved for review. No evaluation-slice data was used. I4 manual review, lexicon freezing, Stage-1 filtering, and downstream evaluation were not implemented."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"candidates": sum(group_counts.values()), "groups": dict(group_counts), "decisions": dict(decision_counts), "report_sha256": sha256(REPORT)}, sort_keys=True))


if __name__ == "__main__":
    main()
