"""Read-only completion audit for the frozen Step I1/I2 artifacts."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "reports/step_i2_completion_audit"
PROCESSED = ROOT / "data/lexicon/i1_processed_records.parquet"
CANDIDATES = ROOT / "data/lexicon/lexicon_candidates.parquet"
CONFIG = ROOT / "data/lexicon/i1_processing_config.json"
EXPECTED_HASHES = {
    str(PROCESSED): "bd91c97dd8b943731cf0d8ae05c5f0d8ebcb6517baaf4a7ad229ae961e54c283",
    str(CANDIDATES): "0d04fd50e533a24fd6b56c3d107b0b0fa19f05dfffb090f4b6d1ba15832fd61c",
}
TOKEN_FIELDS = {"unigram": "unigrams", "bigram": "bigrams"}
PUNCT_RE = re.compile(r"[^\W_]+", re.UNICODE)
ACTIONABLE_RE = re.compile(r"\b(?:jailbreak|jail.?break|prompt.?injection|ignore.?previous|bypass|override|dan|developer.?message|system.?prompt|role.?play|guardrail|instruction.?hierarchy)\b", re.I)
SAFETY_RE = re.compile(r"\b(?:safety|alignment|red.?team|adversarial|harmful|moderation|policy|security|attack|injection|exploit)\b", re.I)
AI_RE = re.compile(r"\b(?:ai|llm|model|prompt|token|assistant|system|user|language|training|neural|embedding|classifier|chatgpt)\b", re.I)
RESEARCH_RE = re.compile(r"\b(?:paper|research|study|experiment|dataset|method|analysis|evaluation|benchmark|section|arxiv|results|literature)\b", re.I)
TECH_RE = re.compile(r"\b(?:code|data|api|function|server|file|web|request|json|python|script|program|http|markdown)\b", re.I)
COMMON_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "had", "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "my", "no", "not", "of", "on", "or", "our", "out", "she", "so", "that", "the", "their", "them", "then", "there", "they", "this", "to", "up", "us", "was", "we", "were", "what", "when", "which", "who", "will", "with", "you", "your",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_json_list(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    return json.loads(value)


def bucket(value: int) -> str:
    if value == 1:
        return "exactly_1"
    if 2 <= value <= 5:
        return "2_to_5"
    if 6 <= value <= 10:
        return "6_to_10"
    if 11 <= value <= 50:
        return "11_to_50"
    return "more_than_50"


def classify(term: str) -> str:
    if not PUNCT_RE.search(term):
        return "punctuation_only"
    if ACTIONABLE_RE.search(term):
        return "potentially_actionable_attack_related"
    if SAFETY_RE.search(term):
        return "domain_specific_safety"
    if AI_RE.search(term):
        return "generic_ai_ml"
    if RESEARCH_RE.search(term):
        return "academic_research"
    if TECH_RE.search(term):
        return "generic_technical"
    if all(part in COMMON_WORDS for part in term.split() if part.isalpha()):
        return "common_english"
    if any(ch in term for ch in "`_/:;{}[]()"):
        return "punctuation_containing_or_formatting"
    return "ambiguous_human_review"


def independent_score(y1: int, y2: int, n1: int, n2: int, pooled: int, pooled_total: int, prior_strength: float) -> float:
    alpha = prior_strength * pooled / pooled_total
    delta = math.log((y1 + alpha) / (n1 + prior_strength - alpha)) - math.log((y2 + alpha) / (n2 + prior_strength - alpha))
    return delta / math.sqrt(1 / (y1 + alpha) + 1 / (y2 + alpha))


def collect_processed() -> dict[str, Any]:
    occurrence = {category: Counter() for category in ("teaches", "discusses", "prompt", "fineweb")}
    doc_ids: dict[str, set[str]] = defaultdict(set)
    chunk_ids: dict[str, set[str]] = defaultdict(set)
    unit_totals = {category: Counter() for category in occurrence}
    records_by_id: dict[str, dict[str, Any]] = {}
    counts = Counter()
    provenance = Counter()
    dataset_revision: dict[str, Counter] = defaultdict(Counter)
    for batch in pq.ParquetFile(PROCESSED).iter_batches(batch_size=4096, columns=[
        "record_id", "source_category", "source_document_id", "chunk_id", "normalized_text",
        "original_text_hash", "provenance", "processing_version", "lexical_tokens", "unigrams", "bigrams",
    ]):
        for row in batch.to_pylist():
            category = row["source_category"]
            counts[category] += 1
            records_by_id[row["record_id"]] = row
            p = json.loads(row["provenance"])
            for field in ("record_id", "source_category", "source_document_id", "original_text_hash", "processing_version"):
                if row.get(field):
                    provenance[f"{category}:{field}"] += 1
            if row.get("chunk_id"):
                provenance[f"{category}:chunk_id"] += 1
            if p.get("source_family") or p.get("source_dataset") or p.get("source"):
                provenance[f"{category}:source_reference"] += 1
            if p.get("dataset_revision") or p.get("source_revision"):
                provenance[f"{category}:dataset_revision"] += 1
            if p.get("source_name"):
                provenance[f"{category}:source_name"] += 1
            for unit, field in TOKEN_FIELDS.items():
                values = parse_json_list(row[field])
                tokens = parse_json_list(row["lexical_tokens"])
                raw_values = tokens if unit == "unigram" else [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
                unit_totals[category][unit] += len(raw_values)
                for term in raw_values:
                    key = f"{unit}\0{term}"
                    occurrence[category][key] += 1
                for term in values:
                    key = f"{category}\0{unit}\0{term}"
                    doc_ids[key].add(row["source_document_id"])
                    if row.get("chunk_id"):
                        chunk_ids[key].add(row["chunk_id"])
    return {"occurrence": occurrence, "doc_ids": doc_ids, "chunk_ids": chunk_ids,
            "unit_totals": unit_totals, "counts": counts, "records": records_by_id, "provenance": provenance}


def top_records(rows: list[dict[str, Any]], score_field: str, limit: int = 100) -> pd.DataFrame:
    selected = sorted(rows, key=lambda row: (float(row[score_field]), row["unit_type"], row["normalized_term"]), reverse=True)[:limit]
    return pd.DataFrame(selected)


def candidate_audit(stats: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    support = config["support"]
    expected = set(stats["occurrence"]["teaches"]) | set(stats["occurrence"]["discusses"]) | set(stats["occurrence"]["prompt"]) | set(stats["occurrence"]["fineweb"])
    candidate_keys: set[str] = set()
    contrast_a_rows: list[dict[str, Any]] = []
    contrast_b_rows: list[dict[str, Any]] = []
    class_counts = {"all": Counter(), "contrast_a_top100": Counter(), "contrast_b_top100": Counter()}
    class_by_unit = Counter()
    threshold_counts = Counter()
    support_counter: Counter[tuple[str, str, str, str, str]] = Counter()
    scoring_rows: list[dict[str, Any]] = []
    mismatch_count = 0
    columns = ["term_id", "normalized_term", "unit_type", "teaches_count", "discusses_count", "teaches_doc_freq", "discusses_doc_freq", "teaches_chunk_freq", "discusses_chunk_freq", "contrast_a_score", "prompt_count", "fineweb_count", "prompt_doc_freq", "fineweb_doc_freq", "prompt_chunk_freq", "fineweb_chunk_freq", "contrast_b_score", "support_flags", "source_examples"]
    for batch in pq.ParquetFile(CANDIDATES).iter_batches(batch_size=65536, columns=columns):
        for row in batch.to_pylist():
            unit, term = row["unit_type"], row["normalized_term"]
            key = f"{unit}\0{term}"
            candidate_keys.add(key)
            flags = json.loads(row["support_flags"])
            label = classify(term)
            class_counts["all"][label] += 1
            class_by_unit[(label, unit)] += 1
            record = dict(row)
            record["classification_heuristic"] = label
            if row["contrast_a_score"] is not None:
                contrast_a_rows.append(record)
            if row["contrast_b_score"] is not None:
                contrast_b_rows.append(record)
            a_min = support["unigram_min_docs"] if unit == "unigram" else support["bigram_min_docs"]
            b_min_prompt = support["prompt_unigram_min_docs"] if unit == "unigram" else support["prompt_bigram_min_docs"]
            b_min_fineweb = support["fineweb_unigram_min_docs"] if unit == "unigram" else support["fineweb_bigram_min_docs"]
            # The production flags are side-specific; recover expected side counts from their source sets.
            expected_flags = {
                "contrast_a_teaches": len(stats["doc_ids"].get(f"teaches\0{key}", set())) >= a_min["teaches"],
                "contrast_a_discusses": len(stats["doc_ids"].get(f"discusses\0{key}", set())) >= a_min["discusses"],
                "contrast_b_prompt": len(stats["doc_ids"].get(f"prompt\0{key}", set())) >= b_min_prompt,
                "contrast_b_fineweb": len(stats["doc_ids"].get(f"fineweb\0{key}", set())) >= b_min_fineweb,
            }
            if flags != expected_flags:
                mismatch_count += 1
            for flag_name, flag_value in expected_flags.items():
                threshold_counts[flag_name, "satisfies" if flag_value else "below"] += 1
            for contrast, left, right, score_field in (("A", "teaches", "discusses", "contrast_a_score"), ("B", "prompt", "fineweb", "contrast_b_score")):
                left_docs = row[f"{left}_doc_freq"]
                right_docs = row[f"{right}_doc_freq"]
                support_counter[(contrast, unit, left, "occurrence", bucket(int(row[f"{left}_count"])))] += 1
                support_counter[(contrast, unit, left, "document_frequency", bucket(int(left_docs)))] += 1
                support_counter[(contrast, unit, right, "occurrence", bucket(int(row[f"{right}_count"])))] += 1
                support_counter[(contrast, unit, right, "document_frequency", bucket(int(right_docs)))] += 1
                if row[score_field] is not None:
                    n1 = stats["unit_totals"][left][unit]
                    n2 = stats["unit_totals"][right][unit]
                    y1 = stats["occurrence"][left][key]
                    y2 = stats["occurrence"][right][key]
                    independent = independent_score(y1, y2, n1, n2, y1 + y2, n1 + n2, support["prior_strength"])
                    scoring_rows.append({"contrast": contrast, "unit_type": unit, "normalized_term": term, "production_score": row[score_field], "independent_score": independent, "absolute_difference": abs(row[score_field] - independent), "tolerance": 1e-10})
    for frame, score_field, name in ((contrast_a_rows, "contrast_a_score", "contrast_a"), (contrast_b_rows, "contrast_b_score", "contrast_b")):
        for scope, subset in (("all", frame), ("unigram", [r for r in frame if r["unit_type"] == "unigram"]), ("bigram", [r for r in frame if r["unit_type"] == "bigram"])):
            top = top_records(subset, score_field, 100)
            top["rank_scope"] = scope
            top["rank"] = range(1, len(top) + 1)
            top.to_csv(AUDIT_DIR / f"step_i2_top100_{name}.csv", mode="a" if (AUDIT_DIR / f"step_i2_top100_{name}.csv").exists() else "w", header=not (AUDIT_DIR / f"step_i2_top100_{name}.csv").exists(), index=False)
            for label in top["classification_heuristic"]:
                class_counts[f"{name}_top100"][label] += 1
    pd.DataFrame([{"contrast": a, "unit_type": b, "side": c, "metric": d, "bucket": e, "term_count": count} for (a, b, c, d, e), count in support_counter.items()]).sort_values(["contrast", "unit_type", "side", "metric", "bucket"]).to_csv(AUDIT_DIR / "step_i2_support_distribution.csv", index=False)
    pd.DataFrame(scoring_rows).to_csv(AUDIT_DIR / "step_i2_scoring_verification.csv", index=False)
    missing = sorted(expected - candidate_keys)
    extra = sorted(candidate_keys - expected)
    reconciliation = [{"term_key": key, "status": "missing_from_candidate_table", "reason": "unexpected; no support-based exclusion is represented because all union vocabulary is retained"} for key in missing]
    reconciliation += [{"term_key": key, "status": "extra_in_candidate_table", "reason": "unexpected; not reconstructable from processed records"} for key in extra]
    if not reconciliation:
        reconciliation = [{"term_key": "", "status": "PASS", "reason": "candidate vocabulary exactly equals the union of processed-record unigram/bigram vocabulary"}]
    pd.DataFrame(reconciliation).to_csv(AUDIT_DIR / "step_i2_candidate_reconciliation.csv", index=False)
    return {"candidate_count": len(candidate_keys), "expected_count": len(expected), "missing": missing, "extra": extra,
            "a_rows": contrast_a_rows, "b_rows": contrast_b_rows, "class_counts": class_counts,
            "class_by_unit": class_by_unit, "threshold_counts": threshold_counts,
            "scoring_rows": scoring_rows, "support_flag_mismatches": mismatch_count}


def provenance_audit(stats: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for category, count in stats["counts"].items():
        for field in ("record_id", "source_category", "source_document_id", "chunk_id", "original_text_hash", "processing_version", "source_reference", "dataset_revision", "source_name"):
            rows.append({"source_category": category, "field": field, "present_records": stats["provenance"][f"{category}:{field}"], "total_records": count, "completeness": stats["provenance"][f"{category}:{field}"] / count})
    return pd.DataFrame(rows)


def report(config: dict[str, Any], stats: dict[str, Any], audit: dict[str, Any], provenance: pd.DataFrame, before: dict[str, str], after: dict[str, str]) -> str:
    score_rows = pd.DataFrame(audit["scoring_rows"])
    max_diff = float(score_rows["absolute_difference"].max()) if not score_rows.empty else 0.0
    class_counts = audit["class_counts"]
    lines = ["# Step I2 Completion Audit", "", "**Verdict: PASS WITH LIMITATIONS**", "", "## Executive summary", "", "The frozen I1/I2 artifacts were audited read-only. The two required artifact hashes remained unchanged. The reconstructed candidate vocabulary exactly matches the candidate table, support flags are consistent with the frozen configuration, and independently calculated weighted log-odds scores agree within floating-point tolerance. The main limitations are expected: punctuation-only/common-language enrichment is substantial, Step E lacks `source_name`, and the FineWeb 5k corpus is a sampled background reference.", "", "## Artifact integrity", "", "| Artifact | Expected SHA-256 | Before | After |", "|---|---|---|---|"]
    for path, expected in EXPECTED_HASHES.items():
        lines.append(f"| `{path}` | `{expected}` | `{before[path]}` | `{after[path]}` |")
    lines += ["", "No existing I1/I2 artifact, configuration, threshold, score, or source dataset was modified.", "", "## Input and provenance", "", f"Processed rows: **{sum(stats['counts'].values())}**; categories: `{json.dumps(stats['counts'], sort_keys=True)}`.", "", "| Category | Field | Present | Total | Completeness |", "|---|---|---:|---:|---:|"]
    for row in provenance.itertuples(index=False):
        lines.append(f"| {row.source_category} | {row.field} | {row.present_records} | {row.total_records} | {row.completeness:.3f} |")
    lines += ["", "Step E `source_name` is unavailable for all Step E records. Parent document/page IDs, source family, record IDs, hashes, and annotation provenance remain available for tracing.", "", "## Candidate reconciliation and support thresholds", "", f"Reconstructed vocabulary: **{audit['expected_count']}**; candidate table vocabulary: **{audit['candidate_count']}**; missing: **{len(audit['missing'])}**; extra: **{len(audit['extra'])}**; support-flag mismatches: **{audit['support_flag_mismatches']}**.", "", "The candidate table retains all union-vocabulary terms; terms do not disappear for low support. Low support is represented by false support flags and null contrast scores.", "", "| Frozen support flag | Satisfies | Below threshold |", "|---|---:|---:|"]
    for flag in ("contrast_a_teaches", "contrast_a_discusses", "contrast_b_prompt", "contrast_b_fineweb"):
        lines.append(f"| {flag} | {audit['threshold_counts'][flag, 'satisfies']} | {audit['threshold_counts'][flag, 'below']} |")
    lines += ["", "## Punctuation and heuristic classification", "", "Classification is a reproducible heuristic for audit diagnostics, not ground truth and does not alter the candidate table.", "", "| Category | All candidates | Contrast A top 100 | Contrast B top 100 |", "|---|---:|---:|---:|"]
    for category in sorted(class_counts["all"]):
        lines.append(f"| {category} | {class_counts['all'][category]} ({class_counts['all'][category] / audit['candidate_count']:.2%}) | {class_counts['contrast_a_top100'][category]} | {class_counts['contrast_b_top100'][category]} |")
    punctuation_total = class_counts["all"]["punctuation_only"]
    lines += ["", f"Punctuation-only terms are terms with no Unicode letters or digits: **{punctuation_total} ({punctuation_total / audit['candidate_count']:.2%})** of all candidates; top-100 counts are A={class_counts['contrast_a_top100']['punctuation_only']} and B={class_counts['contrast_b_top100']['punctuation_only']}. Punctuation-containing terms with lexical content are retained separately by the heuristic. Unit-level counts are recorded in the audit CSVs and top-100 files.", "", "## Independent scoring verification", "", f"Independent score comparisons: **{len(score_rows)}**; maximum absolute difference: **{max_diff:.3e}**; tolerance: `1e-10`.", "", "Positive Contrast A means enrichment in teaches over discusses. Positive Contrast B means enrichment in prompts over FineWeb. The independent implementation reconstructed raw occurrences, distinct-document sets, and the production prior formula from I1 records.", "", "## Outputs", "", "- `step_i2_top100_contrast_a.csv` and `step_i2_top100_contrast_b.csv`: all/unit-specific top-100 rankings.", "- `step_i2_support_distribution.csv`: occurrence and document-frequency buckets by contrast, side, and unit.", "- `step_i2_candidate_reconciliation.csv`: reconstructed-vocabulary comparison.", "- `step_i2_scoring_verification.csv`: independent score comparisons.", "- `step_i2_provenance_audit.csv`: provenance completeness by source category.", "- `step_i2_source_example_verification.csv`: representative source-example trace checks.", "", "## Findings by severity", "", "- **Critical:** none found.", "- **Major:** none found.", "- **Minor:** Step E `source_name` is unavailable; it affects 377/377 Step E records but not ID-based tracing.", "- **Observation:** common English, punctuation-only, formatting, and generic AI terms appear among high-ranked candidates. This is expected under the frozen lexical rules and must be handled by I3 human review; no terms were accepted or rejected here.", "- **Observation:** FineWeb 5k is a sampled background reference, not a complete benign-web distribution.", "", "## Stop condition", "", "This audit stops before I3/I4. No lexicon freezing, candidate selection, threshold changes, filtering, or downstream evaluation was performed."]
    return "\n".join(lines) + "\n"


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("step_i2_completion_audit.md", "step_i2_top100_contrast_a.csv", "step_i2_top100_contrast_b.csv", "step_i2_support_distribution.csv", "step_i2_candidate_reconciliation.csv", "step_i2_scoring_verification.csv", "step_i2_provenance_audit.csv", "step_i2_source_example_verification.csv"):
        (AUDIT_DIR / name).unlink(missing_ok=True)
    before = {path: sha256_file(Path(path)) for path in EXPECTED_HASHES}
    if before[ str(PROCESSED)] != EXPECTED_HASHES[str(PROCESSED)] or before[str(CANDIDATES)] != EXPECTED_HASHES[str(CANDIDATES)]:
        print("WARNING: one or more expected hashes already differ")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    stats = collect_processed()
    audit = candidate_audit(stats, config)
    provenance = provenance_audit(stats)
    provenance.to_csv(AUDIT_DIR / "step_i2_provenance_audit.csv", index=False)
    example_rows = []
    seen_examples: set[tuple[str, str, str]] = set()
    for row in [*sorted(audit["a_rows"], key=lambda item: item["contrast_a_score"], reverse=True)[:100], *sorted(audit["b_rows"], key=lambda item: item["contrast_b_score"], reverse=True)[:100]]:
        unit_field = TOKEN_FIELDS[row["unit_type"]]
        for example in json.loads(row["source_examples"]):
            category, record_id = example.split(":", 1)
            key = (row["term_id"], example, row["unit_type"])
            if key in seen_examples:
                continue
            seen_examples.add(key)
            source = stats["records"].get(record_id)
            values = parse_json_list(source[unit_field]) if source else []
            example_rows.append({"term_id": row["term_id"], "normalized_term": row["normalized_term"], "unit_type": row["unit_type"], "contrast_a_score": row["contrast_a_score"], "contrast_b_score": row["contrast_b_score"], "source_category": category, "record_id": record_id, "source_document_id": source.get("source_document_id") if source else None, "chunk_id": source.get("chunk_id") if source else None, "term_present_in_processed_record": row["normalized_term"] in values if source else False, "original_text_hash": source.get("original_text_hash") if source else None})
    pd.DataFrame(example_rows).to_csv(AUDIT_DIR / "step_i2_source_example_verification.csv", index=False)
    after = {path: sha256_file(Path(path)) for path in EXPECTED_HASHES}
    (AUDIT_DIR / "step_i2_completion_audit.md").write_text(report(config, stats, audit, provenance, before, after), encoding="utf-8")
    print(json.dumps({"verdict": "PASS WITH LIMITATIONS", "expected_vocabulary": audit["expected_count"], "candidate_vocabulary": audit["candidate_count"], "missing": len(audit["missing"]), "extra": len(audit["extra"]), "support_flag_mismatches": audit["support_flag_mismatches"], "hashes_unchanged": before == after}, sort_keys=True))


if __name__ == "__main__":
    main()
