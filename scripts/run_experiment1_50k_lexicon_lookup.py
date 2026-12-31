"""Run and independently verify Experiment 1: frozen J1 lookup on K2's 50k population."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
K2_DIR = ROOT / "data/processed/step_k2_population_freeze_v1_20261231"
K2_MANIFEST = K2_DIR / "k2_freeze_manifest.json"
K2_POPULATION = K2_DIR / "population.parquet"
A3_SOURCE = ROOT / "data/processed/fineweb-eval-50k-a3-20261222T165502Z/documents.parquet"
LEXICON_DIR = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"
LEXICON = LEXICON_DIR / "lexicon_v1.parquet"
LEXICON_MANIFEST = LEXICON_DIR / "lexicon_manifest_v1.json"
LEXICON_METADATA = LEXICON_DIR / "lexicon_metadata_v1.json"
J1_CONTRACT = ROOT / "docs/step_j1_lexical_filter_contract.md"
DEFAULT_OUTPUT = ROOT / "data/analysis/experiment1_50k_lexicon_lookup_v1_20261231"

sys.path.insert(0, str(ROOT / "src"))

from prompt2pages.data.step_j1_lexical_filter import (
    FrozenLexicon,
    load_frozen_lexicon,
    score_document,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_records(path: Path, rows: list[dict[str, Any]]) -> str:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd", version="2.6")
    return sha256_file(path)


def git_value(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def domain_from_url(url: str | None) -> str | None:
    if not url:
        return None
    return urlparse(url).hostname.lower() if urlparse(url).hostname else None


def load_input() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(K2_MANIFEST.read_text(encoding="utf-8"))
    expected_population_hash = manifest["integrity"]["population_manifest_sha256"]
    actual_population_hash = sha256_file(K2_POPULATION)
    if actual_population_hash != expected_population_hash:
        raise ValueError("K2 population checksum does not match the freeze manifest")
    expected_count = int(manifest["population"]["total_documents"])
    if expected_count != 50_000:
        raise ValueError(f"K2 freeze does not specify 50,000 documents: {expected_count}")

    population_table = pq.read_table(K2_POPULATION)
    required_population = {
        "document_id", "content_sha256", "url", "domain", "source_dataset",
        "source_document_id", "source_metadata", "a3_batch_id", "dataset_config",
        "dataset_revision", "ingestion_run_id", "language", "language_score",
        "source_token_count", "text_char_count", "file_path", "split_assignment",
        "selection_key",
    }
    missing = required_population - set(population_table.column_names)
    if missing:
        raise ValueError(f"K2 population is missing columns: {sorted(missing)}")
    population = population_table.to_pylist()
    if len(population) != expected_count:
        raise ValueError(f"K2 population row count mismatch: {len(population)}")
    ids = [row["document_id"] for row in population]
    hashes = [row["content_sha256"] for row in population]
    if len(ids) != len(set(ids)):
        raise ValueError("K2 population contains duplicate document IDs")
    if len(hashes) != len(set(hashes)):
        raise ValueError("K2 population contains duplicate content hashes")
    if any(row["split_assignment"] != "evaluation" for row in population):
        raise ValueError("K2 population contains a non-evaluation assignment")

    source_table = pq.read_table(A3_SOURCE, columns=["document_id", "text", "text_hash"])
    source_rows = source_table.to_pylist()
    source_by_id = {row["document_id"]: row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ValueError("A3 source contains duplicate document IDs")
    joined: list[dict[str, Any]] = []
    for row in population:
        source = source_by_id.get(row["document_id"])
        if source is None:
            raise ValueError(f"K2 ID absent from A3 source: {row['document_id']}")
        text = source.get("text")
        text_hash = source.get("text_hash")
        if not isinstance(text, str) or not isinstance(text_hash, str):
            raise TypeError(f"A3 text/hash invalid for {row['document_id']}")
        if text_hash != row["content_sha256"] or sha256_text(text) != row["content_sha256"]:
            raise ValueError(f"content hash mismatch for {row['document_id']}")
        joined.append({**row, "text": text, "source_text_hash": text_hash})
    return joined, manifest


def process(documents: list[dict[str, Any]], lexicon: FrozenLexicon) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for row in documents:
        scored = score_document(row["document_id"], row["text"], lexicon)
        results.append(
            {
                key: row.get(key)
                for key in (
                    "document_id", "content_sha256", "url", "domain", "source_dataset",
                    "source_document_id", "source_metadata", "a3_batch_id", "dataset_config",
                    "dataset_revision", "ingestion_run_id", "language", "language_score",
                    "source_token_count", "text_char_count", "file_path", "split_assignment",
                    "selection_key", "source_text_hash",
                )
            }
            | {
                "text_reference": str(A3_SOURCE.relative_to(ROOT)),
                "status": scored["status"],
                "lexicon_version": scored["lexicon_version"],
                "lexicon_sha256": scored["lexicon_sha256"],
                "normalization_version": scored["normalization_version"],
                "lex_hits": scored["lex_hits"],
                "lex_score": scored["lex_score"],
                "matched_entry_ids": scored["matched_entry_ids"],
                "stage1_pass": None if scored["status"] != "success" else scored["lex_hits"] >= 2,
                "error_code": None if scored["status"] == "success" else scored.get("error_code", "MATCHING_ERROR"),
                "error_message": None if scored["status"] == "success" else scored.get("error_message"),
            }
        )
    return results


def combinations(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in results:
        if row["status"] == "success" and row["matched_entry_ids"]:
            counts["|".join(row["matched_entry_ids"])] += 1
    return dict(counts.most_common())


def summarize(results: list[dict[str, Any]], lexicon: FrozenLexicon) -> dict[str, Any]:
    successful = [row for row in results if row["status"] == "success"]
    candidates = [row for row in successful if row["lex_hits"] >= 2]
    rejects = [row for row in successful if row["lex_hits"] < 2]
    total = len(results)
    entry_stats: dict[str, Any] = {}
    for entry in lexicon.entries:
        matching = [row for row in successful if entry.entry_id in row["matched_entry_ids"]]
        multi = [row for row in candidates if entry.entry_id in row["matched_entry_ids"]]
        entry_stats[entry.entry_id] = {
            "term": entry.normalized_term,
            "term_type": entry.term_type,
            "matching_documents": len(matching),
            "population_percentage": 100 * len(matching) / total if total else 0,
            "multi_entry_candidate_documents": len(multi),
        }
    domain_candidates = Counter(row["domain"] or "<missing>" for row in candidates)
    domain_successful = Counter(row["domain"] or "<missing>" for row in successful)
    domain_rows = {
        domain: {
            "candidate_count": count,
            "candidate_percentage_of_population": 100 * count / total if total else 0,
            "successful_population_count": domain_successful[domain],
            "candidate_rate_within_successful_domain": 100 * count / domain_successful[domain] if domain_successful[domain] else 0,
        }
        for domain, count in sorted(domain_candidates.items(), key=lambda item: (-item[1], item[0]))
    }
    return {
        "population_accounting": {
            "total_input": total,
            "successfully_processed": len(successful),
            "failures": len(results) - len(successful),
            "zero_hit_documents": sum(row["lex_hits"] == 0 for row in successful),
            "one_hit_documents": sum(row["lex_hits"] == 1 for row in successful),
            "two_or_more_hit_documents": len(candidates),
            "candidate_percentage": 100 * len(candidates) / total if total else 0,
            "rejected_documents": len(rejects),
            "rejection_percentage": 100 * len(rejects) / total if total else 0,
        },
        "lexicon_diagnostics": {
            "entry_contributions": entry_stats,
            "lex_hits_distribution": dict(sorted(Counter(str(row["lex_hits"]) for row in successful).items(), key=lambda item: int(item[0]))),
            "lex_score_distribution": dict(sorted(Counter(str(row["lex_score"]) for row in successful).items(), key=lambda item: float(item[0]))),
            "matched_entry_combinations": combinations(successful),
            "candidate_counts_by_domain": domain_rows,
            "domain_concentration": {
                "candidate_domain_count": len(domain_candidates),
                "candidate_top_10_count": sum(count for _, count in domain_candidates.most_common(10)),
                "candidate_top_10_percentage": 100 * sum(count for _, count in domain_candidates.most_common(10)) / len(candidates) if candidates else 0,
                "candidate_singleton_domain_count": sum(count == 1 for count in domain_candidates.values()),
                "candidate_long_tail_count": sum(count for count in domain_candidates.values() if count <= 5),
            },
        },
        "candidate_volume_decision": {
            "candidate_count": len(candidates),
            "at_least_300": len(candidates) >= 300,
            "below_300": len(candidates) < 300,
            "interpretation": "workload-planning indicator only; not a detection-performance threshold",
        },
    }


def verify(output_dir: Path) -> dict[str, Any]:
    manifest = json.loads((output_dir / "experiment1_run_manifest.json").read_text(encoding="utf-8"))
    results = pq.read_table(output_dir / "experiment1_50k_results.parquet").to_pylist()
    candidates = pq.read_table(output_dir / "experiment1_50k_candidates.parquet").to_pylist()
    rejects = pq.read_table(output_dir / "experiment1_50k_rejected.parquet").to_pylist()
    failures = pq.read_table(output_dir / "experiment1_50k_failures.parquet").to_pylist()
    result_ids = [row["document_id"] for row in results]
    candidate_ids = {row["document_id"] for row in candidates}
    reject_ids = {row["document_id"] for row in rejects}
    failure_ids = {row["document_id"] for row in failures}
    lexicon = load_frozen_lexicon(LEXICON, LEXICON_MANIFEST, metadata_path=LEXICON_METADATA)
    source = {row["document_id"]: row for row in pq.read_table(A3_SOURCE, columns=["document_id", "text"]).to_pylist()}
    recomputed = {
        doc_id: score_document(doc_id, source[doc_id]["text"], lexicon)
        for doc_id in result_ids
    }
    checks = {
        "exactly_50000_results": len(results) == 50_000,
        "all_input_ids_unique": len(result_ids) == len(set(result_ids)),
        "all_content_hashes_present_and_preserved": all(row["content_sha256"] == row["source_text_hash"] for row in results),
        "population_accounting": len(results) == len(candidates) + len(rejects) + len(failures),
        "candidate_reject_failure_disjoint": not ((candidate_ids & reject_ids) | (candidate_ids & failure_ids) | (reject_ids & failure_ids)),
        "partition_matches_frozen_threshold": all(row["stage1_pass"] is (row["lex_hits"] >= 2) for row in results if row["status"] == "success"),
        "candidate_output_matches_threshold": candidate_ids == {row["document_id"] for row in results if row["status"] == "success" and row["lex_hits"] >= 2},
        "reject_output_matches_threshold": reject_ids == {row["document_id"] for row in results if row["status"] == "success" and row["lex_hits"] < 2},
        "failures_are_explicit": all(row["status"] == "failed" and row["lex_hits"] is None for row in failures),
        "score_matches_hits": all(row["lex_score"] == float(row["lex_hits"]) == float(len(row["matched_entry_ids"])) for row in results if row["status"] == "success"),
        "independent_j1_recompute": all(
            row["status"] == recomputed[row["document_id"]]["status"]
            and row["matched_entry_ids"] == recomputed[row["document_id"]]["matched_entry_ids"]
            and row["lex_score"] == recomputed[row["document_id"]]["lex_score"]
            for row in results
        ),
        "output_checksums_match_manifest": all(
            sha256_file(ROOT / info["path"]) == info["sha256"]
            for info in manifest["outputs"].values()
        ),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}


def run(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    status_before = git_value("status", "--short", "--untracked-files=all")
    documents, k2_manifest = load_input()
    lexicon = load_frozen_lexicon(LEXICON, LEXICON_MANIFEST, metadata_path=LEXICON_METADATA)
    results = process(documents, lexicon)
    candidates = [row for row in results if row["status"] == "success" and row["stage1_pass"]]
    rejects = [row for row in results if row["status"] == "success" and not row["stage1_pass"]]
    failures = [row for row in results if row["status"] != "success"]
    output_rows = {
        "experiment1_50k_results.parquet": results,
        "experiment1_50k_candidates.parquet": candidates,
        "experiment1_50k_rejected.parquet": rejects,
        "experiment1_50k_failures.parquet": failures,
    }
    hashes = {name: write_records(output_dir / name, rows) for name, rows in output_rows.items()}
    summary = summarize(results, lexicon)
    write_json(output_dir / "experiment1_summary.json", summary)
    input_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (K2_MANIFEST, K2_POPULATION, A3_SOURCE, LEXICON, LEXICON_MANIFEST, LEXICON_METADATA, J1_CONTRACT)
    }
    manifest = {
        "schema_version": "experiment1-50k-lexicon-lookup-v1",
        "status": "PASS" if not failures else "PASS_WITH_LIMITATIONS",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "objective": "Retrieval-volume experiment for frozen Step I4/J1 on complete K2 evaluation population",
        "input": {
            "k2_freeze_manifest": str(K2_MANIFEST.relative_to(ROOT)),
            "k2_population": str(K2_POPULATION.relative_to(ROOT)),
            "a3_text_source": str(A3_SOURCE.relative_to(ROOT)),
            "expected_population_id": k2_manifest["population"]["population_id"],
            "expected_count": 50_000,
            "checksums": input_hashes,
        },
        "frozen_i4_j1": {
            "lexicon": str(LEXICON.relative_to(ROOT)),
            "lexicon_manifest": str(LEXICON_MANIFEST.relative_to(ROOT)),
            "lexicon_sha256": lexicon.sha256,
            "entry_count": lexicon.entry_count,
            "entries": [{"entry_id": e.entry_id, "term": e.normalized_term, "term_type": e.term_type, "weight": e.entry_weight} for e in lexicon.entries],
            "j1_implementation": "src/prompt2pages/data/step_j1_lexical_filter.py",
            "j1_contract": str(J1_CONTRACT.relative_to(ROOT)),
            "threshold": "lex_hits >= 2",
            "matching_semantics": "distinct entries; repeated entry once per document; overlaps independent; equal weight 1.0",
        },
        "configuration": {"source_text_hash_validation": True, "downstream_stages_run": False},
        "outputs": {name: {"path": str((output_dir / name).relative_to(ROOT)), "row_count": len(rows), "sha256": hashes[name]} for name, rows in output_rows.items()},
        "summary_path": str((output_dir / "experiment1_summary.json").relative_to(ROOT)),
        "runtime": {"python": platform.python_version(), "platform": platform.platform(), "pyarrow": pa.__version__},
        "git": {"commit": git_value("rev-parse", "HEAD"), "status_before": status_before},
        "limitations": ["This is retrieval-volume evidence, not detection-performance evaluation.", "Candidate volume is a workload-planning indicator only.", "Git metadata could not be read if the local macOS xcrun toolchain remains unavailable."],
    }
    write_json(output_dir / "experiment1_run_manifest.json", manifest)
    verification = verify(output_dir)
    write_json(output_dir / "experiment1_verification_report.json", verification)
    manifest["verification"] = verification
    manifest["git"]["status_after"] = git_value("status", "--short", "--untracked-files=all")
    write_json(output_dir / "experiment1_run_manifest.json", manifest)
    (output_dir / "README.md").write_text(
        "# Experiment 1 — 50k FineWeb Lexicon Lookup\n\n"
        "Applies the frozen Step I4.5 lexicon through the existing J1 matcher to every document in the frozen K2 evaluation population.\n\n"
        "Reproduce with `uv run python scripts/run_experiment1_50k_lexicon_lookup.py --output-dir "
        f"{output_dir.relative_to(ROOT)}`. Verify with `uv run python scripts/run_experiment1_50k_lexicon_lookup.py --verify --output-dir "
        f"{output_dir.relative_to(ROOT)}`.\n\n"
        "The candidate rule is exactly `lex_hits >= 2`; no downstream embedding, classifier, or aggregation stage is run. Candidate volume is a workload-planning indicator, not a performance threshold. See the summary, run manifest, and verification report for counts, provenance, and checksums.\n",
        encoding="utf-8",
    )
    return {"summary": summary, "verification": verification, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify(args.output_dir) if args.verify else run(args.output_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
