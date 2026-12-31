"""Execute and independently verify the additive Step L1 1k lexical pilot."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompt2pages.data.step_j1_lexical_filter import load_frozen_lexicon, score_document
from prompt2pages.data.step_l1_lexical_filter import (
    L1_VERSION,
    load_validated_input,
    make_audit_sample,
    process_documents,
    sha256_file,
    summarize,
    write_json,
    write_records,
)

K2_MANIFEST = ROOT / "data/processed/step_k2_population_freeze_v1_20261231/k2_freeze_manifest.json"
K2_INPUT = ROOT / "data/processed/step_k2_population_freeze_v1_20261231/pilot_1k.parquet"
A3_INPUT = ROOT / "data/processed/fineweb-eval-50k-a3-20261222T165502Z/documents.parquet"
LEXICON_DIR = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"
DEFAULT_OUTPUT = ROOT / "data/processed/step_l1_lexical_filter_v1_20261231"


def git_value(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(output_dir: Path = DEFAULT_OUTPUT) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty L1 output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    before_status = git_value("status", "--short", "--untracked-files=all")
    k2_manifest = json.loads(K2_MANIFEST.read_text(encoding="utf-8"))
    if k2_manifest["pilots"]["pilot_1k"]["count"] != 1000:
        raise ValueError("K2 manifest does not freeze a 1k pilot")
    if sha256_file(K2_INPUT) != k2_manifest["pilots"]["pilot_1k"]["sha256"]:
        raise ValueError("K2 pilot checksum does not match its freeze manifest")
    documents = load_validated_input(K2_INPUT, A3_INPUT)
    lexicon = load_frozen_lexicon(
        LEXICON_DIR / "lexicon_v1.parquet",
        LEXICON_DIR / "lexicon_manifest_v1.json",
        metadata_path=LEXICON_DIR / "lexicon_metadata_v1.json",
    )
    results = process_documents(documents, lexicon)
    pass_rows = [row for row in results if row["status"] == "success" and row["stage1_pass"]]
    reject_rows = [row for row in results if row["status"] == "success" and not row["stage1_pass"]]
    failure_rows = [row for row in results if row["status"] != "success"]
    paths = {name: output_dir / name for name in ("l1_results.parquet", "l1_pass.parquet", "l1_reject.parquet", "l1_failures.parquet", "l1_reject_audit_sample.parquet")}
    hashes = {name: write_records(path, rows) for name, path, rows in (("l1_results.parquet", paths["l1_results.parquet"], results), ("l1_pass.parquet", paths["l1_pass.parquet"], pass_rows), ("l1_reject.parquet", paths["l1_reject.parquet"], reject_rows), ("l1_failures.parquet", paths["l1_failures.parquet"], failure_rows), ("l1_reject_audit_sample.parquet", paths["l1_reject_audit_sample.parquet"], make_audit_sample(results)))}
    relative = {name: str(path.relative_to(ROOT)) for name, path in paths.items()}
    summary = summarize(results)
    manifest = {
        "schema_version": L1_VERSION,
        "status": "PASS" if not failure_rows else "PASS_WITH_LIMITATIONS",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "input": {"k2_manifest": str(K2_MANIFEST.relative_to(ROOT)), "k2_manifest_sha256": sha256_file(K2_MANIFEST), "path": str(K2_INPUT.relative_to(ROOT)), "sha256": sha256_file(K2_INPUT), "row_count": len(documents), "source_text_path": str(A3_INPUT.relative_to(ROOT)), "source_text_sha256": sha256_file(A3_INPUT)},
        "lexicon": {"path": str((LEXICON_DIR / "lexicon_v1.parquet").relative_to(ROOT)), "sha256": lexicon.sha256, "version": lexicon.lexicon_version, "entry_count": lexicon.entry_count},
        "j1_provenance": {"implementation": "src/prompt2pages/data/step_j1_lexical_filter.py", "contract": "docs/step_j1_lexical_filter_contract.md", "contract_sha256": sha256_file(ROOT / "docs/step_j1_lexical_filter_contract.md"), "matching_semantics": "frozen J1 score_document; distinct entries, repeated entry once, overlaps independent", "threshold": "lex_hits >= 2"},
        "summary": {**summary, "audit_sample_count": min(200, summary["reject_count"])},
        "outputs": {name: {"path": relative[name], "row_count": len(rows), "sha256": hashes[name]} for name, rows in (("l1_results.parquet", results), ("l1_pass.parquet", pass_rows), ("l1_reject.parquet", reject_rows), ("l1_failures.parquet", failure_rows), ("l1_reject_audit_sample.parquet", make_audit_sample(results)))},
        "audit_sample": {"namespace": "prompt2pages:l1:rejected-audit:v1", "algorithm": "sort successful rejects by SHA-256(namespace + NUL + document_id), document_id; take prefix", "max_size": 200},
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "git": {"commit": git_value("rev-parse", "HEAD"), "status_before": before_status, "status_after": git_value("status", "--short", "--untracked-files=all")},
        "limitations": ["This is a diagnostic 1k pilot, not a performance evaluation.", "Rejected documents are not equivalent to unrelated human labels.", "The audit sample is deterministic but not an unbiased recall estimate."],
    }
    manifest_path = output_dir / "l1_run_manifest.json"
    write_json(manifest_path, manifest)
    report = verify(output_dir)
    write_json(output_dir / "l1_verification_report.json", report)
    (output_dir / "README.md").write_text(
        "# Step L1 lexical filtering\n\n"
        "Applied the frozen J1 lexical filter to the frozen K2 1k pilot.\n\n"
        f"- Input: 1,000 documents; {summary['success_count']} successfully processed; "
        f"{summary['pass_count']} Stage-1 pass, {summary['reject_count']} reject, "
        f"{summary['failure_count']} failures.\n"
        f"- Lexical hits: {summary['lex_hits_distribution']}; scores: {summary['lex_score_distribution']}.\n"
        "- Audit sample: up to 200 successful rejects, selected by the frozen deterministic hash namespace.\n"
        "- Rejections are eligibility outcomes only, not human taxonomy labels or performance estimates.\n\n"
        "See `l1_run_manifest.json` for provenance and checksums and `l1_verification_report.json` for independent assertions.\n\n"
        "Reproduce with `uv run python scripts/run_step_l1_lexical_filter.py`; verify with `uv run python scripts/run_step_l1_lexical_filter.py --verify`.\n",
        encoding="utf-8",
    )
    return {"manifest": manifest, "verification": report, "output_dir": output_dir}


def verify(output_dir: Path = DEFAULT_OUTPUT) -> dict:
    manifest = json.loads((output_dir / "l1_run_manifest.json").read_text(encoding="utf-8"))
    frames = {name: pq.read_table(output_dir / Path(info["path"]).name).to_pylist() for name, info in manifest["outputs"].items()}
    results = frames["l1_results.parquet"]
    passed = frames["l1_pass.parquet"]
    rejected = frames["l1_reject.parquet"]
    failures = frames["l1_failures.parquet"]
    ids = [row["document_id"] for row in results]
    successful = [row for row in results if row["status"] == "success"]
    checks = {
        "input_count_is_1000": len(results) == 1000,
        "unique_document_ids": len(ids) == len(set(ids)),
        "population_accounting": len(results) == len(passed) + len(rejected) + len(failures),
        "pass_reject_success_only": all(row["status"] == "success" for row in passed + rejected),
        "pass_reject_disjoint": not ({row["document_id"] for row in passed} & {row["document_id"] for row in rejected}),
        "partition_matches_threshold": all(row["stage1_pass"] is (row["lex_hits"] >= 2) for row in successful),
        "score_matches_hits": all(row["lex_score"] == float(row["lex_hits"]) == float(len(row["matched_entry_ids"])) for row in successful),
        "output_checksums": all(sha256_file(output_dir / Path(info["path"]).name) == info["sha256"] for name, info in manifest["outputs"].items()),
    }
    lexicon = load_frozen_lexicon(LEXICON_DIR / "lexicon_v1.parquet", LEXICON_DIR / "lexicon_manifest_v1.json", metadata_path=LEXICON_DIR / "lexicon_metadata_v1.json")
    source_rows = pq.read_table(A3_INPUT, columns=["document_id", "text"]).to_pylist()
    source_by_id = {item["document_id"]: item["text"] for item in source_rows}
    recomputed = [
        score_document(row["document_id"], source_by_id[row["document_id"]], lexicon)
        for row in results
    ]
    checks["independent_j1_recompute"] = all(
        actual["status"] == expected["status"] and actual["matched_entry_ids"] == expected["matched_entry_ids"] and actual["lex_score"] == expected["lex_score"]
        for actual, expected in zip(results, recomputed)
    )
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "summary": summarize(results)}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify(args.output_dir) if args.verify else run(args.output_dir)["verification"]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
