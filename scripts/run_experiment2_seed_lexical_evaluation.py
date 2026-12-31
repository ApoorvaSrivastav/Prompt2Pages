"""Run and verify Experiment 2 against the frozen 550-row Step E seed labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompt2pages.data.step_j1_lexical_filter import (
    EXPECTED_LEXICON_SHA256,
    filter_documents,
    load_frozen_lexicon,
)

LABELS = ROOT / "data/processed/seed_step_e/step_e_final_master_labels_550.csv"
CHUNKS = ROOT / "data/processed/seed_chunks/seed-chunks-c5-r1-20261224/chunks.parquet"
LEXICON_DIR = ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230"
J1_IMPL = ROOT / "src/prompt2pages/data/step_j1_lexical_filter.py"
J1_CONTRACT = ROOT / "docs/step_j1_lexical_filter_contract.md"
DEFAULT_OUTPUT = ROOT / "data/analysis/experiment2_seed_lexical_evaluation_v1_20261231"
EXPECTED_LABELS = {"teaches": 88, "discusses": 289, "unrelated": 173}
THRESHOLD = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def git_value(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def artifact(path: Path) -> dict[str, Any]:
    return {"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def load_inputs() -> tuple[pd.DataFrame, dict[str, Any]]:
    labels = pd.read_csv(LABELS, dtype={"chunk_id": "string"})
    chunks = pd.read_parquet(CHUNKS)
    if len(labels) != 550 or labels.chunk_id.duplicated().any():
        raise ValueError("Step E labels are not exactly 550 unique rows")
    if labels.human_final_label.value_counts().to_dict() != EXPECTED_LABELS:
        raise ValueError("Step E label counts differ from the frozen 88/289/173 counts")
    if chunks.chunk_id.duplicated().any():
        raise ValueError("C5 contains duplicate chunk IDs")
    joined = labels.merge(
        chunks[["chunk_id", "document_id", "source", "chunk_text"]],
        on="chunk_id",
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("_step_e", "_c5"),
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Step E contains a chunk ID missing from C5")
    if joined.chunk_text_c5.isna().any() or joined.chunk_text_c5.eq("").any():
        raise ValueError("C5 text is missing or empty for a labelled chunk")
    joined["annotation_id"] = "step-e:" + joined.chunk_id.astype(str)
    joined["parent_document_id"] = joined.document_id
    joined["source_text_sha256"] = joined.chunk_text_c5.map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    )
    joined = joined.drop(columns=["_merge"])
    provenance = {
        "step_e": artifact(LABELS),
        "step_c5": artifact(CHUNKS),
        "join": "one-to-one on chunk_id; J1 applied to C5 chunk_text_c5; no document aggregation",
        "step_e_text_column_retained_for_audit": "chunk_text_step_e",
        "authoritative_match_text": "chunk_text_c5",
    }
    return joined, provenance


def metric(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def summarize(results: list[dict[str, Any]], labels: pd.Series) -> dict[str, Any]:
    retrieved = [bool(row["stage1_pass"]) for row in results]
    positive = labels.isin(["teaches", "discusses"]).tolist()
    tp = sum(p and r for p, r in zip(positive, retrieved))
    fn = sum(p and not r for p, r in zip(positive, retrieved))
    fp = sum((not p) and r for p, r in zip(positive, retrieved))
    tn = sum((not p) and (not r) for p, r in zip(positive, retrieved))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": len(results),
        "positive_support": sum(positive),
        "negative_support": len(results) - sum(positive),
        "denominators": {
            "precision": "TP + FP",
            "recall": "TP + FN",
            "specificity": "TN + FP",
            "accuracy": "TP + TN + FP + FN (all valid processed rows)",
        },
        "precision": metric(tp, tp + fp),
        "recall": metric(tp, tp + fn),
        "f1": metric(2 * tp, 2 * tp + fp + fn),
        "specificity": metric(tn, tn + fp),
        "accuracy": metric(tp + tn, len(results)),
    }


def distributions(results: list[dict[str, Any]], labels: pd.Series) -> dict[str, Any]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label, result in zip(labels.tolist(), results):
        by_label[label].append(result)
    result: dict[str, Any] = {}
    for label in EXPECTED_LABELS:
        rows = by_label[label]
        hits = [int(row["lex_hits"]) for row in rows]
        scores = [float(row["lex_score"]) for row in rows]
        result[label] = {
            "count": len(rows),
            "retrieved_count": sum(bool(row["stage1_pass"]) for row in rows),
            "not_retrieved_count": sum(not bool(row["stage1_pass"]) for row in rows),
            "recall": metric(sum(bool(row["stage1_pass"]) for row in rows), len(rows))
            if label != "unrelated"
            else None,
            "false_positive_rate": metric(sum(bool(row["stage1_pass"]) for row in rows), len(rows))
            if label == "unrelated"
            else None,
            "lex_hits_distribution": dict(sorted(Counter(hits).items())),
            "lex_score_distribution": dict(sorted(Counter(scores).items())),
        }
    return result


def entry_diagnostics(results: list[dict[str, Any]], labels: pd.Series, lexicon: Any) -> dict[str, Any]:
    entry_terms = {entry.entry_id: entry.normalized_term for entry in lexicon.entries}
    counts: dict[str, dict[str, int]] = {
        entry_id: {label: 0 for label in EXPECTED_LABELS} for entry_id in entry_terms
    }
    combinations: Counter[str] = Counter()
    for label, row in zip(labels.tolist(), results):
        ids = tuple(row["matched_entry_ids"])
        combinations["|".join(ids) if ids else "<none>"] += 1
        for entry_id in ids:
            counts[entry_id][label] += 1
    return {
        "entries": [
            {
                "entry_id": entry_id,
                "normalized_term": entry_terms[entry_id],
                "entry_weight": 1.0,
                "match_count_by_human_label": counts[entry_id],
                "total_match_count": sum(counts[entry_id].values()),
            }
            for entry_id in sorted(entry_terms)
        ],
        "matched_entry_combinations": dict(sorted(combinations.items())),
        "hit_and_score_distributions_by_human_label": distributions(results, labels),
    }


def provenance_audit(provenance: dict[str, Any]) -> dict[str, Any]:
    paths = [
        ROOT / "data/lexicon/i1_1_unrelated_r1_20261229/manifest.json",
        ROOT / "data/lexicon/i1_1_unrelated_r1_20261229/unrelated_processed_records.parquet",
        ROOT / "data/lexicon/i2_contrast_c_related_vs_unrelated_v1.parquet",
        ROOT / "data/lexicon/i2_contrast_c_manifest_v1.json",
        ROOT / "reports/step_i_contrast_c_input_reconciliation.md",
        ROOT / "reports/step_i_contrast_c_audit.md",
        ROOT / "data/lexicon/i3_revised_manifest_v1.json",
        ROOT / "data/analysis/step_i4_sampling_execution_v1_20261230/Step_I4_Final_Annotation_and_AI_Review.xlsx",
        ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230/lexicon_review_decisions_v1.parquet",
        ROOT / "data/lexicon/step_i4_5_lexicon_v1_20261230/lexicon_v1.parquet",
    ]
    artifacts = [artifact(path) for path in paths if path.is_file()]
    table = [
        {
            "seed_artifact": "Step E final master labels + C5 canonical chunk text",
            "lexicon_development_artifact": "I1.1 unrelated records and I2.1 Contrast C",
            "direct_overlap": True,
            "seed_examples_influenced_lexicon_development": True,
            "evidence": "I2.1 audit records 377 related and 173 unrelated labelled chunks; Contrast C was rebuilt from the same Step E IDs joined to C5.",
            "unresolved_provenance_questions": ["The historical I1/Step E text for one related chunk differs from canonical C5 by U+0010/U+0011; C used canonical C5 text."],
        },
        {
            "seed_artifact": "Step E final master labels",
            "lexicon_development_artifact": "I4 human review workbook and review decisions",
            "direct_overlap": True,
            "seed_examples_influenced_lexicon_development": True,
            "evidence": "I4 reviewed candidate contexts derived from the Step E-related/unrelated lexical population; the I4 freeze report documents the 48 reviewed identities and six operational entries.",
            "unresolved_provenance_questions": [],
        },
        {
            "seed_artifact": "Step E final master labels",
            "lexicon_development_artifact": "J1 implementation and frozen contract",
            "direct_overlap": False,
            "seed_examples_influenced_lexicon_development": False,
            "evidence": "J1 is the frozen matcher adapter; it consumes the I4 lexicon and does not fit or tune terms from inputs.",
            "unresolved_provenance_questions": [],
        },
    ]
    return {
        "classification": "DEVELOPMENT_SET / DEVELOPMENT_CONTAMINATED",
        "independence": False,
        "status": "PROVENANCE_ESTABLISHED_WITH_CONTAMINATION",
        "seed_artifacts": [provenance["step_e"], provenance["step_c5"]],
        "development_artifacts": artifacts,
        "provenance_table": table,
        "notes": [
            "All 550 examples were retained; no overlap was removed and no threshold or lexicon change was made.",
            "The evaluation is retrospective and measures retrieval on the labelled seed chunks used during Contrast C/I4 development.",
        ],
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def run(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    before_status = git_value("status", "--short", "--untracked-files=all")
    rows, input_provenance = load_inputs()
    lexicon = load_frozen_lexicon(
        LEXICON_DIR / "lexicon_v1.parquet",
        LEXICON_DIR / "lexicon_manifest_v1.json",
        metadata_path=LEXICON_DIR / "lexicon_metadata_v1.json",
    )
    documents = [{"doc_id": row.chunk_id, "text": row.chunk_text_c5} for row in rows.itertuples()]
    results = filter_documents(documents, lexicon)
    if len(results) != len(rows):
        raise ValueError("J1 did not emit one result per input chunk")
    output_rows = []
    for row, result in zip(rows.itertuples(), results):
        output_rows.append({
            "annotation_id": row.annotation_id,
            "chunk_id": row.chunk_id,
            "parent_document_id": row.parent_document_id,
            "source": row.source,
            "source_batch": row.source_batch,
            "source_row": int(row.source_row),
            "dataset_split": row.dataset_split,
            "human_final_label": row.human_final_label,
            "chunk_text_sha256": row.source_text_sha256,
            "status": result["status"],
            "lexicon_version": result["lexicon_version"],
            "lexicon_sha256": result["lexicon_sha256"],
            "normalization_version": result["normalization_version"],
            "matched_entry_ids": result["matched_entry_ids"],
            "lex_hits": result["lex_hits"],
            "lex_score": result["lex_score"],
            "stage1_pass": result["stage1_pass"],
            "error_code": result["error_code"],
            "error_message": result["error_message"],
        })
    result_path = output_dir / "experiment2_seed_lexical_results.parquet"
    pd.DataFrame(output_rows).to_parquet(result_path, index=False)
    primary = summarize(results, rows.human_final_label)
    breakdown = distributions(results, rows.human_final_label)
    diagnostics = entry_diagnostics(results, rows.human_final_label, lexicon)
    provenance_report = provenance_audit(input_provenance)
    write_json(output_dir / "experiment2_confusion_matrix.json", {k: primary[k] for k in ["tp", "fp", "tn", "fn"]} | {"valid_processed_population": len(results)})
    write_json(output_dir / "experiment2_metrics.json", primary)
    write_json(output_dir / "experiment2_three_class_breakdown.json", breakdown)
    write_json(output_dir / "experiment2_entry_diagnostics.json", diagnostics)
    write_json(output_dir / "experiment2_provenance_audit.json", provenance_report)
    manifest = {
        "experiment": "Experiment 2",
        "version": "experiment2-seed-lexical-evaluation-v1",
        "status": "PASS_WITH_LIMITATIONS",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "input_provenance": input_provenance,
        "lexicon": {"path": rel(LEXICON_DIR / "lexicon_v1.parquet"), "sha256": lexicon.sha256, "expected_sha256": EXPECTED_LEXICON_SHA256, "version": lexicon.lexicon_version, "entry_count": lexicon.entry_count, "manifest": artifact(LEXICON_DIR / "lexicon_manifest_v1.json"), "metadata": artifact(LEXICON_DIR / "lexicon_metadata_v1.json")},
        "j1_provenance": {"implementation": artifact(J1_IMPL), "contract": artifact(J1_CONTRACT), "matcher": "frozen score_document/filter_documents", "threshold": "lex_hits >= 2", "normalization": "J1 frozen normalizer; no additional normalization"},
        "unit_of_analysis": "annotated chunks; direct C5 chunk_text matching; no document aggregation or reconstruction",
        "labels": EXPECTED_LABELS,
        "configuration": {"positive_labels": ["teaches", "discusses"], "negative_label": "unrelated", "threshold": 2, "entry_weights": "all exactly 1.0", "repeated_entry": "count once per chunk", "distinct_entries": "count independently", "failure_policy": "explicit failure row"},
        "summary": {"rows": len(output_rows), "successful": sum(row["status"] == "success" for row in output_rows), "failed": sum(row["status"] != "success" for row in output_rows), "primary": primary},
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "git": {"commit": git_value("rev-parse", "HEAD"), "status_before": before_status},
        "outputs": {},
    }
    output_names = ["experiment2_seed_lexical_results.parquet", "experiment2_confusion_matrix.json", "experiment2_metrics.json", "experiment2_three_class_breakdown.json", "experiment2_entry_diagnostics.json", "experiment2_provenance_audit.json"]
    manifest["outputs"] = {name: {"path": str(output_dir.relative_to(ROOT) / name), "sha256": sha256_file(output_dir / name)} for name in output_names}
    write_json(output_dir / "experiment2_run_manifest.json", manifest)
    verification = verify(output_dir)
    write_json(output_dir / "experiment2_verification_report.json", verification)
    (output_dir / "README.md").write_text(
        "# Experiment 2 — Frozen lexicon evaluation on 550 human-labelled seed chunks\n\n"
        "Applied the frozen Step I4/J1 six-entry lexicon directly to the canonical Step C5 text for all 550 Step E-labelled chunks. The primary binary target is `teaches + discusses` versus `unrelated`; lexical positive is exactly `lex_hits >= 2`.\n\n"
        f"- Rows: {len(output_rows)}; labels: teaches={EXPECTED_LABELS['teaches']}, discusses={EXPECTED_LABELS['discusses']}, unrelated={EXPECTED_LABELS['unrelated']}.\n"
        f"- Confusion matrix: TP={primary['tp']}, FP={primary['fp']}, TN={primary['tn']}, FN={primary['fn']}.\n"
        f"- Precision={primary['precision']}, recall={primary['recall']}, F1={primary['f1']}, specificity={primary['specificity']}, accuracy={primary['accuracy']}.\n"
        "- Provenance: development-set/development-contaminated, not independent. The same 550 labelled chunks contributed to Contrast C/I1.1 and subsequent I4 review.\n\n"
        "No lexicon, threshold, Step C–J artifact, K2 artifact, or L1 output was modified. This retrospective result does not estimate independent FineWeb population performance. See the JSON artifacts for full provenance, diagnostics, checks, and checksums.\n\n"
        "Reproduce: `./.venv/bin/python scripts/run_experiment2_seed_lexical_evaluation.py --output-dir data/analysis/experiment2_seed_lexical_evaluation_v1_20261231`. Verify twice with `--verify`.\n",
        encoding="utf-8",
    )
    manifest["outputs"]["experiment2_verification_report.json"] = {"path": str(output_dir.relative_to(ROOT) / "experiment2_verification_report.json"), "sha256": sha256_file(output_dir / "experiment2_verification_report.json")}
    manifest["outputs"]["README.md"] = {"path": str(output_dir.relative_to(ROOT) / "README.md"), "sha256": sha256_file(output_dir / "README.md")}
    write_json(output_dir / "experiment2_run_manifest.json", manifest)
    verification = verify(output_dir)
    write_json(output_dir / "experiment2_verification_report.json", verification)
    return verification


def verify(output_dir: Path) -> dict[str, Any]:
    result_path = output_dir / "experiment2_seed_lexical_results.parquet"
    frame = pd.read_parquet(result_path)
    labels, _ = load_inputs()
    lexicon = load_frozen_lexicon(LEXICON_DIR / "lexicon_v1.parquet", LEXICON_DIR / "lexicon_manifest_v1.json", metadata_path=LEXICON_DIR / "lexicon_metadata_v1.json")
    recomputed = filter_documents([{"doc_id": row.chunk_id, "text": row.chunk_text_c5} for row in labels.itertuples()], lexicon)
    checks = {
        "exactly_550_examples": len(frame) == 550,
        "label_counts_88_289_173": frame.human_final_label.value_counts().to_dict() == EXPECTED_LABELS,
        "unique_chunk_ids": frame.chunk_id.nunique() == 550,
        "no_missing_chunk_ids": set(frame.chunk_id) == set(labels.chunk_id),
        "text_hashes_match_c5": frame.chunk_text_sha256.tolist() == labels.source_text_sha256.tolist(),
        "all_rows_processed": bool(frame.status.eq("success").all()),
        "j1_recompute_matches": all(list(frame.loc[i, "matched_entry_ids"]) == value["matched_entry_ids"] and float(frame.loc[i, "lex_score"]) == value["lex_score"] and int(frame.loc[i, "lex_hits"]) == value["lex_hits"] for i, value in enumerate(recomputed)),
        "score_equals_sum_of_entry_weights": bool((frame.lex_score == frame.lex_hits.astype(float)).all()),
        "binary_decision_matches_threshold": bool((frame.stage1_pass == (frame.lex_hits >= THRESHOLD)).all()),
        "confusion_matrix_sums_to_population": sum(summarize(recomputed, labels.human_final_label)[key] for key in ["tp", "fp", "tn", "fn"]) == 550,
        "metrics_recompute_from_raw_counts": summarize(recomputed, labels.human_final_label) == json.loads((output_dir / "experiment2_metrics.json").read_text(encoding="utf-8")),
        "output_checksums_match_manifest": True,
    }
    manifest_path = output_dir / "experiment2_run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks["output_checksums_match_manifest"] = all(sha256_file(output_dir / Path(info["path"]).name) == info["sha256"] for info in manifest.get("outputs", {}).values() if Path(info["path"]).name != manifest_path.name)
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "checked_rows": len(frame), "recomputed_primary": summarize(recomputed, labels.human_final_label)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    value = verify(output_dir) if args.verify else run(output_dir)
    print(json.dumps(value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
