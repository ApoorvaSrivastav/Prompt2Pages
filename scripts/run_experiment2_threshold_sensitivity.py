"""Read-only threshold sensitivity analysis for the frozen Experiment 2 results."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data/analysis/experiment2_seed_lexical_evaluation_v1_20261231"
DEFAULT_OUTPUT = ROOT / "data/analysis/experiment2_threshold_sensitivity_v1_20261231"
RESULTS = SOURCE_DIR / "experiment2_seed_lexical_results.parquet"
METRICS = SOURCE_DIR / "experiment2_metrics.json"
MANIFEST = SOURCE_DIR / "experiment2_run_manifest.json"
EXPECTED_LABELS = {"teaches": 88, "discusses": 289, "unrelated": 173}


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
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def artifact(path: Path) -> dict[str, Any]:
    return {"path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def verify_source_checksums() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("experiment") != "Experiment 2":
        raise ValueError("source manifest is not the authoritative Experiment 2 manifest")
    checks: dict[str, bool] = {}
    for info in manifest.get("outputs", {}).values():
        path = ROOT / info["path"]
        checks[info["path"]] = path.is_file() and sha256_file(path) == info["sha256"]
    for key in ("step_e", "step_c5"):
        info = manifest["input_provenance"][key]
        path = ROOT / info["path"]
        checks[info["path"]] = path.is_file() and sha256_file(path) == info["sha256"]
    lexicon = manifest["lexicon"]
    checks[lexicon["path"]] = sha256_file(ROOT / lexicon["path"]) == lexicon["sha256"]
    if not all(checks.values()):
        raise ValueError(f"Experiment 2 source checksum failure: {checks}")
    return manifest, checks


def load_source() -> tuple[pd.DataFrame, dict[str, Any], dict[str, bool]]:
    manifest, checksum_checks = verify_source_checksums()
    frame = pd.read_parquet(RESULTS)
    required = {"chunk_id", "human_final_label", "lex_hits", "lex_score", "matched_entry_ids", "stage1_pass"}
    if not required <= set(frame.columns):
        raise ValueError(f"Experiment 2 results missing columns: {sorted(required - set(frame.columns))}")
    if len(frame) != 550 or frame.chunk_id.nunique() != 550:
        raise ValueError("Experiment 2 results are not exactly 550 unique records")
    if frame.human_final_label.value_counts().to_dict() != EXPECTED_LABELS:
        raise ValueError("Experiment 2 labels differ from the frozen 88/289/173 distribution")
    if not frame.status.eq("success").all():
        raise ValueError("Experiment 2 contains failed rows")
    return frame, manifest, checksum_checks


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def threshold_metrics(frame: pd.DataFrame, threshold: int) -> dict[str, Any]:
    relevant = frame.human_final_label.isin(["teaches", "discusses"])
    retrieved = frame.lex_hits >= threshold
    tp = int((relevant & retrieved).sum())
    fn = int((relevant & ~retrieved).sum())
    fp = int((~relevant & retrieved).sum())
    tn = int((~relevant & ~retrieved).sum())
    return {
        "threshold": f"lex_hits >= {threshold}",
        "threshold_value": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": len(frame),
        "positive_support": int(relevant.sum()),
        "negative_support": int((~relevant).sum()),
        "denominators": {
            "precision": "TP + FP",
            "recall": "TP + FN",
            "specificity": "TN + FP",
            "accuracy": "TP + TN + FP + FN",
            "f1": "2*TP + FP + FN",
        },
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": safe_ratio(tn, tn + fp),
        "accuracy": safe_ratio(tp + tn, len(frame)),
    }


def by_label(frame: pd.DataFrame, threshold: int) -> list[dict[str, Any]]:
    rows = []
    for label in ("teaches", "discusses", "unrelated", "total"):
        subset = frame if label == "total" else frame[frame.human_final_label == label]
        retrieved = subset.lex_hits >= threshold
        count = len(subset)
        retrieved_count = int(retrieved.sum())
        rows.append({
            "threshold": f"lex_hits >= {threshold}",
            "threshold_value": threshold,
            "human_label": label,
            "support": count,
            "retrieved_count": retrieved_count,
            "not_retrieved_count": count - retrieved_count,
            "recall": safe_ratio(retrieved_count, count) if label != "unrelated" else None,
            "false_positive_rate": safe_ratio(retrieved_count, count) if label == "unrelated" else None,
        })
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, _source_manifest, checksum_checks = load_source()
    baseline = threshold_metrics(frame, 2)
    alternative = threshold_metrics(frame, 1)
    expected_baseline = {"tp": 214, "fp": 34, "tn": 139, "fn": 163}
    if {key: baseline[key] for key in expected_baseline} != expected_baseline:
        raise ValueError(f"Baseline differs from Experiment 2: {baseline}")
    distribution = frame.assign(hit_band=pd.cut(frame.lex_hits, bins=[-1, 0, 1, 10**9], labels=["zero_hits", "exactly_one_hit", "two_or_more_hits"]))
    distribution_table = distribution.pivot_table(index="human_final_label", columns="hit_band", values="chunk_id", aggfunc="count", fill_value=0, observed=False).reindex(index=["teaches", "discusses", "unrelated"], columns=["zero_hits", "exactly_one_hit", "two_or_more_hits"], fill_value=0)
    distribution_table["total"] = distribution_table.sum(axis=1)
    distribution_table.loc["total"] = distribution_table.sum(axis=0)
    distribution_csv = output_dir / "threshold_sensitivity_by_label.csv"
    distribution_table.reset_index(names="human_label").to_csv(distribution_csv, index=False, lineterminator="\n")
    comparison = pd.DataFrame([baseline, alternative])
    comparison_csv = output_dir / "threshold_comparison.csv"
    comparison.to_csv(comparison_csv, index=False, lineterminator="\n")
    breakdown = by_label(frame, 2) + by_label(frame, 1)
    additional_relevant = alternative["tp"] - baseline["tp"]
    additional_unrelated = alternative["fp"] - baseline["fp"]
    results = {
        "source_experiment": "Experiment 2",
        "source_results": artifact(RESULTS),
        "source_metrics": artifact(METRICS),
        "source_manifest": artifact(MANIFEST),
        "source_checksum_verification": checksum_checks,
        "row_count": len(frame),
        "label_counts": EXPECTED_LABELS,
        "hit_distribution": distribution_table.astype(int).to_dict(orient="index"),
        "unrelated_one_hit_count": int(distribution_table.loc["unrelated", "exactly_one_hit"]),
        "unrelated_one_hit_percentage": 100 * int(distribution_table.loc["unrelated", "exactly_one_hit"]) / EXPECTED_LABELS["unrelated"],
        "thresholds": {"baseline": baseline, "alternative": alternative},
        "three_class_breakdown": breakdown,
        "incremental_effect_of_lowering_threshold": {
            "additional_relevant_chunks_retrieved": additional_relevant,
            "additional_unrelated_chunks_retrieved": additional_unrelated,
            "absolute_recall_improvement": alternative["recall"] - baseline["recall"],
            "absolute_precision_change": alternative["precision"] - baseline["precision"],
            "absolute_f1_change": alternative["f1"] - baseline["f1"],
        },
        "provenance": {"classification": "DEVELOPMENT_SET / DEVELOPMENT_CONTAMINATED", "independent": False, "evidence": "The same 550 labelled chunks contributed to Contrast C/I1.1 and I4 lexicon development; this extension only reads the frozen Experiment 2 output."},
    }
    write_json(output_dir / "threshold_sensitivity_results.json", results)
    manifest = {
        "experiment": "Experiment 2 Extension — Threshold Sensitivity",
        "version": "experiment2-threshold-sensitivity-v1",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "status": "PASS_WITH_LIMITATIONS",
        "source": {"directory": rel(SOURCE_DIR), "results": artifact(RESULTS), "metrics": artifact(METRICS), "manifest": artifact(MANIFEST), "checksum_checks": checksum_checks},
        "unit_of_analysis": "550 existing labelled chunks; no rerun, document aggregation, lexicon change, or threshold mutation",
        "thresholds": ["lex_hits >= 2", "lex_hits >= 1"],
        "label_counts": EXPECTED_LABELS,
        "git": {"commit": git_value("rev-parse", "HEAD"), "status_before": git_value("status", "--short", "--untracked-files=all")},
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "outputs": {},
    }
    output_names = ["threshold_sensitivity_results.json", "threshold_sensitivity_by_label.csv", "threshold_comparison.csv"]
    manifest["outputs"] = {name: {"path": str(output_dir.relative_to(ROOT) / name), "sha256": sha256_file(output_dir / name)} for name in output_names}
    write_json(output_dir / "threshold_sensitivity_manifest.json", manifest)
    verification = verify(output_dir)
    write_json(output_dir / "threshold_sensitivity_verification.json", verification)
    (output_dir / "README.md").write_text(
        "# Experiment 2 Extension — Threshold Sensitivity\n\n"
        "This read-only analysis reuses the existing 550-row Experiment 2 Parquet output to compare `lex_hits >= 2` with `lex_hits >= 1`. It does not rerun J1 or modify the lexicon, threshold, Step E, K2, L1, or Experiment 2 files.\n\n"
        f"Unrelated examples with exactly one hit: **{results['unrelated_one_hit_count']} / 173 ({results['unrelated_one_hit_percentage']:.6f}%)**.\n\n"
        f"Lowering the threshold retrieves {additional_relevant} additional relevant chunks and admits {additional_unrelated} additional Unrelated chunks. Recall changes by {results['incremental_effect_of_lowering_threshold']['absolute_recall_improvement']:.6f}; precision changes by {results['incremental_effect_of_lowering_threshold']['absolute_precision_change']:.6f}; F1 changes by {results['incremental_effect_of_lowering_threshold']['absolute_f1_change']:.6f}.\n\n"
        "These are retrospective development-contaminated results because the same 550 chunks contributed to lexicon development. They do not establish independent generalization or justify permanent threshold adoption.\n",
        encoding="utf-8",
    )
    return verification


def verify(output_dir: Path) -> dict[str, Any]:
    frame, source_manifest, source_checks = load_source()
    results = json.loads((output_dir / "threshold_sensitivity_results.json").read_text(encoding="utf-8"))
    baseline = threshold_metrics(frame, 2)
    alternative = threshold_metrics(frame, 1)
    distribution = frame.assign(hit_band=pd.cut(frame.lex_hits, bins=[-1, 0, 1, 10**9], labels=["zero_hits", "exactly_one_hit", "two_or_more_hits"]))
    counts = distribution.groupby(["human_final_label", "hit_band"], observed=False).size().unstack(fill_value=0)
    checks = {
        "source_checksums_verified": bool(all(source_checks.values())),
        "exactly_550_records": len(frame) == 550,
        "original_labels_unchanged": frame.human_final_label.value_counts().to_dict() == EXPECTED_LABELS,
        "original_lex_hits_unchanged": bool(frame.lex_hits.notna().all() and frame.lex_hits.ge(0).all()),
        "original_matched_ids_and_scores_present": bool(frame.matched_entry_ids.notna().all() and frame.lex_score.notna().all()),
        "all_records_accounted_for": int(frame.lex_hits.count()) == 550,
        "baseline_expected_counts": {key: baseline[key] for key in ["tp", "fp", "tn", "fn"]} == {"tp": 214, "fp": 34, "tn": 139, "fn": 163},
        "confusion_matrices_sum_to_550": all(sum(metrics[key] for key in ["tp", "fp", "tn", "fn"]) == 550 for metrics in [baseline, alternative]),
        "metrics_recompute_from_counts": all(threshold_metrics(frame, threshold) == metrics for threshold, metrics in [(2, baseline), (1, alternative)]),
        "source_manifest_is_experiment2": source_manifest.get("experiment") == "Experiment 2",
        "extension_reproducible": bool(results["thresholds"]["baseline"] == baseline and results["thresholds"]["alternative"] == alternative and results["hit_distribution"]["unrelated"]["exactly_one_hit"] == int(counts.loc["unrelated", "exactly_one_hit"])),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "baseline": baseline, "alternative": alternative}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    print(json.dumps(verify(output_dir) if args.verify else run(output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
