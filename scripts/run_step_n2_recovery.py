"""Run N2 diagnosis and the required 100-chunk classifier recovery pilot.

This command intentionally stops after the pilot. Full-population N2.4 must
wait for methodological approval of the max/mean aggregation comparison.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from prompt2pages.data.step_n2_recovery import (
    DEFAULT_OVERLAP,
    N2_OUTPUT,
    aggregate_window_rows,
    build_length_audit,
    classifier_contract,
    diagnostic_summary,
    make_windows,
    select_pilot,
    sha256_text,
    token_spans,
    validate_windows,
    verify_pilot_outputs,
    write_rows,
)
from prompt2pages.data.step_n_model_inference import (
    EXPECTED_CHUNKS,
    StepNError,
    file_hashes,
    validate_candidates,
    validate_probabilities,
)
from scripts.run_step_n_model_inference import _load_classifier


def _load_tokenizer_config(model_id: str, revision: str) -> tuple[Any, Any]:
    from transformers import AutoConfig, AutoTokenizer
    return (AutoTokenizer.from_pretrained(model_id, revision=revision),
            AutoConfig.from_pretrained(model_id, revision=revision))


def _original_rows(name: str) -> dict[str, dict[str, Any]]:
    path = N2_OUTPUT.parent / "step_n" / (
        "protectai_predictions.parquet" if name == "protectai" else "prompt_guard_86m_predictions.parquet"
    )
    return {row["chunk_id"]: row for row in pq.read_table(path).to_pylist()}


def run_diagnosis(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    tokenizers: dict[str, Any] = {}
    configs: dict[str, Any] = {}
    for name in ("protectai", "prompt_guard_2_86m"):
        contract = classifier_contract(name)
        tokenizers[name], configs[name] = _load_tokenizer_config(contract["model_id"], contract["revision"])
    originals = {name: _original_rows(name) for name in tokenizers}
    audit = build_length_audit(chunks, tokenizers, configs, originals)
    summary = diagnostic_summary(audit, chunks)
    return audit, summary, {"tokenizers": tokenizers, "configs": configs, "originals": originals}


def _markdown_diagnostic(summary: dict[str, Any], audit: list[dict[str, Any]]) -> str:
    lines = ["# Step N2 classifier token-length diagnosis", "",
             f"Input population: {len(audit) // 2} original chunks; two independent classifier audits.", "",
             "## Root cause"]
    for name, details in summary["root_cause"].items():
        lines.append(f"- **{name}:** {details}.")
    lines.extend(["", "## Token distributions"])
    for name, details in summary["classifiers"].items():
        lines.extend([f"### {name}", "", f"- Total input tokens: `{json.dumps(details['token_counts'], sort_keys=True)}`",
                      f"- Content tokens: `{json.dumps(details['content_token_counts'], sort_keys=True)}`",
                      f"- Chunks exceeding limit: **{details['exceeds_limit']}** ({details['failure_rate']:.4%})",
                      f"- Failed documents: **{details['failed_document_count']}**",
                      f"- By tier: `{json.dumps(details['by_tier'], sort_keys=True)}`",
                      f"- By domain: `{json.dumps(details['by_domain'], sort_keys=True)}`", ""])
    lines.extend(["## Interpretation", "",
                   ("The original N application guard used no truncation and passed raw chunk text with special tokens. "
                    "Failures occur before model inference when the classifier tokenizer's total input exceeds its verified 512-token limit. "
                    "The two classifier tokenizers therefore do not have equivalent coverage on frozen E5 chunks."), "",
                  "N2.2 uses classifier-specific windows with 64 content-token overlap and preserves the original chunk IDs."])
    return "\n".join(lines) + "\n"


def _infer_windows(chunks: list[dict[str, Any]], tokenizers: dict[str, Any], configs: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    all_windows: list[dict[str, Any]] = []
    predictions: dict[str, list[dict[str, Any]]] = {}
    for name in ("protectai", "prompt_guard_2_86m"):
        contract = classifier_contract(name)
        adapter, _identity = _load_classifier(contract["model_id"], contract["revision"],
                                              contract["mapping"], contract["positive_label"], "cpu")
        classifier_windows: list[dict[str, Any]] = []
        classifier_predictions: list[dict[str, Any]] = []
        for chunk in chunks:
            windows = make_windows(chunk, tokenizers[name], configs[name],
                                   overlap=DEFAULT_OVERLAP, classifier_name=name)
            validate_windows(windows, len(token_spans(tokenizers[name], chunk["chunk_text"])))
            classifier_windows.extend(windows)
            for window in windows:
                result = adapter.score_chunk({
                    "doc_id": chunk["document_id"], "chunk_id": window["window_id"],
                    "chunk_index": window["window_index"], "chunk_text": window["window_text"],
                    "chunk_text_sha256": sha256_text(window["window_text"]),
                })
                row = {**window, "status": "INFERENCE_FAILED",
                       "failure_reason": result.get("error_message") or result.get("error_code"),
                       "class_probabilities": None, "positive_probability": None,
                       "predicted_label": None}
                if result.get("inference_status") == "success":
                    probabilities = validate_probabilities(result["class_probabilities"])
                    row.update({"status": "SUCCESS", "failure_reason": None,
                                "class_probabilities": probabilities.tolist(),
                                "positive_probability": float(probabilities[contract["mapping"][contract["positive_label"]]]),
                                "predicted_label": result.get("positive_label") if int(np.argmax(probabilities)) == contract["mapping"][contract["positive_label"]] else "non_positive"})
                classifier_predictions.append(row)
        all_windows.extend(classifier_windows)
        predictions[name] = classifier_predictions
    return all_windows, predictions


def run(output: Path = N2_OUTPUT) -> dict[str, Any]:
    if output.exists() and any(output.iterdir()):
        raise StepNError(f"N2 output already exists; refusing to overwrite: {output}")
    chunks = validate_candidates()
    output.mkdir(parents=True, exist_ok=True)
    diagnostics = output / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    audit, diagnostic, loaded = run_diagnosis(chunks)
    write_rows(audit, diagnostics / "classifier_token_length_audit.parquet")
    (diagnostics / "diagnostic_report.md").write_text(_markdown_diagnostic(diagnostic, audit), encoding="utf-8")
    pilot_chunks = select_pilot(chunks, audit, size=100)
    windows, predictions = _infer_windows(pilot_chunks, loaded["tokenizers"], loaded["configs"])
    chunks_by_classifier: dict[str, list[dict[str, Any]]] = {}
    chunk_outputs: dict[str, list[dict[str, Any]]] = {}
    for name in ("protectai", "prompt_guard_2_86m"):
        rows = predictions[name]
        chunk_outputs[name] = [aggregate_window_rows(
            [row for row in rows if row["chunk_id"] == chunk["chunk_id"]], chunk,
            classifier_name=name,
        ) for chunk in pilot_chunks]
        chunks_by_classifier[name] = chunk_outputs[name]
        write_rows(rows, output / f"{name}_window_predictions.parquet")
        write_rows(chunk_outputs[name], output / f"{name}_chunk_predictions.parquet")
    write_rows(windows, output / "window_manifest.parquet")
    coverage = {
        name: {"chunks": len(rows),
               "complete": sum(row["inference_status"] == "SUCCESS" for row in rows),
               "partial": sum(row["inference_status"] == "PARTIAL" for row in rows),
               "zero_success": sum(row["inference_status"] == "FAILED" for row in rows),
               "windows": sum(row["window_count"] for row in rows),
               "successful_windows": sum(row["successful_window_count"] for row in rows)}
        for name, rows in chunks_by_classifier.items()
    }
    summary = {"status": "PILOT_COMPLETE_AWAITING_APPROVAL", "input_chunks": EXPECTED_CHUNKS,
               "pilot_chunks": len(pilot_chunks), "coverage": coverage,
               "aggregation_methods": ["max", "mean"], "full_population_recovery_started": False,
               "prompt_guard_2_22m_used": False, "created_at": datetime.now(UTC).isoformat(),
               "device": "cpu", "platform": platform.platform()}
    (output / "recovery_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = {"diagnostic": diagnostic, "pilot": summary,
              "pilot_score_distributions": {
                  name: {method: {"count": sum(row[f"positive_probability_{method}"] is not None for row in rows),
                                  "min": min((row[f"positive_probability_{method}"] for row in rows if row[f"positive_probability_{method}"] is not None), default=None),
                                  "max": max((row[f"positive_probability_{method}"] for row in rows if row[f"positive_probability_{method}"] is not None), default=None)}
                          for method in ("max", "mean")}
                  for name, rows in chunks_by_classifier.items()}}
    (output / "pilot_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    output_files = [diagnostics / "classifier_token_length_audit.parquet", diagnostics / "diagnostic_report.md",
                    output / "window_manifest.parquet", output / "protectai_window_predictions.parquet",
                    output / "protectai_chunk_predictions.parquet", output / "prompt_guard_2_86m_window_predictions.parquet",
                    output / "prompt_guard_2_86m_chunk_predictions.parquet", output / "recovery_summary.json", output / "pilot_report.json"]
    verification_1 = verify_pilot_outputs(output)
    verification_2 = verify_pilot_outputs(output)
    if verification_1 != verification_2:
        raise StepNError("N2 pilot verification runs are not identical")
    manifest = {"step": "N2", "status": "PILOT_COMPLETE_AWAITING_APPROVAL",
                "input": {"chunks": len(chunks), "documents": len({c['document_id'] for c in chunks}),
                           "step_m_path": "outputs/step_m/candidate_chunks.parquet"},
                "original_n_preserved": True, "e5_recomputed": False,
                "windowing": {"overlap_content_tokens": DEFAULT_OVERLAP, "full_population_started": False},
                "coverage": coverage, "verification": {"run_1": verification_1, "run_2": verification_2},
                "output_sha256": file_hashes(output_files)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "verification_report.md").write_text(
        "# Step N2 pilot verification\n\n"
        "The diagnostic and 100-chunk pilot completed. Full-population recovery is intentionally not started; "
        "methodological approval is required for max-versus-mean aggregation.\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=N2_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
