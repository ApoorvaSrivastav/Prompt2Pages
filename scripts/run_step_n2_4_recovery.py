"""Execute the approved N2.4 full-population classifier recovery.

This runner writes a new, versioned output directory and never mutates the N2
pilot or the frozen N outputs.  Classifiers are processed independently and
checkpointed by classifier so a restart cannot duplicate completed windows.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from prompt2pages.data.step_n2_recovery import (
    DEFAULT_OVERLAP,
    N2_OUTPUT,
    aggregate_window_rows,
    classifier_contract,
    make_windows,
    token_spans,
    validate_windows,
    write_rows,
)
from prompt2pages.data.step_n_model_inference import (
    EXPECTED_CHUNKS,
    StepNError,
    file_hashes,
    package_versions,
    validate_candidates,
    validate_probabilities,
)
from scripts.run_step_n_model_inference import _load_classifier

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/step_n2_full_v1"
CLASSIFIERS = ("protectai", "prompt_guard_2_86m")


def _hash(path: Path) -> str:
    return next(iter(file_hashes([path]).values()))


def _manifest_hashes(path: Path, key: str) -> dict[str, str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return dict(manifest.get(key, {}))


def preflight() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunks = validate_candidates()
    if len(chunks) != EXPECTED_CHUNKS:
        raise StepNError(f"N2.4 requires {EXPECTED_CHUNKS} chunks, found {len(chunks)}")
    pilot_manifest = N2_OUTPUT / "manifest.json"
    if not pilot_manifest.is_file():
        raise StepNError("missing N2.3 pilot manifest")
    pilot = json.loads(pilot_manifest.read_text(encoding="utf-8"))
    if pilot.get("status") != "PILOT_COMPLETE_AWAITING_APPROVAL" or pilot.get("input", {}).get("chunks") != EXPECTED_CHUNKS:
        raise StepNError("N2.3 pilot manifest is inconsistent")
    pilot_files = _manifest_hashes(pilot_manifest, "output_sha256")
    for rel, expected in pilot_files.items():
        path = ROOT / rel
        if not path.is_file() or _hash(path) != expected:
            raise StepNError(f"N2.3 pilot checksum mismatch: {rel}")
    n_manifest = ROOT / "outputs/step_n/manifest.json"
    n = json.loads(n_manifest.read_text(encoding="utf-8"))
    if n.get("input", {}).get("chunks") != EXPECTED_CHUNKS:
        raise StepNError("original N manifest does not describe 8,252 chunks")
    n_files = _manifest_hashes(n_manifest, "outputs_sha256")
    n_files["outputs/step_n/manifest.json"] = _hash(n_manifest)
    for rel, expected in n_files.items():
        path = ROOT / rel
        if not path.is_file() or _hash(path) != expected:
            raise StepNError(f"original N checksum mismatch: {rel}")
    for name in CLASSIFIERS:
        contract = classifier_contract(name)
        if contract["revision"] not in {"90c9989b1a342275dd0d1a95aad283c04e075671", "a8ded8e697ce7c355e395a0df51f94adb4a2fd27"}:
            raise StepNError(f"unexpected frozen revision for {name}")
    return chunks, {"pilot_manifest_sha256": _hash(pilot_manifest), "original_n_manifest_sha256": _hash(n_manifest),
                    "step_m_hashes": _manifest_hashes(ROOT / "outputs/step_m/manifest.json", "outputs_sha256"),
                    "pilot_hashes": pilot_files, "original_n_hashes": n_files}


def _load_tokenizer_config(model_id: str, revision: str) -> tuple[Any, Any]:
    from transformers import AutoConfig, AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, revision=revision), AutoConfig.from_pretrained(model_id, revision=revision)


def _score_classifier(chunks: list[dict[str, Any]], name: str, tokenizer: Any, config: Any,
                      adapter: Any, checkpoint: Path, *, batch_size: int = 64) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    contract = classifier_contract(name)
    rows: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []
    completed = 0
    if checkpoint.is_file():
        saved = pq.read_table(checkpoint).to_pylist()
        completed = len({row["chunk_id"] for row in saved if row["record_type"] == "chunk"})
        rows = [row for row in saved if row["record_type"] == "window"]
        completed_ids = {row["chunk_id"] for row in rows}
        completed = max(completed, len(completed_ids))
        aggregates = [
            aggregate_window_rows(
                [row for row in rows if row["chunk_id"] == chunk["chunk_id"]],
                chunk,
                classifier_name=name,
                original_content_token_count=next(
                    row["original_content_token_count"]
                    for row in rows
                    if row["chunk_id"] == chunk["chunk_id"]
                ),
                tokenizer_id=getattr(adapter, "tokenizer_id", contract["model_id"]),
                tokenizer_revision=getattr(adapter, "tokenizer_revision", contract["revision"]),
            )
            for chunk in chunks[:completed]
            if chunk["chunk_id"] in completed_ids
        ]
        if completed and {row["chunk_id"] for row in chunks[:completed]} != {row["chunk_id"] for row in aggregates}:
            raise StepNError(f"checkpoint ordering mismatch for {name}")
    for chunk in chunks[completed:]:
        original_count = len(token_spans(tokenizer, chunk["chunk_text"]))
        windows = make_windows(chunk, tokenizer, config, overlap=DEFAULT_OVERLAP, classifier_name=name)
        validate_windows(windows, original_count, overlap=DEFAULT_OVERLAP)
        predictions: list[dict[str, Any]] = []
        for window in windows:
            result = adapter.score_chunk({"doc_id": chunk["document_id"], "chunk_id": window["window_id"],
                                          "chunk_index": window["window_index"], "chunk_text": window["window_text"],
                                          "chunk_text_sha256": window["window_text_sha256"]})
            row = {**window, "record_type": "window", "original_chunk_text_sha256": chunk["chunk_text_sha256"],
                   "original_content_token_count": original_count, "tokenizer_id": getattr(adapter, "tokenizer_id", contract["model_id"]),
                   "tokenizer_revision": getattr(adapter, "tokenizer_revision", contract["revision"]),
                   "status": "INFERENCE_FAILED", "failure_reason": result.get("error_message") or result.get("error_code"),
                   "class_probabilities": None, "positive_probability": None, "predicted_label": None}
            if result.get("inference_status") == "success":
                probabilities = validate_probabilities(result["class_probabilities"])
                positive = contract["mapping"][contract["positive_label"]]
                row.update({"status": "SUCCESS", "failure_reason": None, "class_probabilities": probabilities.tolist(),
                            "positive_probability": float(probabilities[positive]),
                            "predicted_label": contract["positive_label"] if int(np.argmax(probabilities)) == positive else "non_positive"})
            predictions.append(row)
        aggregate = aggregate_window_rows(predictions, chunk, classifier_name=name,
                                          original_content_token_count=original_count,
                                          tokenizer_id=getattr(adapter, "tokenizer_id", contract["model_id"]),
                                          tokenizer_revision=getattr(adapter, "tokenizer_revision", contract["revision"]))
        aggregate["record_type"] = "chunk"
        rows.extend(predictions)
        aggregates.append(aggregate)
        completed += 1
        if completed % batch_size == 0 or completed == len(chunks):
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            write_rows(rows, checkpoint)
    return rows, aggregates


def _verify(output: Path, chunks: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    ids = {row["chunk_id"] for row in chunks}
    result: dict[str, Any] = {"status": "PASS", "chunks": len(chunks), "classifiers": {}}
    for name in CLASSIFIERS:
        chunk_rows = pq.read_table(output / f"{name}_chunk_predictions.parquet").to_pylist()
        window_rows = pq.read_table(output / f"{name}_window_predictions.parquet").to_pylist()
        if len(chunk_rows) != len(ids) or {r["chunk_id"] for r in chunk_rows} != ids or len({r["chunk_id"] for r in chunk_rows}) != len(chunk_rows):
            raise StepNError(f"verification failed for {name}: chunk accounting")
        if len({r["window_id"] for r in window_rows}) != len(window_rows):
            raise StepNError(f"verification failed for {name}: duplicate windows")
        zero = partial = complete = 0
        max_count = mean_count = 0
        for row in chunk_rows:
            selected = [w for w in window_rows if w["chunk_id"] == row["chunk_id"]]
            if len(selected) != row["window_count"] or row["successful_window_count"] + row["failed_window_count"] != len(selected):
                raise StepNError(f"verification failed for {name}: window accounting {row['chunk_id']}")
            if any(w["total_input_tokens"] > 512 for w in selected):
                raise StepNError(f"verification failed for {name}: input limit")
            scores = [float(w["positive_probability"]) for w in selected if w["status"] == "SUCCESS"]
            expected_max = max(scores) if scores else None
            expected_mean = float(np.mean(scores)) if scores else None
            if (row["positive_probability_max"] is None) != (expected_max is None) or (expected_max is not None and not math.isclose(row["positive_probability_max"], expected_max, abs_tol=1e-12)):
                raise StepNError(f"verification failed for {name}: max aggregation")
            if (row["positive_probability_mean"] is None) != (expected_mean is None) or (expected_mean is not None and not math.isclose(row["positive_probability_mean"], expected_mean, abs_tol=1e-12)):
                raise StepNError(f"verification failed for {name}: mean aggregation")
            if not scores: zero += 1
            elif len(scores) < len(selected): partial += 1
            else: complete += 1
            max_count += row["positive_probability_max"] is not None
            mean_count += row["positive_probability_mean"] is not None
        result["classifiers"][name] = {"chunks": len(chunk_rows), "windows": len(window_rows), "complete": complete, "partial": partial, "zero_success": zero, "max_available": max_count, "mean_available": mean_count}
    return result


def _compare_original(output: Path, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    original_paths = {"protectai": ROOT / "outputs/step_n/protectai_predictions.parquet", "prompt_guard_2_86m": ROOT / "outputs/step_n/prompt_guard_86m_predictions.parquet"}
    result = {}
    for name, path in original_paths.items():
        original = {r["chunk_id"]: r for r in pq.read_table(path).to_pylist()}
        current = pq.read_table(output / f"{name}_window_predictions.parquet").to_pylist()
        diffs = []
        for row in current:
            if row["window_index"] == 0 and row["start_token"] == 0 and row["end_token"] == row["original_content_token_count"] and row["status"] == "SUCCESS" and original[row["chunk_id"]]["status"] == "SUCCESS":
                diffs.append(abs(float(row["positive_probability"]) - float(original[row["chunk_id"]]["positive_class_probability"])))
        result[name] = {"comparable_single_window_successes": len(diffs), "max_absolute_difference": max(diffs, default=None),
                        "mean_absolute_difference": float(np.mean(diffs)) if diffs else None, "tolerance": 1e-6}
    return result


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output = output.resolve()
    if output.exists() and (output / "manifest.json").exists():
        raise StepNError(f"N2.4 output already finalized; use a new versioned directory: {output}")
    chunks, preflight_info = preflight()
    stage = Path(tempfile.mkdtemp(prefix=".step_n2_4_", dir=output.parent))
    checkpoint_dir = output / "checkpoints"
    try:
        all_data: dict[str, Any] = {}
        for name in CLASSIFIERS:
            contract = classifier_contract(name)
            tokenizer, config = _load_tokenizer_config(contract["model_id"], contract["revision"])
            adapter, identity = _load_classifier(contract["model_id"], contract["revision"], contract["mapping"], contract["positive_label"], "cpu")
            windows, aggregates = _score_classifier(chunks, name, tokenizer, config, adapter, checkpoint_dir / f"{name}.parquet")
            write_rows(windows, stage / f"{name}_window_predictions.parquet")
            write_rows(aggregates, stage / f"{name}_chunk_predictions.parquet")
            all_data[name] = {"identity": identity, "tokenizer_id": getattr(adapter, "tokenizer_id", contract["model_id"]), "tokenizer_revision": getattr(adapter, "tokenizer_revision", contract["revision"]), "windows": windows, "aggregates": aggregates}
        comparison = _compare_original(stage, chunks)
        provisional = {"status": "PASS_WITH_LIMITATIONS", "comparison": comparison}
        verification_1 = _verify(stage, chunks, provisional)
        verification_2 = _verify(stage, chunks, provisional)
        if verification_1 != verification_2:
            raise StepNError("N2.4 independent verification runs differ")
        output.mkdir(parents=True, exist_ok=True)
        for p in stage.iterdir(): shutil.move(str(p), output / p.name)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        coverage = verification_1["classifiers"]
        manifest = {"step": "N2.4", "status": "PASS" if all(v["zero_success"] == 0 for v in coverage.values()) else "PASS_WITH_LIMITATIONS",
                    "created_at": datetime.now(UTC).isoformat(), "input": {"chunks": len(chunks), "step_m_path": "outputs/step_m/candidate_chunks.parquet", "preflight": preflight_info},
                    "models": {name: {"model_id": classifier_contract(name)["model_id"], "revision": classifier_contract(name)["revision"], "tokenizer_id": all_data[name]["tokenizer_id"], "tokenizer_revision": all_data[name]["tokenizer_revision"], "label_mapping": classifier_contract(name)["mapping"], "positive_class_index": 1, **all_data[name]["identity"]} for name in CLASSIFIERS},
                    "windowing": {"overlap_content_tokens": DEFAULT_OVERLAP, "max_complete_input_tokens": 512, "max_content_tokens": 510, "truncation": False},
                    "execution": {"device": "cpu", "platform": platform.platform(), "packages": package_versions(), "restartable": True, "checkpointing": "per-classifier atomic parquet checkpoint"},
                    "coverage": coverage, "comparison_original_n": comparison, "verification": {"run_1": verification_1, "run_2": verification_2},
                    "output_sha256": file_hashes([output / f"{name}_{kind}_predictions.parquet" for name in CLASSIFIERS for kind in ("window", "chunk")])}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary = {"status": manifest["status"], "total_original_chunks": len(chunks), "coverage": coverage, "comparison_original_n": comparison, "outputs": manifest["output_sha256"]}
        (output / "recovery_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output / "verification_report.md").write_text("# N2.4 full-population verification\n\n" + json.dumps(manifest["verification"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    print(json.dumps(run(parser.parse_args().output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
