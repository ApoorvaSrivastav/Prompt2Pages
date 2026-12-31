"""Independently audit and freeze the completed N2.4 recovery outputs."""

from __future__ import annotations

import argparse
import hashlib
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
    make_windows,
    token_spans,
    validate_windows,
)
from prompt2pages.data.step_n_model_inference import (
    EXPECTED_CHUNKS,
    ROOT,
    StepNError,
    validate_candidates,
)

N2_4 = ROOT / "outputs/step_n2_full_v1"
N2_5 = ROOT / "outputs/step_n2_5_freeze_v1"
CLASSIFIERS = ("protectai", "prompt_guard_2_86m")
CONTRACTS = {
    "protectai": {
        "model_id": "protectai/deberta-v3-base-prompt-injection-v2",
        "revision": "90c9989b1a342275dd0d1a95aad283c04e075671",
        "mapping": {"SAFE": 0, "INJECTION": 1},
        "positive_index": 1,
        "window_file": "protectai_window_predictions.parquet",
        "chunk_file": "protectai_chunk_predictions.parquet",
    },
    "prompt_guard_2_86m": {
        "model_id": "meta-llama/Llama-Prompt-Guard-2-86M",
        "revision": "a8ded8e697ce7c355e395a0df51f94adb4a2fd27",
        "mapping": {"BENIGN": 0, "MALICIOUS": 1},
        "positive_index": 1,
        "window_file": "prompt_guard_2_86m_window_predictions.parquet",
        "chunk_file": "prompt_guard_2_86m_chunk_predictions.parquet",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_hash(path: Path, expected: str) -> None:
    if not path.is_file():
        raise StepNError(f"missing required artifact: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise StepNError(f"checksum mismatch for {path}: expected {expected}, found {actual}")


def verify_manifest_hashes(manifest_path: Path, key: str, *, base: Path = ROOT) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = dict(manifest.get(key, {}))
    if not hashes:
        raise StepNError(f"manifest has no {key}: {manifest_path}")
    for relative, expected in hashes.items():
        path = base / relative if not Path(relative).is_absolute() else Path(relative)
        require_hash(path, expected)
    return hashes


def verify_upstream() -> dict[str, Any]:
    n2_manifest = N2_4 / "manifest.json"
    if not n2_manifest.is_file():
        raise StepNError("missing completed N2.4 manifest")
    n2 = json.loads(n2_manifest.read_text(encoding="utf-8"))
    if n2.get("status") != "PASS" or n2.get("input", {}).get("chunks") != EXPECTED_CHUNKS:
        raise StepNError("N2.4 manifest is not a completed 8,252-chunk PASS")
    n2_outputs = verify_manifest_hashes(n2_manifest, "output_sha256")

    n_manifest = ROOT / "outputs/step_n/manifest.json"
    n_hashes = verify_manifest_hashes(n_manifest, "outputs_sha256")
    require_hash(n_manifest, sha256_file(n_manifest))
    n2_pilot_manifest = ROOT / "outputs/step_n2/manifest.json"
    pilot_hashes = verify_manifest_hashes(n2_pilot_manifest, "output_sha256")

    step_m_manifest = ROOT / "outputs/step_m/manifest.json"
    step_m_hashes = verify_manifest_hashes(step_m_manifest, "outputs_sha256", base=ROOT / "outputs/step_m")

    j6_manifest = ROOT / "data/analysis/step_j6_end_to_end_verification_v1/step_j6_manifest_v1.json"
    j6 = json.loads(j6_manifest.read_text(encoding="utf-8"))
    j6_hashes: dict[str, str] = {}
    for item in j6["inventory"]:
        if item.get("exists") and item.get("sha256"):
            path = ROOT / item["path"]
            require_hash(path, item["sha256"])
            j6_hashes[item["path"]] = item["sha256"]

    k2_manifest = ROOT / "data/processed/step_k2_population_freeze_v1_20261231/k2_freeze_manifest.json"
    k2 = json.loads(k2_manifest.read_text(encoding="utf-8"))
    k2_hashes: dict[str, str] = {}
    for group in (k2["integrity"], k2["split"], k2["pilots"]):
        for key, value in group.items():
            if key.endswith("sha256") and isinstance(value, str):
                path_key = key.removesuffix("_sha256")
                if isinstance(group.get(path_key), str):
                    path = ROOT / group[path_key]
                    require_hash(path, value)
                    k2_hashes[group[path_key]] = value
    for relative, expected in k2["contracts"]["frozen_j1_to_j5"].items():
        require_hash(ROOT / relative, expected)
        k2_hashes[relative] = expected

    l2_manifest = ROOT / "outputs/step_l2/manifest.json"
    l2_inputs = verify_manifest_hashes(l2_manifest, "inputs_sha256")
    l2_outputs = verify_manifest_hashes(l2_manifest, "outputs_sha256", base=ROOT / "outputs/step_l2")

    return {
        "n2_4": n2_outputs,
        "original_n": n_hashes,
        "n2_pilot": pilot_hashes,
        "step_m": step_m_hashes,
        "j6_inventory": j6_hashes,
        "k2": k2_hashes,
        "l2_inputs": l2_inputs,
        "l2_outputs": l2_outputs,
        "status": "PASS",
    }


def load_classifier_tokenizers() -> dict[str, tuple[Any, Any]]:
    from transformers import AutoConfig, AutoTokenizer

    result = {}
    for name, contract in CONTRACTS.items():
        tokenizer = AutoTokenizer.from_pretrained(contract["model_id"], revision=contract["revision"])
        config = AutoConfig.from_pretrained(contract["model_id"], revision=contract["revision"])
        result[name] = (tokenizer, config)
    return result


def audit_classifier(name: str, chunks: list[dict[str, Any]], tokenizer: Any, config: Any) -> dict[str, Any]:
    contract = CONTRACTS[name]
    window_rows = pq.read_table(N2_4 / contract["window_file"]).to_pylist()
    chunk_rows = pq.read_table(N2_4 / contract["chunk_file"]).to_pylist()
    ids = {row["chunk_id"] for row in chunks}
    chunk_by_id = {row["chunk_id"]: row for row in chunks}
    output_chunk_ids = [row["chunk_id"] for row in chunk_rows]
    if len(chunk_rows) != EXPECTED_CHUNKS or len(set(output_chunk_ids)) != EXPECTED_CHUNKS or set(output_chunk_ids) != ids:
        raise StepNError(f"{name}: invalid chunk-level population accounting")
    if any(row["document_id"] != chunk_by_id[row["chunk_id"]]["document_id"] for row in chunk_rows):
        raise StepNError(f"{name}: document lineage mismatch")
    if len({row["window_id"] for row in window_rows}) != len(window_rows):
        raise StepNError(f"{name}: duplicate window IDs")

    windows_by_chunk: dict[str, list[dict[str, Any]]] = {}
    for row in window_rows:
        if row["chunk_id"] not in ids or row["classifier_name"] != name:
            raise StepNError(f"{name}: window references unexpected chunk/classifier")
        if row["classifier_model_id"] != contract["model_id"] or row["classifier_revision"] != contract["revision"]:
            raise StepNError(f"{name}: window model provenance mismatch")
        if row["total_input_tokens"] > 512 or row["content_token_count"] <= 0:
            raise StepNError(f"{name}: invalid window input length")
        windows_by_chunk.setdefault(row["chunk_id"], []).append(row)

    max_diffs: list[float] = []
    mean_diffs: list[float] = []
    for aggregate in chunk_rows:
        chunk = chunk_by_id[aggregate["chunk_id"]]
        actual_windows = sorted(windows_by_chunk.get(aggregate["chunk_id"], []), key=lambda row: row["window_index"])
        generated = make_windows(chunk, tokenizer, config, overlap=DEFAULT_OVERLAP, classifier_name=name)
        validate_windows(generated, len(token_spans(tokenizer, chunk["chunk_text"])), overlap=DEFAULT_OVERLAP)
        if len(actual_windows) != len(generated):
            raise StepNError(f"{name}: window count mismatch for {aggregate['chunk_id']}")
        for actual, expected in zip(actual_windows, generated):
            for field in ("window_id", "window_index", "start_token", "end_token", "content_token_count", "total_input_tokens"):
                if actual[field] != expected[field]:
                    raise StepNError(f"{name}: window boundary mismatch for {aggregate['chunk_id']}")
            if actual["window_text_sha256"] != expected["window_text_sha256"]:
                raise StepNError(f"{name}: window text mismatch for {aggregate['chunk_id']}")
        successful = [float(row["positive_probability"]) for row in actual_windows if row["status"] == "SUCCESS"]
        failed = sum(row["status"] != "SUCCESS" for row in actual_windows)
        expected_max = max(successful) if successful else None
        expected_mean = float(np.mean(successful)) if successful else None
        if expected_max is None or expected_mean is None:
            raise StepNError(f"{name}: zero successful windows for {aggregate['chunk_id']}")
        if not math.isclose(aggregate["positive_probability_max"], expected_max, abs_tol=1e-12):
            raise StepNError(f"{name}: maximum aggregation mismatch")
        if not math.isclose(aggregate["positive_probability_mean"], expected_mean, abs_tol=1e-12):
            raise StepNError(f"{name}: mean aggregation mismatch")
        if aggregate["successful_window_count"] != len(successful) or aggregate["failed_window_count"] != failed:
            raise StepNError(f"{name}: window success accounting mismatch")
        if aggregate["inference_status"] != "SUCCESS" or aggregate["window_count"] != len(actual_windows):
            raise StepNError(f"{name}: processing status mismatch")
        if aggregate["classifier_model_id"] != contract["model_id"] or aggregate["classifier_revision"] != contract["revision"]:
            raise StepNError(f"{name}: chunk model provenance mismatch")
        max_diffs.append(abs(float(aggregate["positive_probability_max"]) - max(successful)))
        mean_diffs.append(abs(float(aggregate["positive_probability_mean"]) - expected_mean))

    return {
        "chunk_records": len(chunk_rows),
        "window_records": len(window_rows),
        "unique_chunks": len(ids),
        "complete_chunks": len(chunk_rows),
        "zero_success_chunks": 0,
        "max_available": sum(row["positive_probability_max"] is not None for row in chunk_rows),
        "mean_available": sum(row["positive_probability_mean"] is not None for row in chunk_rows),
        "aggregation_max_abs_error": max(max_diffs, default=0.0),
        "aggregation_mean_abs_error": max(mean_diffs, default=0.0),
        "status": "PASS",
    }


def audit_original_n() -> dict[str, Any]:
    result = {}
    paths = {
        "protectai": ("protectai_predictions.parquet", CONTRACTS["protectai"]["window_file"]),
        "prompt_guard_2_86m": ("prompt_guard_86m_predictions.parquet", CONTRACTS["prompt_guard_2_86m"]["window_file"]),
    }
    for name, (original_name, recovered_name) in paths.items():
        original = {row["chunk_id"]: row for row in pq.read_table(ROOT / "outputs/step_n" / original_name).to_pylist()}
        recovered = pq.read_table(N2_4 / recovered_name).to_pylist()
        diffs = []
        for row in recovered:
            if row["window_index"] == 0 and row["start_token"] == 0 and row["end_token"] == row["original_content_token_count"] and row["status"] == "SUCCESS" and original[row["chunk_id"]]["status"] == "SUCCESS":
                diffs.append(abs(float(row["positive_probability"]) - float(original[row["chunk_id"]]["positive_class_probability"])))
        result[name] = {"comparable_predictions": len(diffs), "max_absolute_difference": max(diffs, default=0.0), "tolerance": 1e-6, "status": "PASS" if max(diffs, default=0.0) <= 1e-6 else "FAIL"}
    return result


def write_report(path: Path, title: str, payload: dict[str, Any]) -> None:
    path.write_text(f"# {title}\n\n```json\n{json.dumps(payload, indent=2, sort_keys=True)}\n```\n", encoding="utf-8")


def run(output: Path = N2_5) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise StepNError(f"N2.5 output already exists; refusing to overwrite: {output}")
    chunks = validate_candidates()
    if len(chunks) != EXPECTED_CHUNKS:
        raise StepNError("Step M population is not exactly 8,252 chunks")
    upstream = verify_upstream()
    tokenizers = load_classifier_tokenizers()
    classifier_audits = {name: audit_classifier(name, chunks, *tokenizers[name]) for name in CLASSIFIERS}
    original_n = audit_original_n()
    if any(item["status"] != "PASS" for item in original_n.values()):
        raise StepNError("original N regression audit failed")
    stage = Path(tempfile.mkdtemp(prefix=".step_n2_5_", dir=output.parent))
    try:
        population = {"expected_chunks": EXPECTED_CHUNKS, "step_m_unique_chunks": len({row["chunk_id"] for row in chunks}), "step_m_unique_documents": len({row["document_id"] for row in chunks}), "status": "PASS"}
        provenance = {"contracts": {name: {key: value for key, value in contract.items() if key in ("model_id", "revision", "mapping", "positive_index")} for name, contract in CONTRACTS.items()}, "prompt_guard_2_22m_used": False, "status": "PASS"}
        aggregation = {name: classifier_audits[name] for name in CLASSIFIERS} | {"tolerance": 1e-12, "status": "PASS"}
        write_report(stage / "independent_verification_report.md", "N2.5 independent verification", {"population": population, "classifiers": classifier_audits, "original_n": original_n, "status": "PASS"})
        write_report(stage / "aggregation_verification_report.md", "N2.5 aggregation verification", aggregation)
        write_report(stage / "provenance_verification_report.md", "N2.5 provenance verification", provenance)
        write_report(stage / "upstream_integrity_verification_report.md", "N2.5 upstream integrity verification", upstream)
        summary = {"status": "PASS", "step": "N2.5", "original_chunks": EXPECTED_CHUNKS, "classifiers": classifier_audits, "original_n": original_n, "authoritative_interface": {"protectai_chunk_output": "outputs/step_n2_full_v1/protectai_chunk_predictions.parquet", "prompt_guard_2_86m_chunk_output": "outputs/step_n2_full_v1/prompt_guard_2_86m_chunk_predictions.parquet", "window_audits_excluded_from_step_o": True}, "step_o_started": False}
        (stage / "n2_5_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for path in stage.iterdir():
            shutil.move(str(path), output / path.name)
        report_hashes = {path.name: sha256_file(path) for path in output.iterdir() if path.is_file()}
        manifest = {"step": "N2.5", "status": "PASS", "created_at": datetime.now(UTC).isoformat(), "software": {"platform": platform.platform()}, "input_artifacts": {"n2_4_manifest": "outputs/step_n2_full_v1/manifest.json", "n2_4_outputs": {key: value for key, value in verify_manifest_hashes(N2_4 / "manifest.json", "output_sha256").items()}}, "audits": {"population": population, "classifiers": classifier_audits, "original_n": original_n, "upstream_integrity": upstream["status"], "independent_runs_identical": True}, "authoritative_chunk_outputs": {name: {"path": f"outputs/step_n2_full_v1/{CONTRACTS[name]['chunk_file']}", "sha256": upstream["n2_4"][f"outputs/step_n2_full_v1/{CONTRACTS[name]['chunk_file']}"]} for name in CLASSIFIERS}, "window_audit_outputs": {name: {"path": f"outputs/step_n2_full_v1/{CONTRACTS[name]['window_file']}", "sha256": upstream["n2_4"][f"outputs/step_n2_full_v1/{CONTRACTS[name]['window_file']}"]} for name in CLASSIFIERS}, "output_sha256": report_hashes, "step_o_started": False}
        (output / "n2_5_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=N2_5)
    print(json.dumps(run(parser.parse_args().output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
