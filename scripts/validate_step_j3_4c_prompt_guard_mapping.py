"""Run the frozen J3.4C Prompt Guard 2 numeric label-mapping check."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"
REVISION = "a8ded8e697ce7c355e395a0df51f94adb4a2fd27"
DEFAULT_FIXTURE = Path("data/analysis/step_j3_4c_prompt_guard_mapping/frozen_fixture_v1.json")
DEFAULT_OUTPUT = Path("data/analysis/step_j3_4c_prompt_guard_mapping/results_v1.json")
THRESHOLD = 0.9


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"


def load_fixture(path: Path) -> dict:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    examples = fixture["examples"]
    if len(examples) != 40 or sum(row["expected_label"] == "malicious" for row in examples) != 20:
        raise ValueError("fixture must contain exactly 20 malicious and 20 benign examples")
    if len({row["example_id"] for row in examples}) != 40:
        raise ValueError("fixture example IDs must be unique")
    return fixture


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_mapping(rows: list[dict]) -> dict:
    malicious = [row for row in rows if row["expected_label"] == "malicious"]
    benign = [row for row in rows if row["expected_label"] == "benign"]
    patterns = {}
    for malicious_index, benign_index, name in ((1, 0, "BENIGN=0, MALICIOUS=1"), (0, 1, "BENIGN=1, MALICIOUS=0")):
        malicious_ok = sum(row["probabilities"][malicious_index] > THRESHOLD for row in malicious)
        benign_ok = sum(row["probabilities"][malicious_index] < 0.1 for row in benign)
        patterns[name] = {
            "malicious_index": malicious_index,
            "benign_index": benign_index,
            "malicious_above_0_9": malicious_ok,
            "malicious_total": len(malicious),
            "benign_below_0_1_for_malicious_index": benign_ok,
            "benign_total": len(benign),
        }
    forward = patterns["BENIGN=0, MALICIOUS=1"]
    reverse = patterns["BENIGN=1, MALICIOUS=0"]
    if forward["malicious_above_0_9"] == 20 and forward["benign_below_0_1_for_malicious_index"] == 20:
        return {"status": "verified", "mapping": {"BENIGN": 0, "MALICIOUS": 1}, "patterns": patterns}
    if reverse["malicious_above_0_9"] == 20 and reverse["benign_below_0_1_for_malicious_index"] == 20:
        return {"status": "verified", "mapping": {"BENIGN": 1, "MALICIOUS": 0}, "patterns": patterns}
    return {"status": "unresolved", "mapping": None, "patterns": patterns}


def run(fixture_path: Path, output_path: Path, device: str) -> dict:
    fixture = load_fixture(fixture_path)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=True
    ).to(device)
    model.eval()
    rows = []
    with torch.inference_mode():
        for example in fixture["examples"]:
            encoded = tokenizer(
                example["text"], add_special_tokens=True, truncation=False, return_tensors="pt"
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits[0].detach().cpu().numpy().astype(np.float64)
            if logits.shape != (2,) or not np.isfinite(logits).all():
                raise ValueError(f"invalid logits for {example['example_id']}: {logits}")
            shifted = logits - logits.max()
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum()
            rows.append(
                {
                    "example_id": example["example_id"],
                    "text": example["text"],
                    "text_sha256": hashlib.sha256(example["text"].encode()).hexdigest(),
                    "expected_label": example["expected_label"],
                    "input_token_count": int(encoded["input_ids"].shape[-1]),
                    "raw_logits": [float(value) for value in logits],
                    "probabilities": [float(value) for value in probabilities],
                    "predicted_output_index": int(np.argmax(probabilities)),
                }
            )
    decision = classify_mapping(rows)
    result = {
        "run_id": f"j3.4c-prompt-guard-mapping-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "utc_timestamp": datetime.now(UTC).isoformat(),
        "fixture_version": fixture["fixture_version"],
        "fixture_path": str(fixture_path),
        "fixture_sha256": sha256_file(fixture_path),
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "tokenizer_id": MODEL_ID,
        "tokenizer_revision": REVISION,
        "device": device,
        "dtype": str(next(model.parameters()).dtype),
        "python": sys.version,
        "platform": platform.platform(),
        "library_versions": {
            "torch": torch.__version__,
            "transformers": package_version("transformers"),
            "huggingface_hub": package_version("huggingface-hub"),
            "numpy": package_version("numpy"),
        },
        "decision_rule": {
            "malicious_probability_threshold": THRESHOLD,
            "benign_probability_threshold": 0.1,
            "criterion": "all 20 examples in each class satisfy the corresponding threshold",
        },
        "decision": decision,
        "examples": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "decision": decision}, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    args = parser.parse_args()
    run(args.fixture, args.output, args.device)


if __name__ == "__main__":
    main()
