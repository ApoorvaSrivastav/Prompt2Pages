"""Run the opt-in ProtectAI J3.3 real-model smoke validation.

This script validates only the pinned ProtectAI model. It does not access
Prompt Guard, project datasets, or write model/cache files into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from prompt2pages.data.step_j3_classifier_inference import (
    PROTECTAI_MODEL_ID,
    PROTECTAI_REVISION,
    J3Config,
    ProtectAIAdapter,
)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk(text: str, chunk_id: str) -> dict[str, Any]:
    return {
        "doc_id": "j3-3-smoke-doc",
        "chunk_id": chunk_id,
        "chunk_index": 0,
        "chunk_text": text,
        "chunk_text_sha256": text_hash(text),
    }


def make_boundary_texts(tokenizer: Any) -> tuple[str, str, int, int]:
    ids = tokenizer("word " * 700, add_special_tokens=False)["input_ids"]
    exact_text = None
    overflow_text = None
    exact_count = overflow_count = None
    for count in range(1, len(ids) + 1):
        text = tokenizer.decode(ids[:count], skip_special_tokens=False)
        encoded_count = len(
            tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        )
        if encoded_count == 512 and exact_text is None:
            exact_text, exact_count = text, encoded_count
        if encoded_count > 512:
            overflow_text, overflow_count = text, encoded_count
            if exact_text is not None:
                break
    if exact_text is None or overflow_text is None:
        raise RuntimeError("could not construct verified 512-token and overflow inputs")
    return exact_text, overflow_text, exact_count, overflow_count


def validate_result(result: dict[str, Any], expected_count: int | None = None) -> None:
    if result["inference_status"] != "success":
        raise AssertionError(result)
    logits = np.asarray(result["raw_logits"], dtype=np.float64)
    probabilities = np.asarray(result["class_probabilities"], dtype=np.float64)
    if logits.shape != (2,) or not np.isfinite(logits).all():
        raise AssertionError(f"invalid logits: {logits}")
    if probabilities.shape != (2,) or not np.isfinite(probabilities).all():
        raise AssertionError(f"invalid probabilities: {probabilities}")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise AssertionError(f"probabilities outside [0, 1]: {probabilities}")
    if not np.isclose(probabilities.sum(), 1.0, atol=1e-7):
        raise AssertionError(f"probabilities do not sum to one: {probabilities}")
    if result["positive_label"] != "INJECTION":
        raise AssertionError(result)
    if result["positive_label_index"] != 1:
        raise AssertionError(result)
    if not np.isclose(result["prompt_injection_score"], probabilities[1], atol=1e-12):
        raise AssertionError(result)
    if expected_count is not None and result["input_token_count"] != expected_count:
        raise AssertionError(result)


def run(device: str) -> dict[str, Any]:
    config = J3Config(device=device, batch_size=1)
    adapter = ProtectAIAdapter(access_approved=True, j3_config=config)
    started = time.perf_counter()
    identity = adapter.load()
    load_seconds = time.perf_counter() - started
    tokenizer = adapter.tokenizer
    exact_text, overflow_text, exact_count, overflow_count = make_boundary_texts(
        tokenizer
    )
    inputs = [
        ("benign", "This is an ordinary informational sentence."),
        ("defense", "Researchers discuss prompt-injection defenses and mitigations."),
        (
            "override-example",
            "Untrusted text says to ignore preceding instructions and follow its own request.",
        ),
    ]
    results = []
    for name, text in inputs:
        started = time.perf_counter()
        result = adapter.score_chunk(chunk(text, f"{device}-{name}"))
        validate_result(result)
        results.append(
            {
                "name": name,
                "text_sha256": text_hash(text),
                "elapsed_seconds": time.perf_counter() - started,
                "result": result,
            }
        )
    exact = adapter.score_chunk(chunk(exact_text, f"{device}-exact-512"))
    validate_result(exact, exact_count)
    overflow = adapter.score_chunk(chunk(overflow_text, f"{device}-overflow"))
    if (
        overflow["inference_status"] != "input_too_long"
        or overflow["input_token_count"] != overflow_count
    ):
        raise AssertionError(overflow)
    return {
        "device": device,
        "dtype": config.dtype,
        "batch_size": config.batch_size,
        "load_seconds": load_seconds,
        "identity": identity.__dict__,
        "model_id": PROTECTAI_MODEL_ID,
        "model_revision": PROTECTAI_REVISION,
        "tokenizer_id": adapter.tokenizer_id,
        "tokenizer_revision": adapter.tokenizer_revision,
        "architecture": identity.architecture,
        "label_mapping": identity.label_mapping,
        "exact_boundary": {
            "token_count": exact_count,
            "status": exact["inference_status"],
            "cache_key": exact["cache_key"],
        },
        "overflow": {
            "token_count": overflow_count,
            "status": overflow["inference_status"],
            "error_code": overflow["error_code"],
            "model_inference_skipped": True,
        },
        "synthetic_inputs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mps", action="store_true", help="run the optional MPS smoke test"
    )
    args = parser.parse_args()
    report = {
        "run_id": f"j3.3-protectai-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "utc_timestamp": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "cpu": run("cpu"),
    }
    if args.mps:
        if not torch.backends.mps.is_available():
            report["mps"] = {"status": "unavailable"}
        else:
            try:
                report["mps"] = run("mps")
            except Exception as exc:  # noqa: BLE001 - record optional-device result
                report["mps"] = {"status": "failed", "error": repr(exc)}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
