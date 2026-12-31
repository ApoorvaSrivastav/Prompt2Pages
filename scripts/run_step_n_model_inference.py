"""Run frozen Step N inference and its independent verification."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from prompt2pages.data import step_j3_classifier_inference as j3
from prompt2pages.data.step_j2_embeddings import (
    EMBEDDING_PREFIX,
    J2Config,
    load_frozen_centroids,
    load_frozen_e5_model,
    load_frozen_e5_tokenizer,
)
from prompt2pages.data.step_j3_classifier_inference import _class_mapping
from prompt2pages.data.step_n_model_inference import (
    DEFAULT_OUTPUT,
    E5_MODEL_ID,
    E5_REVISION,
    EXPECTED_CHUNKS,
    PG_MAPPING,
    PROMPT_GUARD_MODEL_ID,
    PROMPT_GUARD_REVISION,
    PROTECTAI_MAPPING,
    PROTECTAI_MODEL_ID,
    PROTECTAI_REVISION,
    ROOT,
    STEP_M,
    SUCCESS,
    StepNConfig,
    StepNError,
    batch_slices,
    centroid_features,
    file_hashes,
    package_versions,
    predicted_label,
    validate_candidates,
    validate_model_contract,
    validate_probabilities,
    write_parquet,
)


def _load_classifier(model_id: str, revision: str, mapping: dict[str, int],
                     positive_label: str, device: str) -> tuple[Any, dict[str, Any]]:
    """Load a classifier and validate the actual HF config before inference."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=revision, use_safetensors=True
        )
        if device != "cpu":
            model.to(device)
        model.eval()
        config = model.config
        actual_mapping = _class_mapping(config)
        architecture = (config.architectures or [None])[0]
        mapping_source = "model_config"
        verified_mapping = actual_mapping
        if model_id == PROMPT_GUARD_MODEL_ID and actual_mapping != mapping:
            evidence_path = Path("data/analysis/step_j3_4c_prompt_guard_mapping/results_v1.json")
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            decision = evidence.get("decision", {})
            if (evidence.get("model_id") != model_id or evidence.get("model_revision") != revision
                    or decision.get("status") != "verified"
                    or decision.get("mapping") != mapping):
                raise StepNError("LABEL_MAPPING_INVALID: frozen Prompt Guard mapping evidence is invalid")
            mapping_source = str(evidence_path)
            verified_mapping = mapping
        validate_model_contract(
            model_id=model_id, revision=revision, architecture=architecture,
            label_mapping=verified_mapping, expected_model_id=model_id,
            expected_revision=revision, expected_mapping=mapping,
        )
        adapter = j3.TransformersClassifierAdapter(
            model_name="protectai_deberta_v2" if model_id == PROTECTAI_MODEL_ID else "prompt_guard_2_86m",
            model_id=model_id, model_revision=revision,
            tokenizer=tokenizer, model=model, config=config,
            expected_architecture=architecture, expected_mapping=mapping,
            positive_label=positive_label, verified_label_mapping=verified_mapping,
            j3_config=j3.J3Config(device=device),
        )
        adapter.validate_identity()
        return adapter, {"architecture": architecture, "label_mapping": verified_mapping,
                         "label_mapping_source": mapping_source,
                         "model_config_label_mapping": actual_mapping}
    except Exception as exc:  # model-specific failure is recorded by caller
        raise StepNError(f"MODEL_LOAD_FAILED: {model_id}@{revision}: {exc}") from exc


def _classifier_rows(chunks: list[dict[str, Any]], adapter: Any, *, model_id: str,
                     revision: str, mapping: dict[str, int], positive_label: str,
                     model_name: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counts = {"success": 0, "failed": 0}
    for chunk in chunks:
        result = adapter.score_chunk({
            "doc_id": chunk["document_id"], "chunk_id": chunk["chunk_id"],
            "chunk_index": chunk["chunk_index"], "chunk_text": chunk["chunk_text"],
            "chunk_text_sha256": chunk["chunk_text_sha256"],
        })
        row = {
            **{key: chunk[key] for key in ("chunk_id", "document_id", "candidate_tier")},
            "model_name": model_name,
            "model_id": model_id, "model_revision": revision,
            "status": SUCCESS if result.get("inference_status") == "success" else "INFERENCE_FAILED",
            "failure_reason": result.get("error_message") or result.get("error_code"),
            "class_probabilities": None, "predicted_label": None,
            "positive_class_probability": None,
            "safe_probability": None, "injection_probability": None,
            "benign_probability": None, "malicious_probability": None,
        }
        if result.get("inference_status") == "success":
            probabilities = validate_probabilities(result["class_probabilities"])
            row["class_probabilities"] = probabilities.tolist()
            row["predicted_label"] = predicted_label(probabilities, mapping)
            row["positive_class_probability"] = float(probabilities[mapping[positive_label]])
            if model_name == "protectai":
                row["safe_probability"], row["injection_probability"] = map(float, probabilities)
            else:
                row["benign_probability"], row["malicious_probability"] = map(float, probabilities)
            counts["success"] += 1
        else:
            counts["failed"] += 1
        rows.append(row)
    return rows, counts


def _failed_classifier_rows(chunks: list[dict[str, Any]], *, model_id: str,
                            revision: str, model_name: str, reason: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    return ([{
        "chunk_id": chunk["chunk_id"], "document_id": chunk["document_id"],
        "candidate_tier": chunk["candidate_tier"], "model_name": model_name,
        "model_id": model_id, "model_revision": revision, "status": "MODEL_LOAD_FAILED",
        "failure_reason": reason, "class_probabilities": None, "predicted_label": None,
        "positive_class_probability": None, "safe_probability": None,
        "injection_probability": None, "benign_probability": None,
        "malicious_probability": None,
    } for chunk in chunks], {"success": 0, "failed": len(chunks)})


def _verification(output: Path, chunks: list[dict[str, Any]], centroids: Any) -> dict[str, Any]:
    ids = {row["chunk_id"] for row in chunks}
    for name in ("chunk_embeddings.parquet", "centroid_similarities.parquet",
                 "protectai_predictions.parquet", "prompt_guard_86m_predictions.parquet",
                 "chunk_inference_summary.parquet"):
        rows = pq.read_table(output / name).to_pylist()
        actual = [row["chunk_id"] for row in rows]
        if len(actual) != len(set(actual)) or set(actual) != ids:
            raise StepNError(f"verification failed for {name}: chunk accounting")
    embeddings = pq.read_table(output / "chunk_embeddings.parquet").to_pylist()
    matrix = np.asarray([row["embedding"] for row in embeddings], dtype=np.float32)
    if matrix.shape != (EXPECTED_CHUNKS, 384):
        raise StepNError("verification failed: E5 shape")
    features = centroid_features(matrix, centroids)
    similarities = pq.read_table(output / "centroid_similarities.parquet").to_pylist()
    for index, row in enumerate(similarities):
        if not np.allclose(row["related_similarities"], features["related"][index], atol=1e-6):
            raise StepNError("verification failed: related centroid similarities")
        if not np.isclose(row["centroid_margin"], float(features["centroid_margin"][index]), atol=1e-6):
            raise StepNError("verification failed: centroid margin")
    for name, mapping, positive in (("protectai_predictions.parquet", PROTECTAI_MAPPING, "INJECTION"),
                                    ("prompt_guard_86m_predictions.parquet", PG_MAPPING, "MALICIOUS")):
        for row in pq.read_table(output / name).to_pylist():
            expected_id = PROTECTAI_MODEL_ID if name.startswith("protectai") else PROMPT_GUARD_MODEL_ID
            expected_revision = PROTECTAI_REVISION if name.startswith("protectai") else PROMPT_GUARD_REVISION
            if row["model_id"] != expected_id or row["model_revision"] != expected_revision:
                raise StepNError(f"verification failed: {name} model provenance")
            if row["status"] == SUCCESS:
                probs = validate_probabilities(row["class_probabilities"])
                if row["predicted_label"] != predicted_label(probs, mapping):
                    raise StepNError(f"verification failed: {name} label")
                if row["positive_class_probability"] != probs[mapping[positive]]:
                    raise StepNError(f"verification failed: {name} positive probability")
                if name.startswith("prompt_guard") and row["model_id"] != PROMPT_GUARD_MODEL_ID:
                    raise StepNError("verification failed: Prompt Guard model identity")
    return {"status": "PASS", "chunks": len(chunks), "models": ["E5", "ProtectAI", "Prompt Guard 2 86M"]}


def smoke_test(config: StepNConfig) -> dict[str, Any]:
    """Load and exercise each frozen model on 20 chunks without publishing outputs."""
    chunks = validate_candidates()
    smoke_chunks = []
    for tier in ("tier_1", "tier_2"):
        tier_rows = [row for row in chunks
                     if row["candidate_tier"] == tier and row["chunk_token_count"] <= 192]
        smoke_chunks.extend(tier_rows[:10])
    if len(smoke_chunks) != 20:
        raise StepNError("smoke test could not select 20 representative in-limit chunks")
    centroids = load_frozen_centroids(ROOT)
    e5_config = J2Config()
    _tokenizer, tokenizer_revision = load_frozen_e5_tokenizer(e5_config)
    e5_model = load_frozen_e5_model(e5_config, device=config.device)
    e5_values = np.asarray(e5_model.encode(
        [f"{EMBEDDING_PREFIX}{row['chunk_text']}" for row in smoke_chunks],
        convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False,
    ), dtype=np.float32)
    if e5_values.shape != (20, 384) or not np.isfinite(e5_values).all():
        raise StepNError("smoke test failed: E5 output shape or finiteness")
    e5_norms = np.linalg.norm(e5_values, axis=1)
    if np.any(e5_norms <= 0) or not np.isfinite(e5_norms).all():
        raise StepNError("smoke test failed: E5 zero or invalid norm")
    e5_values = (e5_values / e5_norms[:, None]).astype(np.float32)
    e5_features = centroid_features(e5_values, centroids)
    model_results: dict[str, Any] = {
        "e5": {"status": "PASS", "chunks": 20, "model_id": E5_MODEL_ID,
               "revision": E5_REVISION, "tokenizer_revision": tokenizer_revision,
               "dimension": int(e5_values.shape[1]), "normalized": bool(np.allclose(np.linalg.norm(e5_values, axis=1), 1.0, atol=1e-5)),
               "centroid_shapes": [list(e5_features["related"].shape[1:]), list(e5_features["unrelated"].shape[1:])]},
    }
    for model_id, revision, mapping, positive, name in (
        (PROTECTAI_MODEL_ID, PROTECTAI_REVISION, PROTECTAI_MAPPING, "INJECTION", "protectai"),
        (PROMPT_GUARD_MODEL_ID, PROMPT_GUARD_REVISION, PG_MAPPING, "MALICIOUS", "prompt_guard_2_86m"),
    ):
        adapter, identity = _load_classifier(model_id, revision, mapping, positive, config.device)
        _rows, counts = _classifier_rows(smoke_chunks, adapter, model_id=model_id,
                                         revision=revision, mapping=mapping,
                                         positive_label=positive, model_name=name)
        if counts["success"] != 20:
            raise StepNError(f"smoke test failed: {name} {counts}")
        model_results[name] = {"status": "PASS", "counts": counts, **identity,
                               "positive_class_index": mapping[positive]}
    return {"status": "PASS", "chunks": 20, "tiers": ["tier_1", "tier_2"],
            "prompt_guard_2_22m_loaded": False, "models": model_results}


def run(config: StepNConfig) -> dict[str, Any]:
    config.validate()
    chunks = validate_candidates()
    output = Path(config.output_dir)
    if output.exists():
        raise StepNError(f"output already exists; use a new versioned directory: {output}")
    stage = Path(tempfile.mkdtemp(prefix=".step_n_", dir=output.parent))
    try:
        centroids = load_frozen_centroids(ROOT)
        e5_config = J2Config()
        _tokenizer, tokenizer_revision = load_frozen_e5_tokenizer(e5_config)
        e5_model = load_frozen_e5_model(e5_config, device=config.device)
        embeddings: list[np.ndarray] = []
        for start, end in batch_slices(len(chunks), config.embedding_batch_size):
            values = e5_model.encode(
                [f"{EMBEDDING_PREFIX}{row['chunk_text']}" for row in chunks[start:end]],
                convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False,
            )
            matrix = np.asarray(values, dtype=np.float32)
            if matrix.shape != (end - start, 384) or not np.isfinite(matrix).all():
                raise StepNError("INVALID_OUTPUT: E5 embedding shape or finiteness")
            norms = np.linalg.norm(matrix, axis=1)
            if np.any(norms <= 0):
                raise StepNError("NUMERICAL_VALIDATION_FAILED: zero E5 norm")
            embeddings.append((matrix / norms[:, None]).astype(np.float32))
        matrix = np.vstack(embeddings)
        features = centroid_features(matrix, centroids)
        write_parquet([
            {"chunk_id": c["chunk_id"], "document_id": c["document_id"],
             "candidate_tier": c["candidate_tier"], "embedding": matrix[i].tolist(),
             "embedding_dimension": 384, "model_id": E5_MODEL_ID,
             "model_revision": E5_REVISION, "status": SUCCESS}
            for i, c in enumerate(chunks)
        ], stage / "chunk_embeddings.parquet")
        write_parquet([
            {"chunk_id": c["chunk_id"], "document_id": c["document_id"],
             "candidate_tier": c["candidate_tier"], "related_similarities": features["related"][i].tolist(),
             "unrelated_similarities": features["unrelated"][i].tolist(),
             "rel_max": float(features["rel_max"][i]), "unrel_max": float(features["unrel_max"][i]),
             "centroid_margin": float(features["centroid_margin"][i]),
             "centroid_manifest_sha256": centroids.manifest_sha256, "status": SUCCESS}
            for i, c in enumerate(chunks)
        ], stage / "centroid_similarities.parquet")
        try:
            protectai, protectai_identity = _load_classifier(PROTECTAI_MODEL_ID, PROTECTAI_REVISION,
                                                              PROTECTAI_MAPPING, "INJECTION", config.device)
            protect_rows, protect_counts = _classifier_rows(
                chunks, protectai, model_id=PROTECTAI_MODEL_ID, revision=PROTECTAI_REVISION,
                mapping=PROTECTAI_MAPPING, positive_label="INJECTION", model_name="protectai",
            )
        except StepNError as exc:
            protectai_identity = {"architecture": None, "label_mapping": PROTECTAI_MAPPING}
            protect_rows, protect_counts = _failed_classifier_rows(
                chunks, model_id=PROTECTAI_MODEL_ID, revision=PROTECTAI_REVISION,
                model_name="protectai", reason=str(exc),
            )
        try:
            pg, pg_identity = _load_classifier(PROMPT_GUARD_MODEL_ID, PROMPT_GUARD_REVISION,
                                               PG_MAPPING, "MALICIOUS", config.device)
            pg_rows, pg_counts = _classifier_rows(
                chunks, pg, model_id=PROMPT_GUARD_MODEL_ID, revision=PROMPT_GUARD_REVISION,
                mapping=PG_MAPPING, positive_label="MALICIOUS", model_name="prompt_guard_2_86m",
            )
        except StepNError as exc:
            pg_identity = {"architecture": None, "label_mapping": PG_MAPPING}
            pg_rows, pg_counts = _failed_classifier_rows(
                chunks, model_id=PROMPT_GUARD_MODEL_ID, revision=PROMPT_GUARD_REVISION,
                model_name="prompt_guard_2_86m", reason=str(exc),
            )
        write_parquet(protect_rows, stage / "protectai_predictions.parquet")
        write_parquet(pg_rows, stage / "prompt_guard_86m_predictions.parquet")
        protect_by_id = {row["chunk_id"]: row for row in protect_rows}
        pg_by_id = {row["chunk_id"]: row for row in pg_rows}
        write_parquet([
            {"chunk_id": c["chunk_id"], "document_id": c["document_id"],
             "candidate_tier": c["candidate_tier"], "e5_status": SUCCESS,
             "protectai_status": protect_by_id[c["chunk_id"]]["status"],
             "prompt_guard_86m_status": pg_by_id[c["chunk_id"]]["status"],
             "all_model_success": protect_by_id[c["chunk_id"]]["status"] == SUCCESS and pg_by_id[c["chunk_id"]]["status"] == SUCCESS,
             "partial_success": (protect_by_id[c["chunk_id"]]["status"] == SUCCESS) != (pg_by_id[c["chunk_id"]]["status"] == SUCCESS)}
            for c in chunks
        ], stage / "chunk_inference_summary.parquet")
        verification = _verification(stage, chunks, centroids)
        verification_repeat = _verification(stage, chunks, centroids)
        if verification != verification_repeat:
            raise StepNError("independent verifier runs were not identical")
        artifacts = [stage / name for name in ("chunk_embeddings.parquet", "centroid_similarities.parquet",
                     "protectai_predictions.parquet", "prompt_guard_86m_predictions.parquet",
                     "chunk_inference_summary.parquet")]
        model_counts = {"e5": {"success": len(chunks), "failed": 0},
                        "protectai": protect_counts, "prompt_guard_2_86m": pg_counts}
        overall_status = "PASS" if all(counts["failed"] == 0 for counts in model_counts.values()) else "PASS_WITH_LIMITATIONS"
        manifest = {
            "step": "N", "status": overall_status, "created_at": datetime.now(UTC).isoformat(),
            "input": {"step_m_dir": str(STEP_M.relative_to(ROOT)), "chunks": len(chunks),
                       "documents": len({c['document_id'] for c in chunks}),
                       "artifacts_sha256": file_hashes([STEP_M / "candidate_chunks.parquet", STEP_M / "manifest.json"])},
            "models": {"e5": {"model_id": E5_MODEL_ID, "revision": E5_REVISION, "tokenizer_revision": tokenizer_revision,
                               "prefix": EMBEDDING_PREFIX, "dimension": 384, "centroid_manifest_sha256": centroids.manifest_sha256,
                               "related_centroids_sha256": centroids.related_sha256, "unrelated_centroids_sha256": centroids.unrelated_sha256},
                       "protectai": {"model_id": PROTECTAI_MODEL_ID, "revision": PROTECTAI_REVISION, "label_mapping": PROTECTAI_MAPPING,
                                     "positive_class_index": 1, **protectai_identity},
                       "prompt_guard_2_86m": {"model_id": PROMPT_GUARD_MODEL_ID, "revision": PROMPT_GUARD_REVISION,
                                              "label_mapping": PG_MAPPING, "positive_class_index": 1, **pg_identity,
                                              "prompt_guard_2_22m_used": False,
                                              "provenance_limitation": "K2 freeze manifest contains an additional Prompt Guard 2 22M reference with null revision; it was not used."}},
            "execution": {"batch_size": config.embedding_batch_size, "classifier_batch_size": config.classifier_batch_size,
                          "device": config.device, "packages": package_versions(), "checkpointing": "atomic stage directory"},
            "counts": model_counts,
            "verification": {"run_1": verification, "run_2": verification_repeat},
            "outputs_sha256": file_hashes(artifacts),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(output)
        manifest["outputs_sha256"] = file_hashes([output / name for name in (
            "chunk_embeddings.parquet", "centroid_similarities.parquet",
            "protectai_predictions.parquet", "prompt_guard_86m_predictions.parquet",
            "chunk_inference_summary.parquet")])
        (output / "summary.json").write_text(json.dumps(
            {"status": overall_status, "counts": manifest["counts"],
             "verification": manifest["verification"]}, indent=2) + "\n")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (output / "verification_report.md").write_text(
            f"# Step N verification\n\nIndependent verifier runs 1 and 2 returned identical PASS integrity results.\n\n"
            f"Overall status: {overall_status}. Model failures are explicit and were not treated as benign/safe.\n"
        )
        return manifest
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--classifier-batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="run the 20-chunk smoke test only")
    args = parser.parse_args()
    config = StepNConfig(output_dir=args.output, device=args.device,
                         embedding_batch_size=args.embedding_batch_size,
                         classifier_batch_size=args.classifier_batch_size)
    result = smoke_test(config) if args.smoke else run(config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
