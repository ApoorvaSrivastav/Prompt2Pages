"""Create cluster-assisted Step I3 review artifacts; never finalize a lexicon."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

from prompt2pages.data.step_i3_clusters import (
    I1_HASH, I2_HASH, add_review_fields, attach_contexts, build_embedding_inputs,
    cluster_embeddings, load_contexts, load_i3_population, mean_normalize_context_embeddings,
    select_representatives, sha256_file, summarize_clusters, validate_outputs,
)

ROOT = Path(__file__).resolve().parents[1]


def _masked_mean(values: Any, mask: Any) -> Any:
    weights = mask.unsqueeze(-1).float()
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)


def encode(inputs: list[list[str]], config: dict[str, Any]) -> np.ndarray:
    model_name = config["embedding"]["model_name"]
    revision = config["embedding"]["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    all_vectors: list[np.ndarray] = []
    flat_inputs = [f"{config['embedding']['prefix']}{text}" for values in inputs for text in values]
    owner: list[int] = [index for index, values in enumerate(inputs) for _ in values]
    batch_size = 64
    per_candidate: list[list[np.ndarray]] = [[] for _ in inputs]
    for start in range(0, len(flat_inputs), batch_size):
        encoded = tokenizer(flat_inputs[start:start + batch_size], padding=True, truncation=True, max_length=config["embedding"]["max_sequence_length"], return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
            pooled = _masked_mean(output.last_hidden_state, encoded["attention_mask"])
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype("float32")
        for vector, candidate_index in zip(vectors, owner[start:start + len(vectors)]):
            per_candidate[candidate_index].append(vector)
    return mean_normalize_context_embeddings([np.vstack(values) for values in per_candidate])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", choices=["high_priority", "ambiguous"], default="high_priority")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step-i3-cluster-review.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    input_i3 = ROOT / config["inputs"]["i3_review"]
    input_i2 = ROOT / config["inputs"]["i2_candidates"]
    input_i1 = ROOT / config["inputs"]["i1_processed_records"]
    actual_i1 = sha256_file(input_i1)
    actual_i2 = sha256_file(input_i2)
    expected = config["inputs"]["expected_hashes"]
    if actual_i1 != expected[config["inputs"]["i1_processed_records"]] or actual_i2 != expected[config["inputs"]["i2_candidates"]]:
        raise ValueError("frozen input hash mismatch; refusing to run")
    population = config["populations"][args.population]
    frame = load_i3_population(input_i3, population["groups"])
    if len(frame) != population["expected_count"]:
        raise ValueError(f"expected {population['expected_count']} rows, found {len(frame)}")
    records = load_contexts(input_i1, frame["source_example_ids"])
    frame = attach_contexts(frame, records)
    embeddings = encode(build_embedding_inputs(frame), config)
    clustered = cluster_embeddings(frame, embeddings, float(config["clustering"]["eps"]), int(config["clustering"]["min_samples"]))
    representatives = select_representatives(clustered, embeddings, int(config["sampling"]["seed"]), int(config["sampling"]["random_members_per_cluster"]))
    review = add_review_fields(clustered, representatives)
    summaries = summarize_clusters(clustered, representatives)
    output_dir = ROOT / config["outputs"]["directory"] / args.population
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing cluster artifacts: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_ids = set(records)
    validation = validate_outputs(clustered, representatives, review, len(frame), source_ids, actual_i1, actual_i2)
    assignments = clustered.drop(columns=["source_contexts"], errors="ignore")
    assignments.to_parquet(output_dir / "cluster_assignments.parquet", index=False)
    representatives.merge(review, on=["term_id", "cluster_id", "sample_role"], how="left", validate="one_to_one").to_csv(output_dir / "cluster_representatives.csv", index=False)
    summaries.to_csv(output_dir / "cluster_summaries.csv", index=False)
    review.to_csv(output_dir / "cluster_review_sheet.csv", index=False)
    review.to_parquet(output_dir / "cluster_review_sheet.parquet", index=False)
    np.save(output_dir / "candidate_embeddings.npy", embeddings, allow_pickle=False)
    run_config = dict(config)
    run_config["population"] = args.population
    run_config["input_hashes"] = {"i1_processed_records": actual_i1, "i2_candidates": actual_i2, "i3_candidate_review": sha256_file(input_i3)}
    run_config["runtime"] = {"python": platform.python_version(), "device": "mps" if torch.backends.mps.is_available() else "cpu"}
    (output_dir / "cluster_run_config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
    validation.update({"population": args.population, "input_hashes": run_config["input_hashes"], "embedding_dimension": int(embeddings.shape[1]), "embedding_dtype": str(embeddings.dtype), "cluster_size_distribution": {str(k): int(v) for k, v in clustered["cluster_id"].value_counts().value_counts().sort_index().items()}, "context_retrieved": int(sum(len(json.loads(value)) - int(missing) for value, missing in zip(frame["source_contexts"], frame["missing_context_count"]))), "context_missing_references": int(frame["missing_context_count"].sum())})
    (output_dir / "cluster_validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = [f"# Step I3 cluster-assisted review — {args.population}", "", "**Status: REVIEW SUPPORT ONLY — NO LEXICON DECISIONS**", "", f"- Candidates processed: **{len(frame)}**", f"- Clusters including explicit noise assignment: **{clustered['cluster_id'].nunique()}**", f"- Representatives: **{len(representatives)}**", f"- Noise/outlier candidates: **{validation['noise_candidates']}**", f"- Missing source-context references: **{validation['context_missing_references']}**", f"- E5 model: `{config['embedding']['model_name']}` revision `{config['embedding']['model_revision']}`, prefix `{config['embedding']['prefix']}`, dimension `{embeddings.shape[1]}`", f"- Clustering: DBSCAN, cosine metric, eps `{config['clustering']['eps']}`, min_samples `{config['clustering']['min_samples']}`", f"- Sampling seed: `{config['sampling']['seed']}`", "", "Every assignment preserves the original I3 columns. Review fields are initialized blank or `NOT_REVIEWED`; no cluster decision is propagated to members. Source contexts are exact normalized I1 text with record/document/chunk IDs and hashes. Missing contexts are explicitly marked and are never silently fabricated.", "", "## Limitations", "", "- Cluster membership is a review aid, not evidence that members have equivalent safety meaning.", "- DBSCAN noise is retained and traceable; it is not evidence of irrelevance.", "- This run covers only the selected population. The ambiguous population is available through `--population ambiguous` and is not mixed with high-priority groups.", "- No model-generated cluster descriptions were added.", "", "## Stop condition", "", "Human review of representative contexts, cluster homogeneity, exceptions, and candidate decisions is required next. This run did not finalize a lexicon or modify I1/I2/I3 artifacts."]
    (output_dir / "cluster_run_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(validation, sort_keys=True))


if __name__ == "__main__":
    main()
