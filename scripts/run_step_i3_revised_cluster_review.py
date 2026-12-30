"""Run the documented revised Step I3.1 cluster-assisted review stage only."""

from __future__ import annotations

import argparse
import hashlib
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
    add_review_fields, cluster_embeddings, mean_normalize_context_embeddings,
    select_representatives, summarize_clusters,
)
from prompt2pages.data.step_i3_revised_clusters import (
    attach_contexts, attach_revised_source_refs, load_context_records,
    load_revised_population, validate_reconciliation,
)

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(frame: pd.DataFrame, config: dict[str, Any]) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(config["embedding"]["model_name"], revision=config["embedding"]["tokenizer_revision"])
    model = AutoModel.from_pretrained(config["embedding"]["model_name"], revision=config["embedding"]["model_revision"])
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    per_candidate: list[list[np.ndarray]] = [[] for _ in range(len(frame))]
    flat_inputs: list[str] = []
    owners: list[int] = []
    for index, row in frame.iterrows():
        contexts = json.loads(row["source_contexts"])
        usable = [item["text"] for item in contexts if not item.get("missing") and item.get("text")]
        if not usable:
            usable = [config["embedding"]["missing_context_template"].format(term=row["normalized_term"], context="")]
        for text in usable:
            flat_inputs.append(config["embedding"]["prefix"] + config["embedding"]["input_template"].format(term=row["normalized_term"], context=text))
            owners.append(index)
    for start in range(0, len(flat_inputs), 64):
        encoded = tokenizer(flat_inputs[start:start + 64], padding=True, truncation=True, max_length=config["embedding"]["max_sequence_length"], return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype("float32")
        for vector, owner in zip(vectors, owners[start:start + len(vectors)]):
            per_candidate[owner].append(vector)
    return mean_normalize_context_embeddings([np.vstack(values) for values in per_candidate])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step-i3-revised-cluster-review.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    inputs = config["inputs"]
    revised = ROOT / inputs["revised_i3"]
    related = ROOT / inputs["related_contexts"]
    unrelated = ROOT / inputs["unrelated_contexts"]
    for key, path in (("revised_i3", revised), ("related_contexts", related), ("unrelated_contexts", unrelated)):
        actual = sha256_file(path)
        if actual != inputs["expected_hashes"][key]:
            raise ValueError(f"frozen input hash mismatch for {key}: {actual}")
    eligible = set(inputs["eligible_groups"])
    frame = load_revised_population(revised, eligible)
    if len(frame) != config["population"]["expected_count"]:
        raise ValueError(f"expected {config['population']['expected_count']} eligible rows, found {len(frame)}")
    frame = attach_revised_source_refs(frame)
    refs = [ref for value in frame["source_example_ids"] for ref in json.loads(value)]
    records = load_context_records((related, unrelated), refs)
    frame = attach_contexts(frame, records)
    embeddings = encode(frame, config)
    clustered = cluster_embeddings(frame, embeddings, float(config["clustering"]["eps"]), int(config["clustering"]["min_samples"]))
    representatives = select_representatives(clustered, embeddings, int(config["sampling"]["seed"]), int(config["sampling"]["random_members_per_cluster"]))
    review = add_review_fields(clustered, representatives)
    summaries = summarize_clusters(clustered, representatives)
    output_dir = ROOT / config["outputs"]["directory"]
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing cluster artifacts: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_reconciliation(clustered, set(frame["term_id"]), eligible)
    validation.update({
        "status": "PASS_WITH_DOCUMENTED_LIMITATION",
        "input_hashes": {key: sha256_file(ROOT / inputs[key]) for key in ("revised_i3", "related_contexts", "unrelated_contexts")},
        "historical_artifacts_mutated": False,
        "cluster_size_distribution": {str(k): int(v) for k, v in clustered["cluster_id"].value_counts().value_counts().sort_index().items()},
        "cluster_counts_by_group": {group: int(clustered.loc[clustered["candidate_group"] == group, "cluster_id"].nunique()) for group in sorted(eligible)},
        "noise_counts_by_group": {group: int((clustered.loc[clustered["candidate_group"] == group, "cluster_id"].astype(str).str.endswith("__noise")).sum()) for group in sorted(eligible)},
        "representative_count": len(representatives),
        "context_reference_count": int(sum(len(json.loads(value)) for value in frame["source_example_ids"])),
        "context_missing_references": int(frame["missing_context_count"].sum()),
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_dtype": str(embeddings.dtype),
    })
    assignments = clustered.drop(columns=["source_contexts"], errors="ignore")
    assignments.to_parquet(output_dir / "i3_revised_cluster_assignments_v1.parquet", index=False)
    summaries.to_parquet(output_dir / "i3_revised_cluster_metadata_v1.parquet", index=False)
    representatives.to_csv(output_dir / "i3_revised_cluster_representatives_v1.csv", index=False)
    review.to_parquet(output_dir / "i3_revised_cluster_review_sheet_v1.parquet", index=False)
    np.save(output_dir / "i3_revised_candidate_embeddings_v1.npy", embeddings, allow_pickle=False)
    run_config = dict(config)
    run_config["runtime"] = {"python": platform.python_version(), "device": "mps" if torch.backends.mps.is_available() else "cpu"}
    (output_dir / "i3_revised_cluster_config_v1.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
    validation["output_hashes"] = {path.name: sha256_file(path) for path in output_dir.iterdir() if path.is_file() and path.name != "i3_revised_cluster_validation_v1.json"}
    (output_dir / "i3_revised_cluster_validation_v1.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = ["# Step I3.1 — Revised C-primary cluster-assisted review", "", "**Status: REVIEW SUPPORT ONLY — NO LEXICON DECISIONS**", "", f"- Eligible candidates: **{validation['candidate_count']}**", f"- Clusters including explicit noise: **{validation['cluster_count_including_noise']}**", f"- Representatives: **{validation['representative_count']}**", f"- Noise candidates: **{validation['noise_count']}**", f"- E5 model/revision: `{config['embedding']['model_name']}` / `{config['embedding']['model_revision']}`", f"- Clustering: DBSCAN, cosine, eps `{config['clustering']['eps']}`, min_samples `{config['clustering']['min_samples']}`, brute implementation", f"- Sampling seed: `{config['sampling']['seed']}`", "", "Only C-primary groups were clustered. A-only, B-only, ambiguous/conflicting, negative, and low-support groups remain outside the priority pool and are preserved in revised I3 artifacts. Every eligible candidate receives exactly one cluster or explicit noise assignment. Representatives are review aids, not approved lexicon entries.", "", "## Representative-selection rationale", "", "Each non-noise cluster contributes a deterministic medoid, up to two auxiliary score leaders, two deterministic seed-keyed random members, and a boundary member. Noise contributes its medoid/outlier. This supports human inspection of central, high-evidence, random, and boundary cases without making a lexical decision.", "", "## Stop condition", "", "Human review, lexicon entry selection, weighting, ID assignment, freeze, and evaluation were not performed."]
    (output_dir / "i3_revised_cluster_report_v1.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(validation, sort_keys=True))


if __name__ == "__main__":
    main()
