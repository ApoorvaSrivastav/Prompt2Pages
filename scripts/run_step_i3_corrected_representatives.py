"""Create additive corrected I3.1 representatives without changing clustering."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from prompt2pages.data.step_i3_clusters import select_representatives_c_primary

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str) -> Path:
    return ROOT / value


def _verify_inputs(config: dict[str, Any]) -> tuple[dict[str, Path], dict[str, str]]:
    inputs = config["inputs"]
    paths = {key: _resolve(value) for key, value in inputs.items() if key != "expected_hashes"}
    actual = {key: sha256_file(path) for key, path in paths.items()}
    for key, expected in inputs["expected_hashes"].items():
        if actual[key] != expected:
            raise ValueError(f"frozen I3.1 input hash mismatch for {key}: {actual[key]}")
    return paths, actual


def _verify_cluster_inputs(assignments: pd.DataFrame, metadata: pd.DataFrame, original: pd.DataFrame, embeddings: np.ndarray) -> None:
    if assignments["term_id"].duplicated().any():
        raise ValueError("I3.1 assignments contain duplicate candidate IDs")
    if len(assignments) != 1633 or len(set(assignments["term_id"])) != 1633:
        raise ValueError("I3.1 assignments do not contain exactly 1,633 unique candidates")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(assignments):
        raise ValueError("I3.1 embedding rows do not match assignments")
    if metadata["cluster_id"].duplicated().any():
        raise ValueError("I3.1 metadata contains duplicate cluster IDs")
    assignment_clusters = set(assignments["cluster_id"])
    if set(metadata["cluster_id"]) != assignment_clusters:
        raise ValueError("metadata and assignment cluster IDs differ")
    expected_sizes = assignments.groupby("cluster_id").size().sort_index()
    actual_sizes = metadata.set_index("cluster_id")["member_count"].sort_index()
    if not expected_sizes.equals(actual_sizes.astype(expected_sizes.dtype)):
        raise ValueError("metadata cluster sizes differ from assignments")
    if original["term_id"].duplicated().any():
        raise ValueError("historical representatives contain duplicate candidate IDs")
    if len(original) != 48 or original.groupby("cluster_id").size().ne(6).any():
        raise ValueError("historical representatives are not 48 rows with six per cluster")
    if set(original["term_id"]).difference(set(assignments["term_id"])):
        raise ValueError("historical representative is outside the assignment population")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step-i3-corrected-representatives.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths, input_hashes = _verify_inputs(config)
    assignments = pd.read_parquet(paths["assignments"])
    metadata = pd.read_parquet(paths["metadata"])
    original = pd.read_csv(paths["original_representatives"])
    embeddings = np.load(paths["embeddings"], allow_pickle=False)
    _verify_cluster_inputs(assignments, metadata, original, embeddings)

    representatives = select_representatives_c_primary(
        assignments,
        embeddings,
        int(config["sampling"]["seed"]),
        int(config["selection"]["random_members_per_cluster"]),
    )
    if len(representatives) != 48 or representatives["term_id"].duplicated().any():
        raise ValueError("corrected selection did not produce 48 distinct representatives")
    if representatives.groupby("cluster_id").size().ne(6).any():
        raise ValueError("corrected selection did not produce six representatives per cluster")
    if set(representatives["term_id"]).difference(set(assignments["term_id"])):
        raise ValueError("corrected representative is outside the assignment population")

    # Carry the complete assignment row through to the corrected artifact; this
    # preserves all A/B/C evidence, support, classification, and provenance refs.
    evidence = assignments.merge(representatives, on=["term_id", "cluster_id"], how="inner", validate="one_to_one")
    if len(evidence) != len(representatives):
        raise ValueError("corrected representatives lost candidate evidence")

    output_dir = _resolve(config["outputs"]["directory"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite corrected representative artifacts: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "i3_revised_cluster_representatives_v2_corrected.csv"
    output_parquet = output_dir / "i3_revised_cluster_representatives_v2_corrected.parquet"
    evidence.to_csv(output_csv, index=False)
    evidence.to_parquet(output_parquet, index=False)

    validation: dict[str, Any] = {
        "status": "PASS",
        "method": "C-primary corrected I3.1 representative selection",
        "input_hashes": input_hashes,
        "superseded_artifact": str(paths["original_representatives"].relative_to(ROOT)),
        "superseded_artifact_sha256": input_hashes["original_representatives"],
        "candidate_count": int(len(assignments)),
        "cluster_count": int(assignments["cluster_id"].nunique()),
        "representative_count": int(len(evidence)),
        "representatives_per_cluster": {str(k): int(v) for k, v in evidence.groupby("cluster_id").size().sort_index().items()},
        "representative_ids_by_cluster": {str(k): sorted(map(str, v["term_id"].tolist())) for k, v in evidence.groupby("cluster_id", sort=True)},
        "selection": config["selection"],
        "seed": int(config["sampling"]["seed"]),
        "cluster_assignments_unchanged": True,
        "embeddings_unchanged": True,
        "cluster_metadata_unchanged": True,
        "historical_representatives_unchanged": sha256_file(paths["original_representatives"]) == input_hashes["original_representatives"],
        "evaluation_slice_accessed": False,
        "evidence_columns_preserved": [column for column in assignments.columns if column in evidence.columns],
    }
    output_hashes = {path.name: sha256_file(path) for path in (output_csv, output_parquet)}
    validation["output_hashes"] = output_hashes
    config_path = output_dir / "i3_revised_corrected_representative_selection_config_v1.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    validation_path = output_dir / "i3_revised_corrected_representative_validation_v1.json"
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = dict(validation)
    manifest["config_hash"] = sha256_file(config_path)
    manifest_path = output_dir / "i3_revised_corrected_representative_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = [
        "# Corrected I3.1 representative selection",
        "",
        "**Status: PASS — corrected representative selection only; no lexicon decision**",
        "",
        "The historical I3.1 selector is superseded for representative ranking because it compared raw A/B scores. This additive run preserves the existing eight clusters, embeddings, seed, medoid semantics, random semantics, and boundary semantics.",
        "",
        "## Corrected method",
        "",
        "- Score leaders rank by descending `contrast_c_score` only.",
        "- Equal C scores use descending stable candidate ID.",
        "- Missing or non-finite C scores fail validation.",
        "- A/B scores and support counts are not ranking or tie-break fields.",
        "- Role overlap is filled by the next eligible candidate under the same role rule; all six representatives per cluster are distinct.",
        "",
        f"- Corrected representatives: **{len(evidence)}** across **{assignments['cluster_id'].nunique()}** clusters.",
        "- Human review, I4 sampling, lexicon IDs, weights, and freeze were not performed.",
        "",
        "## Input and output hashes",
        "",
        *[f"- `{key}`: `{value}`" for key, value in input_hashes.items()],
        *[f"- `{key}`: `{value}`" for key, value in output_hashes.items()],
    ]
    (output_dir / "i3_revised_corrected_representative_report_v1.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
