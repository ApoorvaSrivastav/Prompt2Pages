"""Step F5.1–F5.2 source-specific label-direction diagnostics.

This experiment uses only the frozen F3 embeddings and their F2 lineage. It
does not score chunks, create centroids for filtering, fit thresholds, or
modify any frozen artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SOURCES = ("GitHub", "LessWrong", "arXiv")
LABELS = ("teaches", "discusses")
EXPECTED_COUNTS = {
    "GitHub": {"teaches": 17, "discusses": 40},
    "LessWrong": {"teaches": 8, "discusses": 47},
    "arXiv": {"teaches": 63, "discusses": 202},
}
EXPECTED_SHAPE = (377, 384)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42


class F5Error(ValueError):
    """Raised when frozen F3/F2 inputs fail integrity validation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unit_normalize(vector: np.ndarray) -> tuple[np.ndarray, float]:
    magnitude = float(np.linalg.norm(vector))
    if not np.isfinite(magnitude) or magnitude <= 1e-12:
        raise F5Error("Cannot normalize a zero or non-finite vector")
    return vector / magnitude, magnitude


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        raise F5Error("Cosine is undefined for a zero vector")
    return float(np.dot(left, right) / (left_norm * right_norm))


def validate_f3_manifest_hash(manifest: dict[str, Any], embeddings_sha256: str) -> None:
    """Ensure the current F3 embedding file matches its recorded hash."""
    recorded = manifest.get("output_sha256", {}).get("embeddings")
    if recorded and recorded != embeddings_sha256:
        raise F5Error("F3 embedding bytes do not match the recorded manifest hash")


def validate_inputs(embeddings: np.ndarray, index: pd.DataFrame, f2: pd.DataFrame, manifest: dict[str, Any], embeddings_sha256: str | None = None) -> None:
    if embeddings.shape != EXPECTED_SHAPE or embeddings.dtype != np.float32:
        raise F5Error(f"Expected F3 embeddings {EXPECTED_SHAPE}/float32, got {embeddings.shape}/{embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise F5Error("F3 embeddings contain non-finite values")
    required = {"chunk_id", "document_id", "source", "human_label", "vector_row", "chunk_text_sha256"}
    missing = sorted(required - set(index.columns))
    if missing:
        raise F5Error(f"F3 index missing required columns: {missing}")
    if len(index) != EXPECTED_SHAPE[0] or not index.chunk_id.is_unique:
        raise F5Error("F3 index must contain 377 unique chunk IDs")
    if index.vector_row.tolist() != list(range(EXPECTED_SHAPE[0])):
        raise F5Error("F3 vector rows are not contiguous")
    if index[["document_id", "source", "human_label"]].isna().any().any():
        raise F5Error("F3 index has missing document, source, or human label values")
    if set(index.human_label) != set(LABELS):
        raise F5Error(f"Unexpected human labels: {sorted(set(index.human_label))}")
    if set(index.source) != set(SOURCES):
        raise F5Error(f"Unexpected source families: {sorted(set(index.source))}")
    observed = index.groupby(["source", "human_label"]).size().unstack(fill_value=0)
    for source in SOURCES:
        for label in LABELS:
            actual = int(observed.get(label, pd.Series(dtype=int)).get(source, 0))
            if actual != EXPECTED_COUNTS[source][label]:
                raise F5Error(f"Unexpected {source}/{label} count: {actual}")
    if len(f2) != EXPECTED_SHAPE[0] or not f2.chunk_id.is_unique:
        raise F5Error("F2 eligible dataset must contain 377 unique chunk IDs")
    if set(f2.chunk_id) != set(index.chunk_id):
        raise F5Error("F2 and F3 chunk ID sets differ")
    if "chunk_text" in f2.columns:
        f2_by_id = f2.set_index("chunk_id")
        for row in index.itertuples():
            expected_hash = hashlib.sha256(str(f2_by_id.loc[row.chunk_id, "chunk_text"]).encode("utf-8")).hexdigest()
            if expected_hash != row.chunk_text_sha256:
                raise F5Error(f"F3 text hash does not match authoritative F2 text for {row.chunk_id}")
    if embeddings_sha256 is not None:
        validate_f3_manifest_hash(manifest, embeddings_sha256)
    if manifest.get("f4_started", False) or manifest.get("step_g_started", False):
        raise F5Error("Frozen F3 manifest indicates a downstream step has started")


def document_label_representations(embeddings: np.ndarray, index: pd.DataFrame) -> pd.DataFrame:
    """Mean chunk vectors within each parent-document/source/label cell."""
    rows: list[dict[str, Any]] = []
    for (source, document_id, label), group in index.groupby(["source", "document_id", "human_label"], sort=True):
        vector_rows = group.vector_row.to_numpy(dtype=int)
        rows.append({
            "source": source,
            "document_id": document_id,
            "human_label": label,
            "chunk_count": len(group),
            "vector": embeddings[vector_rows].mean(axis=0),
        })
    return pd.DataFrame(rows)


def source_centroids_and_directions(document_vectors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    centroid_rows: list[dict[str, Any]] = []
    direction_rows: list[dict[str, Any]] = []
    centroids: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    for source in SOURCES:
        source_rows = document_vectors[document_vectors.source == source]
        label_vectors: dict[str, np.ndarray] = {}
        for label in LABELS:
            values = np.stack(source_rows[source_rows.human_label == label].vector.to_list())
            centroid = values.mean(axis=0)
            label_vectors[label] = centroid
            centroids.append(centroid)
            centroid_rows.append({"source": source, "human_label": label, "parent_document_count": len(values), "centroid_norm": float(np.linalg.norm(centroid))})
        direction_raw = label_vectors["teaches"] - label_vectors["discusses"]
        direction, magnitude = unit_normalize(direction_raw)
        directions.append(direction)
        direction_rows.append({
            "source": source,
            "teaches_parent_documents": int((source_rows.human_label == "teaches").sum()),
            "discusses_parent_documents": int((source_rows.human_label == "discusses").sum()),
            "direction_magnitude": magnitude,
        })
    return pd.DataFrame(centroid_rows), pd.DataFrame(direction_rows), np.asarray(centroids, dtype="float32"), np.asarray(directions, dtype="float32")


def pairwise_direction_results(directions: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, Any]] = []
    matrix = np.eye(len(SOURCES), dtype="float32")
    for left in range(len(SOURCES)):
        for right in range(left + 1, len(SOURCES)):
            value = cosine(directions[left], directions[right])
            matrix[left, right] = matrix[right, left] = value
            rows.append({"source_a": SOURCES[left], "source_b": SOURCES[right], "cosine_similarity": value, "angle_degrees": float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))})
    return pd.DataFrame(rows), matrix


def _bootstrap_direction(document_vectors: pd.DataFrame, sampled_documents: list[Any]) -> tuple[np.ndarray, float] | None:
    sampled_rows: list[dict[str, Any]] = []
    for occurrence, document_id in enumerate(sampled_documents):
        doc_rows = document_vectors[document_vectors.document_id == document_id]
        for row in doc_rows.itertuples():
            sampled_rows.append({"source": row.source, "document_id": f"{row.document_id}__rep{occurrence}", "human_label": row.human_label, "vector": row.vector})
    sampled = pd.DataFrame(sampled_rows)
    if set(sampled.human_label) != set(LABELS):
        return None
    label_means = {label: np.stack(sampled[sampled.human_label == label].vector.to_list()).mean(axis=0) for label in LABELS}
    try:
        return unit_normalize(label_means["teaches"] - label_means["discusses"])
    except F5Error:
        return None


def bootstrap_results(document_vectors: pd.DataFrame, full_directions: np.ndarray, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    invalid_by_source = {source: 0 for source in SOURCES}
    for replicate in range(replicates):
        directions: dict[str, tuple[np.ndarray, float] | None] = {}
        for source_index, source in enumerate(SOURCES):
            source_docs = sorted(document_vectors[document_vectors.source == source].document_id.unique().tolist())
            sampled = rng.choice(source_docs, size=len(source_docs), replace=True).tolist()
            result = _bootstrap_direction(document_vectors[document_vectors.source == source], sampled)
            directions[source] = result
            if result is None:
                invalid_by_source[source] += 1
        for source_index, source in enumerate(SOURCES):
            result = directions[source]
            rows.append({"replicate": replicate, "source": source, "direction_magnitude": result[1] if result else np.nan, "stability_to_full_direction": cosine(result[0], full_directions[source_index]) if result else np.nan, "valid": result is not None})
        for left in range(len(SOURCES)):
            for right in range(left + 1, len(SOURCES)):
                left_result, right_result = directions[SOURCES[left]], directions[SOURCES[right]]
                rows.append({"replicate": replicate, "source": f"{SOURCES[left]}__{SOURCES[right]}", "direction_magnitude": np.nan, "stability_to_full_direction": cosine(left_result[0], right_result[0]) if left_result and right_result else np.nan, "valid": bool(left_result and right_result)})
    result_frame = pd.DataFrame(rows)
    summary: dict[str, Any] = {"replicates_requested": replicates, "seed": seed, "invalid_direction_replicates_by_source": invalid_by_source, "pairs": {}}
    for source in SOURCES:
        values = result_frame[(result_frame.source == source) & result_frame.valid]
        summary[source] = {"valid_replicates": int(len(values)), "median_direction_magnitude": float(values.direction_magnitude.median()), "direction_magnitude_percentile_2_5": float(values.direction_magnitude.quantile(0.025)), "direction_magnitude_percentile_97_5": float(values.direction_magnitude.quantile(0.975)), "median_stability_to_full_direction": float(values.stability_to_full_direction.median()), "stability_percentile_2_5": float(values.stability_to_full_direction.quantile(0.025)), "stability_percentile_97_5": float(values.stability_to_full_direction.quantile(0.975))}
    for left in range(len(SOURCES)):
        for right in range(left + 1, len(SOURCES)):
            key = f"{SOURCES[left]}__{SOURCES[right]}"
            values = result_frame[(result_frame.source == key) & result_frame.valid].stability_to_full_direction
            summary["pairs"][key] = {"valid_replicates": int(len(values)), "median_cosine": float(values.median()), "cosine_percentile_2_5": float(values.quantile(0.025)), "cosine_percentile_97_5": float(values.quantile(0.975)), "fraction_positive": float((values > 0).mean()), "fraction_negative": float((values < 0).mean())}
    return result_frame, summary


def support_report(index: pd.DataFrame, document_vectors: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {"overall_unique_parent_documents": int(index.document_id.nunique()), "documents_contributing_to_both_labels": int(index.groupby("document_id").human_label.nunique().eq(2).sum()), "by_source": {}}
    for source in SOURCES:
        source_frame = index[index.source == source]
        result["by_source"][source] = {"chunks": {label: int((source_frame.human_label == label).sum()) for label in LABELS}, "unique_parent_documents": {label: int(source_frame[source_frame.human_label == label].document_id.nunique()) for label in LABELS}, "documents_with_both_labels": int(source_frame.groupby("document_id").human_label.nunique().eq(2).sum())}
    return result


def run(root: Path) -> dict[str, Any]:
    f3_dir = root / "data/embeddings/step_f"
    f2_path = root / "data/processed/step_f/eligible_seed_chunks.parquet"
    embeddings_path = f3_dir / "seed_chunks_e5_small_v2.npy"
    index_path = f3_dir / "seed_embedding_index.parquet"
    manifest_path = f3_dir / "seed_embedding_manifest.json"
    out = root / "data/analysis/step_f5"
    report_path = root / "reports/step_f5_source_direction_analysis.md"
    out.mkdir(parents=True, exist_ok=True)
    embeddings = np.load(embeddings_path, allow_pickle=False)
    index = pd.read_parquet(index_path)
    f2 = pd.read_parquet(f2_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_inputs(embeddings, index, f2, manifest, embeddings_sha256=sha256_file(embeddings_path))
    document_vectors = document_label_representations(embeddings, index)
    centroid_index, direction_index, centroid_matrix, directions = source_centroids_and_directions(document_vectors)
    pairwise, pairwise_matrix = pairwise_direction_results(directions)
    bootstraps, bootstrap_summary = bootstrap_results(document_vectors, directions)
    support = support_report(index, document_vectors)

    centroid_matrix_path = out / "source_centroids.npy"
    direction_matrix_path = out / "source_label_directions.npy"
    np.save(centroid_matrix_path, centroid_matrix, allow_pickle=False)
    np.save(direction_matrix_path, directions, allow_pickle=False)
    centroid_index.to_parquet(out / "source_centroid_index.parquet", index=False)
    direction_index.to_parquet(out / "source_direction_index.parquet", index=False)
    pairwise.to_parquet(out / "direction_pairwise_cosines.parquet", index=False)
    np.save(out / "direction_pairwise_cosine_matrix.npy", pairwise_matrix, allow_pickle=False)
    bootstraps.to_parquet(out / "direction_bootstrap_replicates.parquet", index=False)
    (out / "direction_bootstrap_summary.json").write_text(json.dumps(bootstrap_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "sample_support.json").write_text(json.dumps(support, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = [
        "# Step F5.1–F5.2 — Source-Specific Label Direction and Stability Analysis", "", f"Generated: {datetime.now(UTC).isoformat()}", "", "## Scope", "", "Diagnostic-only analysis of frozen F3 embeddings. No scoring function, source projection, centroid-based filter, threshold, LEACE, INLP, Step G artifact, or Step H dataset was used.", "", "## Input validation", "", f"- F3 rows/dimensions: {embeddings.shape}; dtype: `{embeddings.dtype}`.", f"- F3 embeddings SHA-256: `{sha256_file(embeddings_path)}`; F3 index SHA-256: `{sha256_file(index_path)}`; F3 manifest SHA-256: `{sha256_file(manifest_path)}`; F2 SHA-256: `{sha256_file(f2_path)}`.", "- All chunk IDs are unique and map one-to-one to vector rows; all sources, labels, document IDs, and text hashes are present.", "", "## Sample support", "", "| Source | Teaches chunks | Discusses chunks | Teaches documents | Discusses documents | Documents with both labels |", "|---|---:|---:|---:|---:|---:|",
    ]
    for source in SOURCES:
        values = support["by_source"][source]
        report.append(f"| {source} | {values['chunks']['teaches']} | {values['chunks']['discusses']} | {values['unique_parent_documents']['teaches']} | {values['unique_parent_documents']['discusses']} | {values['documents_with_both_labels']} |")
    report += [f"", f"Overall unique parent documents: {support['overall_unique_parent_documents']}; documents contributing to both labels: {support['documents_contributing_to_both_labels']}.", "Document-level counts, not chunk counts, are the effective independent support for the bootstrap.", "", "## Centroid and direction method", "", "For each source and label, chunk embeddings were first averaged within each parent document. The source/label centroid is the mean of those document representations. The direction is `normalize(teaches_centroid - discusses_centroid)`. Centroids and directions are stored separately.", "", "| Source | Teaches documents | Discusses documents | Raw direction magnitude |", "|---|---:|---:|---:|",
    ]
    for row in direction_index.itertuples():
        report.append(f"| {row.source} | {row.teaches_parent_documents} | {row.discusses_parent_documents} | {row.direction_magnitude:.8f} |")
    report += ["", "## Pairwise directional consistency", "", "| Source pair | Cosine similarity | Angle (degrees) |", "|---|---:|---:|"]
    for row in pairwise.itertuples():
        report.append(f"| {row.source_a} / {row.source_b} | {row.cosine_similarity:.8f} | {row.angle_degrees:.4f} |")
    report += ["", "Interpretation uses the observed values only: positive cosine indicates broad alignment, values near zero indicate orthogonality, and negative values indicate opposing directions. No pass/fail threshold was imposed.", "", "## Parent-document bootstrap", "", f"{BOOTSTRAP_REPLICATES} replicates; seed `{BOOTSTRAP_SEED}`; documents resampled with replacement within source; every chunk belonging to a sampled document was retained, including documents containing both labels. Invalid replicates were recorded rather than repaired.", "", "| Source | Invalid | Direction magnitude median [2.5%, 97.5%] | Stability to full direction median [2.5%, 97.5%] |", "|---|---:|---|---|"]
    for source in SOURCES:
        values = bootstrap_summary[source]
        report.append(f"| {source} | {bootstrap_summary['invalid_direction_replicates_by_source'][source]} | {values['median_direction_magnitude']:.8f} [{values['direction_magnitude_percentile_2_5']:.8f}, {values['direction_magnitude_percentile_97_5']:.8f}] | {values['median_stability_to_full_direction']:.8f} [{values['stability_percentile_2_5']:.8f}, {values['stability_percentile_97_5']:.8f}] |")
    report += ["", "| Source pair | Valid | Median bootstrap cosine [2.5%, 97.5%] | Positive fraction | Negative fraction |", "|---|---:|---|---:|---:|"]
    for pair, values in bootstrap_summary["pairs"].items():
        report.append(f"| {pair.replace('__', ' / ')} | {values['valid_replicates']} | {values['median_cosine']:.8f} [{values['cosine_percentile_2_5']:.8f}, {values['cosine_percentile_97_5']:.8f}] | {values['fraction_positive']:.6f} | {values['fraction_negative']:.6f} |")
    report += ["", "## Interpretation", "", "The direction estimates should be interpreted jointly with parent-document support and bootstrap intervals. LessWrong has only eight teaches chunks and its document-level support is therefore especially limited. A wide interval or low stability for LessWrong is evidence of uncertainty from small independent support, not by itself evidence of a genuine source-label interaction.", "", "No automatic source-subspace removal or correction is recommended by this diagnostic. The result is intended to determine whether later F5 analysis needs additional investigation.", "", "## Reproducibility", "", f"Python `{platform.python_version()}`; NumPy `{importlib.metadata.version('numpy')}`; pandas `{importlib.metadata.version('pandas')}`.", "", "## Final interpretation", "", "INCONCLUSIVE — source-direction stability must be judged with the parent-document support and bootstrap intervals above; this report does not authorize later scoring or filtering.", ""]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest_out = {
        "step": "F5.1-F5.2", "status": "completed", "generated_at": datetime.now(UTC).isoformat(), "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "inputs": {"f2": str(f2_path.relative_to(root)), "f3_embeddings": str(embeddings_path.relative_to(root)), "f3_index": str(index_path.relative_to(root)), "f3_manifest": str(manifest_path.relative_to(root))},
        "input_sha256": {"f2": sha256_file(f2_path), "f3_embeddings": sha256_file(embeddings_path), "f3_index": sha256_file(index_path), "f3_manifest": sha256_file(manifest_path)},
        "aggregation": "mean chunks within parent document and label, then mean parent-document representations within source and label",
        "parent_document_column": "document_id", "source_column": "source", "label_column": "human_label", "embedding_model": manifest.get("model_name", "intfloat/e5-small-v2"), "embedding_revision": manifest.get("model_revision", "ffb93f3bd4047442299a41ebb6fa998a38507c52"),
        "support": support, "outputs": {},
    }
    for path in [centroid_matrix_path, direction_matrix_path, out / "source_centroid_index.parquet", out / "source_direction_index.parquet", out / "direction_pairwise_cosines.parquet", out / "direction_pairwise_cosine_matrix.npy", out / "direction_bootstrap_replicates.parquet", out / "direction_bootstrap_summary.json", out / "sample_support.json", report_path]:
        manifest_out["outputs"][str(path.relative_to(root))] = sha256_file(path)
    (out / "step_f5_direction_analysis_manifest.json").write_text(json.dumps(manifest_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"report": report_path, "pairwise": pairwise, "bootstrap_summary": bootstrap_summary, "support": support}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step F5.1-F5.2 source-direction diagnostics")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = run(args.root.resolve())
    print(json.dumps({"status": "completed", "report": str(result["report"]), "pairwise": result["pairwise"].to_dict(orient="records"), "invalid": result["bootstrap_summary"]["invalid_direction_replicates_by_source"]}, sort_keys=True))


if __name__ == "__main__":
    main()
