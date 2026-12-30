"""Diagnostic inspection of the frozen Step F3 seed embedding space.

This module is deliberately diagnostic-only. It reads F2/F3 artifacts, creates
projections and neighbour tables, and never changes annotations, embeddings,
centroids, thresholds, or downstream datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances


EXPECTED_COUNT = 377
EXPECTED_DIMENSION = 384
EXPECTED_LABEL_COUNTS = {"teaches": 88, "discusses": 289}
RANDOM_SEED = 42
UMAP_PARAMS = {
    "n_components": 2,
    "n_neighbors": 15,
    "min_dist": 0.1,
    "metric": "cosine",
    "random_state": RANDOM_SEED,
    "init": "spectral",
}
NEIGHBOUR_SAMPLE_SIZE = 10
NEIGHBOUR_COUNT = 5
NEAR_DUPLICATE_THRESHOLD = 0.98


class InspectionError(ValueError):
    """Raised when frozen F2/F3 inputs fail integrity checks."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_inputs(
    embeddings: np.ndarray,
    index: pd.DataFrame,
    f2: pd.DataFrame,
    f3_manifest: dict[str, Any] | None = None,
    expected_count: int = EXPECTED_COUNT,
    expected_dimension: int = EXPECTED_DIMENSION,
    expected_label_counts: dict[str, int] = EXPECTED_LABEL_COUNTS,
) -> None:
    """Validate the frozen F2/F3 join without modifying either artifact."""
    if embeddings.shape != (expected_count, expected_dimension):
        raise InspectionError(f"Expected {(expected_count, expected_dimension)}, got {embeddings.shape}")
    if embeddings.dtype != np.float32:
        raise InspectionError(f"Expected float32 embeddings, got {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise InspectionError("Embeddings contain non-finite values")
    required_index = {"chunk_id", "human_label", "chunk_text_sha256", "vector_row"}
    if not required_index.issubset(index.columns):
        raise InspectionError(f"F3 index is missing {sorted(required_index - set(index.columns))}")
    if len(index) != expected_count or not index["chunk_id"].is_unique:
        raise InspectionError(f"F3 index must contain {expected_count} unique rows")
    if len(f2) != expected_count or not f2["chunk_id"].is_unique:
        raise InspectionError(f"F2 input must contain {expected_count} unique rows")
    if index["vector_row"].tolist() != list(range(expected_count)):
        raise InspectionError("F3 vector_row values are not contiguous")
    if index["human_label"].value_counts().to_dict() != expected_label_counts:
        raise InspectionError(f"Unexpected labels: {index['human_label'].value_counts().to_dict()}")
    f2_by_id = f2.set_index("chunk_id")
    if set(index["chunk_id"]) != set(f2["chunk_id"]):
        raise InspectionError("F2 and F3 chunk ID sets differ")
    for row in index.itertuples():
        text = str(f2_by_id.loc[row.chunk_id, "chunk_text"])
        if sha256_text(text) != row.chunk_text_sha256:
            raise InspectionError(f"Text hash mismatch for {row.chunk_id}")
    if f3_manifest is not None:
        if f3_manifest.get("f4_started", False):
            raise InspectionError("F3 manifest already indicates F4 started")


def compute_pca(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic two-component PCA coordinates and variance ratios."""
    model = PCA(n_components=2, svd_solver="full")
    coordinates = model.fit_transform(embeddings)
    return coordinates, model.explained_variance_ratio_


def compute_umap(embeddings: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the fixed exploratory UMAP projection and recorded parameters."""
    import umap

    model = umap.UMAP(**UMAP_PARAMS)
    coordinates = model.fit_transform(embeddings)
    return coordinates, {**UMAP_PARAMS, "umap_version": importlib.metadata.version("umap-learn")}


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity on the original embedding dimensions."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.clip(norms, 1e-12, None)
    return normalized @ normalized.T


def sample_indices(labels: pd.Series, sample_size: int = NEIGHBOUR_SAMPLE_SIZE) -> list[int]:
    rng = np.random.default_rng(RANDOM_SEED)
    selected: list[int] = []
    for label in ("teaches", "discusses"):
        candidates = np.flatnonzero(labels.to_numpy() == label)
        selected.extend(sorted(rng.choice(candidates, size=min(sample_size, len(candidates)), replace=False).tolist()))
    return selected


def build_nearest_neighbours(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    sample_size: int = NEIGHBOUR_SAMPLE_SIZE,
    neighbour_count: int = NEIGHBOUR_COUNT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build sampled same-label, opposite-label, and nearest-neighbour records."""
    similarities = cosine_similarity_matrix(embeddings)
    ids = metadata["chunk_id"].tolist()
    labels = metadata["human_label"].tolist()
    sampled = sample_indices(metadata["human_label"], sample_size)
    rows: list[dict[str, Any]] = []
    for query_idx in sampled:
        for relation, predicate in (("same_label", lambda n: labels[n] == labels[query_idx]), ("opposite_label", lambda n: labels[n] != labels[query_idx])):
            candidates = [n for n in np.argsort(-similarities[query_idx]) if n != query_idx and predicate(int(n))][:neighbour_count]
            for rank, neighbour_idx in enumerate(candidates, start=1):
                rows.append({
                    "query_chunk_id": ids[query_idx], "query_label": labels[query_idx],
                    "query_source": metadata.iloc[query_idx].get("source", ""),
                    "query_text": metadata.iloc[query_idx].get("chunk_text", ""),
                    "neighbour_chunk_id": ids[neighbour_idx], "neighbour_label": labels[neighbour_idx],
                    "neighbour_source": metadata.iloc[neighbour_idx].get("source", ""),
                    "neighbour_text": metadata.iloc[neighbour_idx].get("chunk_text", ""),
                    "relation": relation, "rank": rank,
                    "cosine_similarity": float(similarities[query_idx, neighbour_idx]),
                })
    neighbours = pd.DataFrame(rows)
    same = neighbours[neighbours["relation"] == "same_label"].copy()
    opposite = neighbours[neighbours["relation"] == "opposite_label"].copy()
    return neighbours, same, opposite


def duplicate_diagnostics(metadata: pd.DataFrame, embeddings: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return exact duplicate groups, near-duplicate pairs, and isolated rows."""
    exact_rows: list[dict[str, Any]] = []
    for group_id, (text_hash, group) in enumerate(metadata.groupby("chunk_text_sha256", sort=True), start=1):
        if len(group) > 1:
            for row in group.itertuples():
                exact_rows.append({"group_id": group_id, "chunk_id": row.chunk_id, "human_label": row.human_label, "source": getattr(row, "source", ""), "chunk_text_sha256": text_hash, "similarity_rule": "exact UTF-8 text hash"})
    exact = pd.DataFrame(exact_rows)
    similarities = cosine_similarity_matrix(embeddings)
    near_rows: list[dict[str, Any]] = []
    for left in range(len(metadata)):
        for right in range(left + 1, len(metadata)):
            if similarities[left, right] >= NEAR_DUPLICATE_THRESHOLD and metadata.iloc[left].chunk_text_sha256 != metadata.iloc[right].chunk_text_sha256:
                near_rows.append({"chunk_id_a": metadata.iloc[left].chunk_id, "chunk_id_b": metadata.iloc[right].chunk_id, "label_a": metadata.iloc[left].human_label, "label_b": metadata.iloc[right].human_label, "source_a": metadata.iloc[left].get("source", ""), "source_b": metadata.iloc[right].get("source", ""), "cosine_similarity": float(similarities[left, right]), "criterion": f"cosine >= {NEAR_DUPLICATE_THRESHOLD} and distinct text hashes"})
    near = pd.DataFrame(near_rows)
    nearest = similarities.copy()
    np.fill_diagonal(nearest, -np.inf)
    nearest_scores = nearest.max(axis=1)
    q1, q3 = np.percentile(nearest_scores, [25, 75])
    threshold = float(q1 - 1.5 * (q3 - q1))
    isolated_rows = []
    for idx, score in enumerate(nearest_scores):
        if score < threshold:
            isolated_rows.append({"chunk_id": metadata.iloc[idx].chunk_id, "human_label": metadata.iloc[idx].human_label, "source": metadata.iloc[idx].get("source", ""), "chunk_text": metadata.iloc[idx].get("chunk_text", ""), "nearest_similarity": float(score), "isolation_threshold": threshold, "rule": "nearest-neighbour similarity < Q1 - 1.5*IQR"})
    isolated_columns = ["chunk_id", "human_label", "source", "chunk_text", "nearest_similarity", "isolation_threshold", "rule"]
    return exact, near, pd.DataFrame(isolated_rows, columns=isolated_columns)


def _write_plot(path: Path, coordinates: np.ndarray, metadata: pd.DataFrame, hue: str, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    values = metadata[hue].fillna("missing").astype(str)
    categories = sorted(values.unique())
    cmap = plt.get_cmap("tab10")
    for position, category in enumerate(categories):
        mask = values.to_numpy() == category
        ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=22, alpha=0.78, label=category, color=cmap(position % 10))
    ax.set_title(title)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.legend(title=hue)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _escape(value: Any, limit: int = 500) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _markdown_neighbour_table(frame: pd.DataFrame, limit: int = 10) -> str:
    if frame.empty:
        return "No records met the requested diagnostic selection."
    lines = ["| Query | Label | Neighbour | Similarity | Query text | Neighbour text |", "|---|---|---|---:|---|---|"]
    for row in frame.head(limit).itertuples():
        lines.append(f"| `{row.query_chunk_id}` | {row.query_label} | `{row.neighbour_chunk_id}` | {row.cosine_similarity:.6f} | {_escape(row.query_text)} | {_escape(row.neighbour_text)} |")
    return "\n".join(lines)


def run_inspection(root: Path) -> dict[str, Any]:
    f2_path = root / "data/processed/step_f/eligible_seed_chunks.parquet"
    f3_dir = root / "data/embeddings/step_f"
    embeddings_path = f3_dir / "seed_chunks_e5_small_v2.npy"
    index_path = f3_dir / "seed_embedding_index.parquet"
    manifest_path = f3_dir / "seed_embedding_manifest.json"
    figure_dir = root / "figures/step_f"
    report_path = root / "reports/step_f_seed_embedding_inspection.md"
    output_dir = f3_dir
    embeddings = np.load(embeddings_path, allow_pickle=False)
    index = pd.read_parquet(index_path)
    f2 = pd.read_parquet(f2_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_inputs(embeddings, index, f2, manifest)
    f2_metadata = f2.set_index("chunk_id").loc[index["chunk_id"]].reset_index()
    metadata = index.copy()
    for column in ("chunk_text", "source", "source_id", "document_id", "section_path", "heading"):
        if column in f2_metadata.columns:
            metadata[column] = f2_metadata[column].to_numpy()
    metadata["source"] = metadata.get("source", pd.Series(["unknown"] * len(metadata))).fillna("unknown").astype(str)

    pca_coordinates, pca_variance = compute_pca(embeddings)
    umap_coordinates, umap_parameters = compute_umap(embeddings)
    pca_frame = metadata[["chunk_id", "human_label", "source", "source_id", "document_id", "chunk_text_sha256"]].copy()
    pca_frame["PC1"], pca_frame["PC2"] = pca_coordinates[:, 0], pca_coordinates[:, 1]
    umap_frame = pca_frame.drop(columns=["PC1", "PC2"]).copy()
    umap_frame["UMAP1"], umap_frame["UMAP2"] = umap_coordinates[:, 0], umap_coordinates[:, 1]
    output_dir.mkdir(parents=True, exist_ok=True)
    pca_frame.to_parquet(output_dir / "seed_embedding_pca_coordinates.parquet", index=False)
    umap_frame.to_parquet(output_dir / "seed_embedding_umap_coordinates.parquet", index=False)
    _write_plot(figure_dir / "seed_embeddings_pca_by_label.png", pca_coordinates, metadata, "human_label", "Step F seed embeddings — PCA by human label")
    _write_plot(figure_dir / "seed_embeddings_umap_by_label.png", umap_coordinates, metadata, "human_label", "Step F seed embeddings — UMAP by human label")
    _write_plot(figure_dir / "seed_embeddings_pca_by_source.png", pca_coordinates, metadata, "source", "Step F seed embeddings — PCA by source")
    _write_plot(figure_dir / "seed_embeddings_umap_by_source.png", umap_coordinates, metadata, "source", "Step F seed embeddings — UMAP by source")

    neighbours, same, opposite = build_nearest_neighbours(embeddings, metadata)
    exact, near, isolated = duplicate_diagnostics(metadata, embeddings)
    neighbours.to_parquet(output_dir / "seed_embedding_nearest_neighbors.parquet", index=False)
    exact_output = exact.copy()
    if not exact_output.empty:
        exact_output["record_type"] = "exact_duplicate"
    else:
        exact_output = pd.DataFrame(columns=["record_type", "group_id", "chunk_id", "human_label", "source", "chunk_text_sha256", "similarity_rule"])
    near_output = near.copy()
    if not near_output.empty:
        near_output["record_type"] = "near_duplicate_pair"
    else:
        near_output = pd.DataFrame(columns=["record_type", "chunk_id_a", "chunk_id_b", "label_a", "label_b", "source_a", "source_b", "cosine_similarity", "criterion"])
    duplicate_groups = pd.concat([exact_output, near_output], ignore_index=True, sort=False)
    duplicate_groups.to_parquet(output_dir / "seed_embedding_duplicate_groups.parquet", index=False)

    source_table = metadata.groupby(["source", "human_label"]).size().unstack(fill_value=0).reindex(columns=["teaches", "discusses"], fill_value=0)
    source_table["Total"] = source_table.sum(axis=1)
    source_table = source_table.reset_index()
    same_scores = same["cosine_similarity"].to_numpy() if not same.empty else np.array([])
    opposite_scores = opposite["cosine_similarity"].to_numpy() if not opposite.empty else np.array([])
    all_similarities = cosine_similarity_matrix(embeddings)
    np.fill_diagonal(all_similarities, -np.inf)
    nearest_scores = all_similarities.max(axis=1)
    overlap_candidates = opposite.sort_values("cosine_similarity", ascending=False).drop_duplicates("query_chunk_id")
    report_lines = [
        "# Step F4 — Seed Embedding Representation Inspection", "", f"Generated: {datetime.now(UTC).isoformat()}", "", 
        "## Scope and integrity", "", "This is a diagnostic inspection of the frozen F3 embeddings. It does not modify F2/F3 artifacts, annotations, embeddings, centroids, thresholds, or downstream datasets. Step H datasets were not loaded or used.", "", 
        f"- Input rows: {len(index)}; dimensions: {embeddings.shape[1]}; dtype: `{embeddings.dtype}`.",
        f"- Labels: `teaches={int((index.human_label == 'teaches').sum())}`, `discusses={int((index.human_label == 'discusses').sum())}`.",
        f"- Input embedding SHA-256: `{sha256_file(embeddings_path)}`.", f"- Input F2 SHA-256: `{sha256_file(f2_path)}`.",
        "", "## PCA", "", f"Explained variance ratios: PC1 `{pca_variance[0]:.8f}`, PC2 `{pca_variance[1]:.8f}`; total `{pca_variance.sum():.8f}`.", "", "Observation: the PCA plot is an exploratory view of global variance. Any apparent mixing or separation is not evidence of classification performance.", "", "## UMAP", "", f"Parameters: `{json.dumps(umap_parameters, sort_keys=True)}`.", "", "Observation: UMAP is a nonlinear exploratory visualization; visual blobs should not be treated as quantitative separability evidence.", "", "## Source-wise distribution", "", "| Source | Teaches | Discusses | Total |", "|---|---:|---:|---:|",
    ]
    for row in source_table.itertuples(index=False):
        report_lines.append(f"| {_escape(row.source)} | {int(row.teaches)} | {int(row.discusses)} | {int(row.Total)} |")
    report_lines += ["", "The source plots show whether apparent regions coincide with source identity. Source association is a possible confound, not a causal explanation.", "", "## Nearest-neighbour diagnostics", "", f"Original-space cosine similarity; deterministic sample seed `{RANDOM_SEED}`, `{NEIGHBOUR_SAMPLE_SIZE}` queries per label, five neighbours per relation.", "", f"- Same-label similarities: n={len(same_scores)}, mean={same_scores.mean():.6f}, median={np.median(same_scores):.6f}, min={same_scores.min():.6f}, max={same_scores.max():.6f}." if len(same_scores) else "- Same-label similarities: no records.", f"- Cross-label similarities: n={len(opposite_scores)}, mean={opposite_scores.mean():.6f}, median={np.median(opposite_scores):.6f}, min={opposite_scores.min():.6f}, max={opposite_scores.max():.6f}." if len(opposite_scores) else "- Cross-label similarities: no records.", "", "### Sampled same-label neighbours", "", _markdown_neighbour_table(same), "", "### Sampled cross-label neighbours", "", _markdown_neighbour_table(opposite), "", "### Boundary / overlap candidates", "", _markdown_neighbour_table(overlap_candidates), "", "These examples are diagnostic candidates only. They were not relabelled and no classifier or threshold was fitted.", "", "## Duplicate and isolation diagnostics", "", f"- Exact duplicate groups: {int(exact.group_id.nunique()) if not exact.empty else 0}; records in groups: {len(exact)}.", f"- Near-duplicate pairs: {len(near)} using distinct text hashes and cosine similarity >= `{NEAR_DUPLICATE_THRESHOLD}`.", f"- Isolated points: {len(isolated)} using nearest-neighbour similarity < Q1 - 1.5*IQR; threshold is `{float(np.percentile(nearest_scores, 25) - 1.5 * (np.percentile(nearest_scores, 75) - np.percentile(nearest_scores, 25))):.6f}`.", "", "Exact duplicates were not removed. Near-duplicates were not removed. Isolated points are not evidence of annotation error.", "", "## Observations, hypotheses, and limitations", "", "### Observations", "", f"- The frozen embedding population and F2/F3 mapping passed integrity validation for all {len(index)} rows.", f"- The source distribution contains {len(source_table)} source categories; see the table above and source-coloured figures.", f"- The inspected nearest-neighbour sample contains {len(overlap_candidates)} boundary candidates and {len(isolated)} isolated points under the documented rule.", "", "### Potential annotation concerns", "", "- High-similarity cross-label examples are human-review candidates only. No Step E labels were changed, and embedding geometry alone cannot establish an annotation error.", "", "### Hypotheses for later human review", "", "- If label regions overlap in PCA/UMAP or cross-label neighbours have high similarity, the labels may share terminology while differing in intent; this is a hypothesis requiring text review.", "- If source-coloured plots form blobs, source-specific formatting, vocabulary, or boilerplate may contribute to geometry; this does not establish source-driven clustering.", "", "### Limitations", "", "- PCA and UMAP are visual summaries, not a separability test.", "- Neighbour text inspection is based on a deterministic sample, not all possible semantic relationships.", "- No Step H prompt examples, classifier, centroid, threshold, or evaluation data were used.", "", "## Reproducibility", "", f"- Python `{platform.python_version()}`; NumPy `{importlib.metadata.version('numpy')}`; pandas `{importlib.metadata.version('pandas')}`; scikit-learn `{importlib.metadata.version('scikit-learn')}`; umap-learn `{umap_parameters['umap_version']}`.", f"- PCA coordinate hash: `{sha256_file(output_dir / 'seed_embedding_pca_coordinates.parquet')}`.", f"- UMAP coordinate hash: `{sha256_file(output_dir / 'seed_embedding_umap_coordinates.parquet')}`.", f"- Neighbour table hash: `{sha256_file(output_dir / 'seed_embedding_nearest_neighbors.parquet')}`.", "", "## Final status", "", "PASS WITH DOCUMENTED WARNING — F4 COMPLETE", "", "The warning is interpretive: visual projections and neighbour similarities cannot establish class separability or downstream filtering performance. Human review is required before any later modelling step.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    run_metadata = {
        "step": "F4", "status": "completed", "generated_at": datetime.now(UTC).isoformat(), "random_seed": RANDOM_SEED,
        "input_artifacts": {"f2": str(f2_path.relative_to(root)), "f3_embeddings": str(embeddings_path.relative_to(root)), "f3_index": str(index_path.relative_to(root))},
        "input_sha256": {"f2": sha256_file(f2_path), "f3_embeddings": sha256_file(embeddings_path), "f3_index": sha256_file(index_path), "f3_manifest": sha256_file(manifest_path)},
        "pca": {"n_components": 2, "svd_solver": "full", "explained_variance_ratio": pca_variance.tolist()}, "umap": umap_parameters,
        "nearest_neighbours": {"metric": "cosine", "sample_seed": RANDOM_SEED, "sample_size_per_label": NEIGHBOUR_SAMPLE_SIZE, "neighbour_count": NEIGHBOUR_COUNT},
        "duplicate_rule": {"exact": "identical UTF-8 chunk_text_sha256", "near_duplicate_cosine_threshold": NEAR_DUPLICATE_THRESHOLD},
        "isolation_rule": "nearest-neighbour similarity < Q1 - 1.5*IQR",
        "counts": {"records": len(index), "exact_duplicate_groups": int(exact.group_id.nunique()) if not exact.empty else 0, "near_duplicate_pairs": len(near), "isolated_points": len(isolated)},
        "outputs": {"report": str(report_path.relative_to(root)), "pca_coordinates": str((output_dir / 'seed_embedding_pca_coordinates.parquet').relative_to(root)), "umap_coordinates": str((output_dir / 'seed_embedding_umap_coordinates.parquet').relative_to(root))},
    }
    run_path = output_dir / "seed_embedding_inspection_run.json"
    run_path.write_text(json.dumps(run_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"report": report_path, "run": run_path, "pca_variance": pca_variance, "source_table": source_table, "exact": exact, "near": near, "isolated": isolated, "same": same, "opposite": opposite}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect frozen Step F3 seed embeddings")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = run_inspection(args.root.resolve())
    print(json.dumps({"status": "PASS WITH DOCUMENTED WARNING — F4 COMPLETE", "report": str(result["report"]), "pca_explained_variance": result["pca_variance"].tolist(), "exact_duplicate_groups": int(result["exact"].group_id.nunique()) if not result["exact"].empty else 0, "near_duplicate_pairs": len(result["near"]), "isolated_points": len(result["isolated"])}, default=str, sort_keys=True))


if __name__ == "__main__":
    main()
