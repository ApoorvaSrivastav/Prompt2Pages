"""Step F5.3 baseline linear probes on frozen F3 embeddings.

The same parent-document-grouped folds are used for source and human-label
prediction. This is a control experiment only: no projection, centroid,
filtering score, annotation change, or downstream F5.4 work is performed.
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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold

EXPECTED_SHAPE = (377, 384)
EXPECTED_LABELS = ("teaches", "discusses")
EXPECTED_SOURCES = ("GitHub", "LessWrong", "arXiv")
N_SPLITS = 5
SEED = 42
# In the selected scikit-learn version, lbfgs uses L2 regularization by
# default; omitting the deprecated penalty keyword keeps that behavior explicit
# without emitting the library's deprecation warning.
LOGISTIC_CONFIG = {"C": 1.0, "solver": "lbfgs", "max_iter": 2000, "class_weight": None}
LOGISTIC_PENALTY = "l2 (lbfgs default)"


class ProbeError(ValueError):
    """Raised when frozen probe inputs or fold assignments are invalid."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(embeddings: np.ndarray, index: pd.DataFrame, f2: pd.DataFrame, manifest: dict[str, Any], paths: dict[str, Path]) -> None:
    expected_hashes = {
        "embeddings": "0de0f319afae23d64770161fed739e31b2b0037201753204a4a3ed89524a486d",
        "index": "c199a931c6eacf42d954094d31bf3f90d937bbbabdbe2fdb8407fee8a488a229",
        "manifest": "ac32e00758d2a42ece26dad6d5f34dde19498006fb96ea526fc0ec23a501da00",
    }
    for name, expected in expected_hashes.items():
        actual = sha256_file(paths[name])
        if actual != expected:
            raise ProbeError(f"Authoritative {name} hash mismatch: expected {expected}, got {actual}")
    if embeddings.shape != EXPECTED_SHAPE or embeddings.dtype != np.float32:
        raise ProbeError(f"Expected embeddings {EXPECTED_SHAPE}/float32, got {embeddings.shape}/{embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ProbeError("Embeddings contain non-finite values")
    required = {"chunk_id", "document_id", "source", "human_label", "vector_row", "chunk_text_sha256"}
    missing = sorted(required - set(index.columns))
    if missing:
        raise ProbeError(f"F3 index missing columns: {missing}")
    if len(index) != 377 or not index.chunk_id.is_unique:
        raise ProbeError("F3 index must contain 377 unique chunk IDs")
    if index.vector_row.tolist() != list(range(377)):
        raise ProbeError("F3 vector rows are not contiguous")
    if index[["chunk_id", "document_id", "source", "human_label"]].isna().any().any():
        raise ProbeError("F3 index has missing join fields")
    if set(index.human_label) != set(EXPECTED_LABELS) or set(index.source) != set(EXPECTED_SOURCES):
        raise ProbeError("Unexpected source or human-label values")
    if len(f2) != 377 or not f2.chunk_id.is_unique or set(f2.chunk_id) != set(index.chunk_id):
        raise ProbeError("F2/F3 chunk ID mapping is not one-to-one")
    if "chunk_text" not in f2.columns:
        raise ProbeError("Authoritative F2 chunk_text is unavailable")
    f2_by_id = f2.set_index("chunk_id")
    for row in index.itertuples():
        text_hash = hashlib.sha256(str(f2_by_id.loc[row.chunk_id, "chunk_text"]).encode("utf-8")).hexdigest()
        if text_hash != row.chunk_text_sha256:
            raise ProbeError(f"F3 text hash mismatch for {row.chunk_id}")
    if manifest.get("f4_started", False) or manifest.get("step_g_started", False):
        raise ProbeError("F3 manifest indicates downstream work has started")


def assign_grouped_folds(index: pd.DataFrame, n_splits: int = N_SPLITS, seed: int = SEED) -> pd.DataFrame:
    """Create one deterministic parent-document fold assignment for both tasks."""
    if index[["chunk_id", "document_id", "source", "human_label"]].isna().any().any():
        raise ProbeError("Fold assignment fields contain missing values")
    stratification_target = index["source"].astype(str) + "::" + index["human_label"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.full(len(index), -1, dtype=int)
    for fold_id, (_, test_indices) in enumerate(splitter.split(index, stratification_target, groups=index["document_id"])):
        fold_ids[test_indices] = fold_id
    if (fold_ids < 0).any() or len(set(fold_ids)) != n_splits:
        raise ProbeError("Grouped stratification failed to assign every row")
    assignments = index[["chunk_id", "document_id", "source", "human_label"]].copy()
    assignments = assignments.rename(columns={"document_id": "parent_document_id", "human_label": "label"})
    assignments["fold_id"] = fold_ids
    if assignments.groupby("parent_document_id").fold_id.nunique().max() != 1:
        raise ProbeError("Parent-document leakage detected in fold assignment")
    return assignments.sort_values("chunk_id").reset_index(drop=True)


def fold_coverage(assignments: pd.DataFrame, target: str) -> pd.DataFrame:
    values = assignments.assign(target=assignments[target])
    rows: list[dict[str, Any]] = []
    for fold_id in range(int(assignments.fold_id.max()) + 1):
        test = values[values.fold_id == fold_id]
        train = values[values.fold_id != fold_id]
        for split_name, frame in (("train", train), ("test", test)):
            counts = frame.groupby("target").size().to_dict()
            docs = frame.groupby("target").parent_document_id.nunique().to_dict()
            for class_name in sorted(values.target.unique()):
                rows.append({"task": target, "fold_id": fold_id, "split": split_name, "class": class_name, "chunks": int(counts.get(class_name, 0)), "parent_documents": int(docs.get(class_name, 0)), "has_class": bool(counts.get(class_name, 0))})
    return pd.DataFrame(rows)


def _metric_rows(task: str, model_name: str, fold_id: int, y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...]) -> tuple[dict[str, Any], list[dict[str, Any]], list[list[int]]]:
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=list(classes), zero_division=0)
    aggregate = {"task": task, "model": model_name, "fold_id": fold_id, "macro_f1": float(f1_score(y_true, y_pred, labels=list(classes), average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)), "accuracy": float((y_true == y_pred).mean()), "n_test": len(y_true)}
    per_class = [{"task": task, "model": model_name, "fold_id": fold_id, "class": cls, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)} for cls, p, r, f, s in zip(classes, precision, recall, f1, support)]
    return aggregate, per_class, confusion_matrix(y_true, y_pred, labels=list(classes)).tolist()


def evaluate_task(embeddings: np.ndarray, index: pd.DataFrame, assignments: pd.DataFrame, target_column: str, classes: tuple[str, ...], n_splits: int = N_SPLITS) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    task_name = "label" if target_column == "human_label" else target_column
    fold_by_id = assignments.set_index("chunk_id").fold_id
    y = index.set_index("chunk_id").loc[assignments.chunk_id][target_column].to_numpy()
    X = embeddings[index.set_index("chunk_id").loc[assignments.chunk_id].vector_row.to_numpy()]
    fold_ids = assignments.fold_id.to_numpy()
    aggregate_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    confusion: dict[str, list[list[int]]] = {}
    for fold_id in range(n_splits):
        train = fold_ids != fold_id
        test = fold_ids == fold_id
        for model_name, model in (("logistic_l2", LogisticRegression(**LOGISTIC_CONFIG, random_state=SEED)), ("majority", DummyClassifier(strategy="most_frequent")), ("stratified", DummyClassifier(strategy="stratified", random_state=SEED))):
            model.fit(X[train], y[train])
            predicted = model.predict(X[test])
            aggregate, per_class, matrix = _metric_rows(task_name, model_name, fold_id, y[test], predicted, classes)
            aggregate_rows.append(aggregate)
            class_rows.extend(per_class)
            confusion[f"{model_name}__fold_{fold_id}"] = matrix
            if model_name == "logistic_l2":
                for chunk_id, true_label, pred_label in zip(assignments.loc[test, "chunk_id"], y[test], predicted):
                    predictions.append({"task": task_name, "chunk_id": chunk_id, "fold_id": fold_id, "true": true_label, "predicted": pred_label})
    aggregate_frame = pd.DataFrame(aggregate_rows)
    class_frame = pd.DataFrame(class_rows)
    summary: dict[str, Any] = {"task": target_column, "classes": list(classes), "models": {}}
    for model_name, model_frame in aggregate_frame.groupby("model"):
        summary["models"][model_name] = {metric: {"mean": float(model_frame[metric].mean()), "std": float(model_frame[metric].std(ddof=1))} for metric in ("macro_f1", "balanced_accuracy", "accuracy")}
    return aggregate_frame, class_frame, {"summary": summary, "confusion_matrices": confusion}, pd.DataFrame(predictions)


def per_source_label_metrics(predictions: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    source_by_id = index.set_index("chunk_id").source
    frame = predictions.assign(source=predictions.chunk_id.map(source_by_id))
    rows: list[dict[str, Any]] = []
    for source, group in frame.groupby("source"):
        y_true, y_pred = group.true.to_numpy(), group.predicted.to_numpy()
        rows.append({"source": source, "n_chunks": len(group), "parent_documents": int(index[index.source == source].document_id.nunique()), "macro_f1": float(f1_score(y_true, y_pred, labels=list(EXPECTED_LABELS), average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))})
    return pd.DataFrame(rows)


def run(root: Path) -> dict[str, Any]:
    f3_dir = root / "data/embeddings/step_f"
    f2_path = root / "data/processed/step_f/eligible_seed_chunks.parquet"
    paths = {"embeddings": f3_dir / "seed_chunks_e5_small_v2.npy", "index": f3_dir / "seed_embedding_index.parquet", "manifest": f3_dir / "seed_embedding_manifest.json"}
    out = root / "data/analysis/step_f5_3"
    report_path = root / "reports/step_f5_3_baseline_probes.md"
    out.mkdir(parents=True, exist_ok=True)
    embeddings = np.load(paths["embeddings"], allow_pickle=False)
    index = pd.read_parquet(paths["index"])
    f2 = pd.read_parquet(f2_path)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    validate_inputs(embeddings, index, f2, manifest, {**paths, "f2": f2_path})
    assignments = assign_grouped_folds(index)
    coverage_source = fold_coverage(assignments, "source")
    coverage_label = fold_coverage(assignments, "label")
    for coverage in (coverage_source, coverage_label):
        if not coverage.has_class.all():
            raise ProbeError("At least one train/test fold lacks a class")
    assignments.to_parquet(out / "fold_assignments.parquet", index=False)
    coverage_source.to_parquet(out / "source_fold_coverage.parquet", index=False)
    coverage_label.to_parquet(out / "label_fold_coverage.parquet", index=False)
    source_agg, source_class, source_details, source_predictions = evaluate_task(embeddings, index, assignments, "source", EXPECTED_SOURCES)
    label_agg, label_class, label_details, label_predictions = evaluate_task(embeddings, index, assignments, "human_label", EXPECTED_LABELS)
    source_agg.to_parquet(out / "source_fold_metrics.parquet", index=False)
    source_class.to_parquet(out / "source_per_class_metrics.parquet", index=False)
    label_agg.to_parquet(out / "label_fold_metrics.parquet", index=False)
    label_class.to_parquet(out / "label_per_class_metrics.parquet", index=False)
    label_source = per_source_label_metrics(label_predictions, index)
    label_source.to_parquet(out / "label_per_source_metrics.parquet", index=False)
    predictions = pd.concat([source_predictions, label_predictions], ignore_index=True)
    predictions.to_parquet(out / "logistic_oof_predictions.parquet", index=False)
    (out / "source_metrics.json").write_text(json.dumps(source_details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "label_metrics.json").write_text(json.dumps(label_details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    support = {"source": {cls: {"chunks": int((index.source == cls).sum()), "parent_documents": int(index[index.source == cls].document_id.nunique())} for cls in EXPECTED_SOURCES}, "label": {cls: {"chunks": int((index.human_label == cls).sum()), "parent_documents": int(index[index.human_label == cls].document_id.nunique())} for cls in EXPECTED_LABELS}}
    report = ["# Step F5.3 — Baseline Linear Probes", "", f"Generated: {datetime.now(UTC).isoformat()}", "", "## Scope", "", "Baseline control using original frozen F3 E5 embeddings. The experiment uses no LEACE, INLP, projection, centroid, filtering score, Step H dataset, or human-label modification.", "", "## Input audit", "", f"- Included rows: {len(index)}; embedding shape: {embeddings.shape}; dtype: `{embeddings.dtype}`.", "- F3 hashes matched the requested authoritative values before execution.", "- The repository contains no separately named E6 artifact; the final `human_label` field in the frozen F3 index and authoritative F2 eligible dataset was used and cross-checked by chunk ID/text hash.", "", "## Fold design", "", f"Five `StratifiedGroupKFold` folds, seed `{SEED}`, stratification target `source::human_label`, group column `document_id`. The same fold assignment was used for both tasks. No chunk-level random split was used.", "", f"- All {len(assignments)} chunks received exactly one fold.", f"- Unique parent documents: {assignments.parent_document_id.nunique()}.", f"- Parent-document leakage check: maximum number of folds per parent document = {assignments.groupby('parent_document_id').fold_id.nunique().max()}.", "- Every train/test fold has all classes for both tasks.", "", "## Population support", "", "| Task | Class | Chunks | Parent documents |", "|---|---|---:|---:|"]
    for task, values in support.items():
        for cls, counts in values.items():
            report.append(f"| {task} | {cls} | {counts['chunks']} | {counts['parent_documents']} |")
    report += ["", "## Classifier", "", f"Primary probe: `LogisticRegression({json.dumps(LOGISTIC_CONFIG, sort_keys=True)}, penalty={LOGISTIC_PENALTY})`. No preprocessing was fit because the F3 embeddings are already frozen, normalized vectors. Majority and stratified dummy baselines are included.", "", "## Aggregate metrics", "", "### Source classification", "", "| Model | Macro-F1 mean ± SD | Balanced accuracy mean ± SD |", "|---|---:|---:|"]
    for model, values in source_details["summary"]["models"].items():
        report.append(f"| {model} | {values['macro_f1']['mean']:.4f} ± {values['macro_f1']['std']:.4f} | {values['balanced_accuracy']['mean']:.4f} ± {values['balanced_accuracy']['std']:.4f} |")
    report += ["", "#### Source logistic per-class metrics", "", "| Class | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD |", "|---|---:|---:|---:|"]
    for cls, group in source_class[source_class.model == "logistic_l2"].groupby("class"):
        report.append(f"| {cls} | {group.precision.mean():.4f} ± {group.precision.std(ddof=1):.4f} | {group.recall.mean():.4f} ± {group.recall.std(ddof=1):.4f} | {group.f1.mean():.4f} ± {group.f1.std(ddof=1):.4f} |")
    report += ["", "#### Source logistic fold metrics", "", "| Fold | Macro-F1 | Balanced accuracy |", "|---:|---:|---:|"]
    for row in source_agg[source_agg.model == "logistic_l2"].itertuples():
        report.append(f"| {row.fold_id} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    report += ["", "### Label classification", "", "| Model | Macro-F1 mean ± SD | Balanced accuracy mean ± SD |", "|---|---:|---:|"]
    for model, values in label_details["summary"]["models"].items():
        report.append(f"| {model} | {values['macro_f1']['mean']:.4f} ± {values['macro_f1']['std']:.4f} | {values['balanced_accuracy']['mean']:.4f} ± {values['balanced_accuracy']['std']:.4f} |")
    report += ["", "#### Label logistic per-class metrics", "", "| Class | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD |", "|---|---:|---:|---:|"]
    for cls, group in label_class[label_class.model == "logistic_l2"].groupby("class"):
        report.append(f"| {cls} | {group.precision.mean():.4f} ± {group.precision.std(ddof=1):.4f} | {group.recall.mean():.4f} ± {group.recall.std(ddof=1):.4f} | {group.f1.mean():.4f} ± {group.f1.std(ddof=1):.4f} |")
    report += ["", "#### Label logistic fold metrics", "", "| Fold | Macro-F1 | Balanced accuracy |", "|---:|---:|---:|"]
    for row in label_agg[label_agg.model == "logistic_l2"].itertuples():
        report.append(f"| {row.fold_id} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    report += ["", "### Label performance by source", "", "| Source | Chunks | Parent documents | Macro-F1 | Balanced accuracy |", "|---|---:|---:|---:|---:|"]
    for row in label_source.itertuples():
        report.append(f"| {row.source} | {row.n_chunks} | {row.parent_documents} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    report += ["", "Fold-level, per-class metrics and confusion matrices are stored in the output artifacts. Per-source estimates are descriptive and have limited independent support, especially for the eight `teaches` chunks in LessWrong.", "", "## Warnings and limitations", "", "- Source and label tasks use the same grouped folds, but the shared stratification target is `source::human_label`; this prioritizes joint coverage rather than optimizing either task separately.", "- Parent documents, not chunks, are the independent grouping unit. Documents containing many chunks still contribute more test rows within their assigned fold.", "- These are baseline control results, not evidence that source or label prediction is useful for filtering.", "", "## Reproducibility", "", f"- Python `{platform.python_version()}`; NumPy `{importlib.metadata.version('numpy')}`; pandas `{importlib.metadata.version('pandas')}`; scikit-learn `{importlib.metadata.version('scikit-learn')}`.", f"- Logistic configuration: `{json.dumps(LOGISTIC_CONFIG, sort_keys=True)}`; seed `{SEED}`; folds `{N_SPLITS}`.", "", "## Final audit", "", "PASS WITH WARNING — all 377 chunks were included, parent-document leakage was prevented, and all folds had class coverage. The warning concerns limited parent-document support for per-source label performance and the descriptive nature of the baseline.", ""]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    run_manifest = {"step": "F5.3", "status": "completed", "generated_at": datetime.now(UTC).isoformat(), "input_hashes": {name: sha256_file(path) for name, path in {**paths, "f2": f2_path}.items()}, "configuration": {"n_splits": N_SPLITS, "seed": SEED, "fold_group": "document_id", "stratification_target": "source::human_label", "logistic_regression": {**LOGISTIC_CONFIG, "penalty": LOGISTIC_PENALTY}}, "population": support, "all_rows_included": len(assignments) == 377, "parent_leakage_max_folds": int(assignments.groupby("parent_document_id").fold_id.nunique().max()), "class_coverage": {"source": bool(coverage_source.has_class.all()), "label": bool(coverage_label.has_class.all())}, "model_versions": {"python": platform.python_version(), "numpy": importlib.metadata.version("numpy"), "pandas": importlib.metadata.version("pandas"), "scikit_learn": importlib.metadata.version("scikit-learn")}, "outputs": {}}
    for path in [out / "fold_assignments.parquet", out / "source_fold_coverage.parquet", out / "label_fold_coverage.parquet", out / "source_fold_metrics.parquet", out / "source_per_class_metrics.parquet", out / "label_fold_metrics.parquet", out / "label_per_class_metrics.parquet", out / "label_per_source_metrics.parquet", out / "logistic_oof_predictions.parquet", out / "source_metrics.json", out / "label_metrics.json", report_path]:
        run_manifest["outputs"][str(path.relative_to(root))] = sha256_file(path)
    manifest_path_out = out / "step_f5_3_baseline_probe_manifest.json"
    manifest_path_out.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"report": report_path, "source": source_details, "label": label_details, "label_source": label_source, "manifest": manifest_path_out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step F5.3 grouped baseline linear probes")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = run(args.root.resolve())
    print(json.dumps({"status": "PASS WITH WARNING", "report": str(result["report"]), "source": result["source"]["summary"]["models"]["logistic_l2"], "label": result["label"]["summary"]["models"]["logistic_l2"]}, sort_keys=True))


if __name__ == "__main__":
    main()
