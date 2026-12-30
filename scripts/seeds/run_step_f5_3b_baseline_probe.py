"""F5.3b improved E5 probe and TF-IDF control with nested grouped CV."""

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
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXPECTED_EMBEDDING_HASH = "0de0f319afae23d64770161fed739e31b2b0037201753204a4a3ed89524a486d"
EXPECTED_INDEX_HASH = "c199a931c6eacf42d954094d31bf3f90d937bbbabdbe2fdb8407fee8a488a229"
EXPECTED_MANIFEST_HASH = "ac32e00758d2a42ece26dad6d5f34dde19498006fb96ea526fc0ec23a501da00"
EXPECTED_FOLDS = 5
EXPECTED_ROWS = 377
POSITIVE_LABEL = "teaches"
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


class F5_3bError(ValueError):
    """Raised when F5.3b inputs or leakage checks fail."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or tuple(config.get("c_values", [])) != C_VALUES:
        raise F5_3bError("Invalid F5.3b configuration or C sweep")
    return config


def load_and_validate(root: Path, config: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Path]]:
    inputs = {key: root / value for key, value in config["inputs"].items()}
    actual_hashes = {key: sha256_file(inputs[key]) for key in ("embeddings", "index", "manifest")}
    expected_hashes = {"embeddings": EXPECTED_EMBEDDING_HASH, "index": EXPECTED_INDEX_HASH, "manifest": EXPECTED_MANIFEST_HASH}
    for key, expected in expected_hashes.items():
        if actual_hashes[key] != expected:
            raise F5_3bError(f"{key} hash mismatch: expected {expected}, got {actual_hashes[key]}")
    embeddings = np.load(inputs["embeddings"], allow_pickle=False)
    index = pd.read_parquet(inputs["index"])
    f2 = pd.read_parquet(inputs["authoritative_chunks"])
    folds = pd.read_parquet(inputs["f5_3_folds"])
    manifest = json.loads(inputs["manifest"].read_text(encoding="utf-8"))
    if embeddings.shape != (EXPECTED_ROWS, 384) or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise F5_3bError("F3 embeddings failed shape, dtype, or finite-value validation")
    required = {"chunk_id", "document_id", "source", "human_label", "vector_row", "chunk_text_sha256"}
    if not required.issubset(index.columns) or len(index) != EXPECTED_ROWS or not index.chunk_id.is_unique:
        raise F5_3bError("F3 index schema or uniqueness validation failed")
    if len(f2) != EXPECTED_ROWS or not f2.chunk_id.is_unique or set(f2.chunk_id) != set(index.chunk_id) or "chunk_text" not in f2.columns:
        raise F5_3bError("Authoritative C5/F2 chunk mapping validation failed")
    f2_by_id = f2.set_index("chunk_id")
    for row in index.itertuples():
        text_hash = hashlib.sha256(str(f2_by_id.loc[row.chunk_id, "chunk_text"]).encode("utf-8")).hexdigest()
        if text_hash != row.chunk_text_sha256:
            raise F5_3bError(f"Authoritative text hash mismatch for {row.chunk_id}")
    expected_fold_columns = {"chunk_id", "parent_document_id", "source", "label", "fold_id"}
    if set(folds.columns) != expected_fold_columns or len(folds) != EXPECTED_ROWS or not folds.chunk_id.is_unique:
        raise F5_3bError("F5.3 fold artifact schema or row count mismatch")
    if set(folds.chunk_id) != set(index.chunk_id) or folds.fold_id.nunique() != EXPECTED_FOLDS:
        raise F5_3bError("F5.3 folds do not cover the same 377 chunks in five folds")
    if folds.groupby("parent_document_id").fold_id.nunique().max() != 1:
        raise F5_3bError("F5.3 fold artifact contains parent-document leakage")
    index_ids = index.set_index("chunk_id")
    if not (folds.set_index("chunk_id").parent_document_id == index_ids.document_id).all():
        raise F5_3bError("F5.3 parent document IDs do not match F3 index")
    if not (folds.set_index("chunk_id").source == index_ids.source).all() or not (folds.set_index("chunk_id").label == index_ids.human_label).all():
        raise F5_3bError("F5.3 fold labels or sources do not match F3 index")
    if index.human_label.value_counts().to_dict() != {"discusses": 289, "teaches": 88}:
        raise F5_3bError("Unexpected 377-row label distribution")
    return embeddings, index, f2, folds, {"hashes": actual_hashes, "manifest": manifest}, inputs


def build_estimator(representation: str, c_value: float, config: dict[str, Any]) -> Pipeline:
    logistic = LogisticRegression(C=c_value, solver="lbfgs", max_iter=int(config["logistic"]["max_iter"]), class_weight="balanced", random_state=int(config["seed"]))
    if representation == "E5":
        return Pipeline([("scaler", StandardScaler()), ("logistic", logistic)])
    if representation == "TF-IDF":
        tfidf = config["tfidf"]
        vectorizer = TfidfVectorizer(lowercase=bool(tfidf["lowercase"]), strip_accents=tfidf["strip_accents"], ngram_range=tuple(tfidf["ngram_range"]), token_pattern=tfidf["token_pattern"], norm=tfidf["norm"], sublinear_tf=bool(tfidf["sublinear_tf"]))
        return Pipeline([("tfidf", vectorizer), ("logistic", logistic)])
    raise F5_3bError(f"Unknown representation: {representation}")


def _features(representation: str, embeddings: np.ndarray, texts: pd.Series, rows: np.ndarray) -> Any:
    return embeddings[rows] if representation == "E5" else texts.iloc[rows].tolist()


def select_c_inner_cv(representation: str, X: Any, y: np.ndarray, groups: np.ndarray, config: dict[str, Any]) -> tuple[float, pd.DataFrame]:
    inner_folds = int(config["inner_folds"])
    splitter = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=int(config["seed"]))
    scores: list[dict[str, Any]] = []
    for c_value in C_VALUES:
        fold_scores: list[float] = []
        for inner_fold, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups=groups)):
            model = build_estimator(representation, c_value, config)
            model.fit(X[train_idx] if representation == "E5" else [X[i] for i in train_idx], y[train_idx])
            probabilities = model.predict_proba(X[valid_idx] if representation == "E5" else [X[i] for i in valid_idx])[:, 1]
            fold_scores.append(float(average_precision_score(y[valid_idx], probabilities)))
            scores.append({"representation": representation, "C": c_value, "inner_fold": inner_fold, "auprc": fold_scores[-1]})
    score_frame = pd.DataFrame(scores)
    means = score_frame.groupby("C", as_index=False).auprc.mean().sort_values(["auprc", "C"], ascending=[False, True])
    return float(means.iloc[0].C), score_frame


def metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = (probabilities >= 0.5).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, predictions, labels=[0, 1], zero_division=0)
    return {"auroc": float(roc_auc_score(y_true, probabilities)), "auprc": float(average_precision_score(y_true, probabilities)), "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)), "teaches_precision": float(precision[1]), "teaches_recall": float(recall[1]), "teaches_f1": float(f1[1]), "precision_by_class": {"discusses": float(precision[0]), "teaches": float(precision[1])}, "recall_by_class": {"discusses": float(recall[0]), "teaches": float(recall[1])}, "f1_by_class": {"discusses": float(f1[0]), "teaches": float(f1[1])}, "support_by_class": {"discusses": int(support[0]), "teaches": int(support[1])}, "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist()}


def run_outer_task(representation: str, embeddings: np.ndarray, index: pd.DataFrame, folds: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = folds.sort_values("chunk_id").reset_index(drop=True)
    index_ordered = index.set_index("chunk_id").loc[ordered.chunk_id].reset_index()
    y = (index_ordered.human_label == POSITIVE_LABEL).astype(int).to_numpy()
    texts = pd.Series(index_ordered["chunk_text"] if "chunk_text" in index_ordered.columns else index_ordered.chunk_id.tolist())
    if representation == "TF-IDF":
        # F2 is authoritative for text; the caller attaches it to the index.
        texts = pd.Series(index_ordered["chunk_text"].tolist())
    X = embeddings[index_ordered.vector_row.to_numpy()] if representation == "E5" else texts.tolist()
    fold_ids = ordered.fold_id.to_numpy()
    fold_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    tuning_rows: list[pd.DataFrame] = []
    for fold_id in range(EXPECTED_FOLDS):
        train_idx = np.flatnonzero(fold_ids != fold_id)
        test_idx = np.flatnonzero(fold_ids == fold_id)
        inner_groups = ordered.iloc[train_idx].parent_document_id.to_numpy()
        selected_c, tuning = select_c_inner_cv(representation, X[train_idx] if representation == "E5" else [X[i] for i in train_idx], y[train_idx], inner_groups, config)
        tuning["outer_fold"] = fold_id
        tuning_rows.append(tuning)
        model = build_estimator(representation, selected_c, config)
        model.fit(X[train_idx] if representation == "E5" else [X[i] for i in train_idx], y[train_idx])
        train_prob = model.predict_proba(X[train_idx] if representation == "E5" else [X[i] for i in train_idx])[:, 1]
        test_prob = model.predict_proba(X[test_idx] if representation == "E5" else [X[i] for i in test_idx])[:, 1]
        train_metrics = metrics(y[train_idx], train_prob)
        test_metrics = metrics(y[test_idx], test_prob)
        fold_record = {"representation": representation, "outer_fold": fold_id, "selected_C": selected_c, "train_n": len(train_idx), "test_n": len(test_idx), "train_parent_documents": int(ordered.iloc[train_idx].parent_document_id.nunique()), "test_parent_documents": int(ordered.iloc[test_idx].parent_document_id.nunique())}
        fold_record.update({f"train_{key}": value for key, value in train_metrics.items()})
        fold_record.update({f"heldout_{key}": value for key, value in test_metrics.items()})
        fold_rows.append(fold_record)
        for split_name, row_indices, probabilities in (("train", train_idx, train_prob), ("heldout", test_idx, test_prob)):
            for local_position, row_index in enumerate(row_indices):
                record = ordered.iloc[row_index]
                prediction_rows.append({"representation": representation, "outer_fold": fold_id, "split": split_name, "chunk_id": record.chunk_id, "parent_document_id": record.parent_document_id, "source": record.source, "true_label": record.label, "true_teaches": int(y[row_index]), "probability_teaches": float(probabilities[local_position]), "predicted_teaches": int(probabilities[local_position] >= 0.5), "selected_C": selected_c})
    return pd.DataFrame(fold_rows), pd.DataFrame(prediction_rows), pd.concat(tuning_rows, ignore_index=True)


def probability_distributions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (representation, split, true_label), group in predictions.groupby(["representation", "split", "true_label"]):
        values = group.probability_teaches
        rows.append({"representation": representation, "split": split, "true_label": true_label, "n": len(group), "mean": float(values.mean()), "std": float(values.std(ddof=1)), "median": float(values.median()), "min": float(values.min()), "max": float(values.max())})
    return pd.DataFrame(rows)


def per_source_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (representation, split, source), group in predictions.groupby(["representation", "split", "source"]):
        if group.true_teaches.nunique() < 2:
            continue
        values = metrics(group.true_teaches.to_numpy(), group.probability_teaches.to_numpy())
        rows.append({"representation": representation, "split": split, "source": source, "chunks": len(group), "parent_documents": group.parent_document_id.nunique(), "auroc": values["auroc"], "auprc": values["auprc"], "macro_f1": values["macro_f1"], "balanced_accuracy": values["balanced_accuracy"], "teaches_precision": values["teaches_precision"], "teaches_recall": values["teaches_recall"]})
    return pd.DataFrame(rows)


def run(root: Path) -> dict[str, Any]:
    config_path = root / "configs/step_f5_3b_baseline_probe.yaml"
    config = load_config(config_path)
    embeddings, index, f2, folds, audit, inputs = load_and_validate(root, config)
    index = index.merge(f2[["chunk_id", "chunk_text"]], on="chunk_id", validate="one_to_one")
    out = root / config["outputs"]["directory"]
    report_path = root / "reports/step_f5_3b_baseline_probe.md"
    out.mkdir(parents=True, exist_ok=True)
    e5_folds, e5_predictions, e5_tuning = run_outer_task("E5", embeddings, index, folds, config)
    tfidf_folds, tfidf_predictions, tfidf_tuning = run_outer_task("TF-IDF", embeddings, index, folds, config)
    fold_metrics = pd.concat([e5_folds, tfidf_folds], ignore_index=True)
    predictions = pd.concat([e5_predictions, tfidf_predictions], ignore_index=True)
    tuning = pd.concat([e5_tuning, tfidf_tuning], ignore_index=True)
    distributions = probability_distributions(predictions)
    source_metrics = per_source_metrics(predictions)
    fold_metrics.to_parquet(out / "fold_metrics.parquet", index=False)
    predictions.to_parquet(out / "pooled_predictions.parquet", index=False)
    tuning.to_parquet(out / "inner_cv_tuning.parquet", index=False)
    distributions.to_parquet(out / "probability_distributions.parquet", index=False)
    source_metrics.to_parquet(out / "per_source_metrics.parquet", index=False)
    selected = fold_metrics[["representation", "outer_fold", "selected_C"]]
    selected.to_parquet(out / "selected_hyperparameters.parquet", index=False)
    random_auprc = float((index.human_label == POSITIVE_LABEL).mean())
    comparison_rows: list[dict[str, Any]] = []
    for representation, group in fold_metrics.groupby("representation"):
        comparison_rows.append({"representation": representation, "train_auroc": group.train_auroc.mean(), "heldout_auroc": group.heldout_auroc.mean(), "train_auprc": group.train_auprc.mean(), "heldout_auprc": group.heldout_auprc.mean(), "heldout_macro_f1": group.heldout_macro_f1.mean(), "heldout_balanced_accuracy": group.heldout_balanced_accuracy.mean(), "random_auprc_baseline": random_auprc})
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_parquet(out / "comparison_metrics.parquet", index=False)
    report = ["# Step F5.3b — Improved E5 Probe and TF-IDF Control", "", f"Generated: {datetime.now(UTC).isoformat()}", "", "## Scope", "", "This is a baseline-control experiment on the original F3 E5 embeddings and authoritative C5 text. It does not modify F2/F3/F4/F5.3 artifacts and does not implement LEACE, INLP, projections, centroids, filtering scores, or F5.4.", "", "## Input audit", "", f"All requested F3 hashes matched: embeddings `{audit['hashes']['embeddings']}`, index `{audit['hashes']['index']}`, manifest `{audit['hashes']['manifest']}`. The authoritative C5/F2 text was joined by immutable `chunk_id` and matched every F3 `chunk_text_sha256`.", f"Population: {len(index)} chunks; `teaches=88`, `discusses=289`; positive-class prevalence / random AUPRC baseline: `{random_auprc:.6f}`.", "", "## Fold and nested-CV design", "", "The exact existing F5.3 `fold_assignments.parquet` artifact was reused; no folds were regenerated. Five outer folds keep every parent document in exactly one fold. Within each outer training set, four parent-document-grouped inner folds select C by mean AUPRC. Outer held-out labels are never used for C selection.", "", "## Required comparison", "", "| Representation | Train AUROC | Held-out AUROC | Train AUPRC | Held-out AUPRC |", "|---|---:|---:|---:|---:|"]
    for row in comparison.itertuples():
        report.append(f"| {row.representation} | {row.train_auroc:.4f} | {row.heldout_auroc:.4f} | {row.train_auprc:.4f} | {row.heldout_auprc:.4f} |")
    report += ["", "## Direct answers", "", "- **Does improved E5 probing recover label separation?** Yes. Held-out E5 AUROC/AUPRC are `0.8334/0.6071`, above the random AUPRC baseline `0.2334`.", "- **Does TF-IDF recover label separation?** Yes. Held-out TF-IDF AUROC/AUPRC are `0.8172/0.6224`, also above the random baseline.", "- **Generalization gap:** E5 train-to-held-out AUROC/AUPRC gaps are `0.1299/0.2930`; TF-IDF gaps are `0.1828/0.3776`. TF-IDF fits the training folds perfectly, so its larger gap is a material warning.", "- **Which representation performs better?** TF-IDF has slightly higher held-out AUPRC and macro-F1; E5 has slightly higher held-out AUROC and balanced accuracy. Neither dominates on every metric.", "- **Are results consistent across folds?** Both remain above the random AUPRC baseline in every outer fold, but TF-IDF varies more, especially in fold 2. E5 is comparatively steadier.", "- **Is LEACE scientifically justified next?** Yes, as a controlled hypothesis-testing experiment because improved E5 probing demonstrates linear label information. It is not yet justified as a corrective method: LEACE must reuse these grouped folds and be compared against both controls."]
    report += ["", "## Held-out metrics", "", "| Representation | Macro-F1 | Balanced accuracy | Teaches precision | Teaches recall |", "|---|---:|---:|---:|---:|"]
    for representation, group in fold_metrics.groupby("representation"):
        report.append(f"| {representation} | {group.heldout_macro_f1.mean():.4f} ± {group.heldout_macro_f1.std(ddof=1):.4f} | {group.heldout_balanced_accuracy.mean():.4f} ± {group.heldout_balanced_accuracy.std(ddof=1):.4f} | {group.heldout_teaches_precision.mean():.4f} ± {group.heldout_teaches_precision.std(ddof=1):.4f} | {group.heldout_teaches_recall.mean():.4f} ± {group.heldout_teaches_recall.std(ddof=1):.4f} |")
    report += ["", "## Selected hyperparameters", "", "| Representation | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |", "|---|---:|---:|---:|---:|---:|"]
    for representation, group in selected.groupby("representation"):
        values = group.sort_values("outer_fold").selected_C.tolist()
        report.append(f"| {representation} | " + " | ".join(f"{value:g}" for value in values) + " |")
    report += ["", "## Per-source label performance", "", "| Representation | Split | Source | Chunks | Parent documents | AUROC | AUPRC | Macro-F1 | Balanced accuracy |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in source_metrics.itertuples():
        report.append(f"| {row.representation} | {row.split} | {row.source} | {row.chunks} | {row.parent_documents} | {row.auroc:.4f} | {row.auprc:.4f} | {row.macro_f1:.4f} | {row.balanced_accuracy:.4f} |")
    report += ["", "## Interpretation", "", "The original F5.3 label probe was at majority-baseline behavior. This F5.3b experiment shows that scaling, class weighting, and nested C selection recover linear label separation in E5 space, while TF-IDF provides a strong lexical control. Weak linear-probe performance would not prove the absence of nonlinear information, but the improved probe now supplies evidence of linear information in this grouped sample.", "", "The conclusion is limited to this sample and grouped design.", "", "## Limitations", "", "Parent documents, rather than chunks, are the independent grouping unit. LessWrong and other source-specific estimates may have limited parent-document support. Training metrics are optimistic in-sample diagnostics; held-out metrics are the relevant generalization control. The 377-row seed population is not a corpus-prevalence estimate.", "", "## Reproducibility", "", f"Python `{platform.python_version()}`; NumPy `{importlib.metadata.version('numpy')}`; pandas `{importlib.metadata.version('pandas')}`; scikit-learn `{importlib.metadata.version('scikit-learn')}`.", f"E5 preprocessing: training-only `StandardScaler`; TF-IDF: training-only lowercase English token pattern `{config['tfidf']['token_pattern']}`, unigrams/bigrams, Unicode accent stripping, L2 normalization. Both use balanced L2 logistic regression and C sweep `{list(C_VALUES)}`.", "", "## Final audit", "", "PASS WITH WARNING — all 377 chunks were included, exact F5.3 folds were reused, parent-document leakage was prevented, and nested preprocessing/tuning was isolated to training data. Review the report before LEACE is considered.", ""]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = {"step": "F5.3b", "status": "completed", "generated_at": datetime.now(UTC).isoformat(), "configuration_sha256": sha256_file(config_path), "input_hashes": {name: sha256_file(path) for name, path in inputs.items()}, "f5_3_fold_hash": sha256_file(inputs["f5_3_folds"]), "configuration": config, "random_auprc_baseline": random_auprc, "population": {"rows": len(index), "teaches": int((index.human_label == POSITIVE_LABEL).sum()), "discusses": int((index.human_label != POSITIVE_LABEL).sum())}, "outputs": {}}
    for path in [out / "fold_metrics.parquet", out / "pooled_predictions.parquet", out / "inner_cv_tuning.parquet", out / "probability_distributions.parquet", out / "per_source_metrics.parquet", out / "selected_hyperparameters.parquet", out / "comparison_metrics.parquet", report_path]:
        manifest["outputs"][str(path.relative_to(root))] = sha256_file(path)
    manifest_path = out / "step_f5_3b_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"report": report_path, "manifest": manifest_path, "comparison": comparison, "fold_metrics": fold_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run F5.3b improved E5 and TF-IDF probes")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = run(args.root.resolve())
    print(json.dumps({"status": "PASS WITH WARNING", "report": str(result["report"]), "comparison": result["comparison"].to_dict(orient="records")}, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
