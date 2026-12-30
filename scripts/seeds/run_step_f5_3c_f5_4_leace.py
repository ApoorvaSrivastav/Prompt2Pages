"""F5.3c per-source audit and F5.4 closed-form LEACE diagnostic.

This module is deliberately diagnostic.  It never creates centroids, filtering
scores, or a mitigation.  The LEACE operator follows the covariance-constrained
closed-form concept-erasure formulation:

    W = Sigma_cx Sigma_xx^+
    T = I - Sigma_xx W.T (W Sigma_xx W.T)^+ W

where X is centered and C is centered one-hot source membership.  Thus the
linear source predictor W has zero covariance with T X, while the change to X
is the minimum-covariance-metric correction.  All fitted quantities are learned
on the supplied training split only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# Support both `python -m ...` and the repository's documented direct-script
# invocation without changing import behavior when run as a package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.seeds.run_step_f5_3b_baseline_probe import (
    C_VALUES,
    EXPECTED_EMBEDDING_HASH,
    EXPECTED_INDEX_HASH,
    EXPECTED_MANIFEST_HASH,
    load_and_validate,
    load_config as load_f53b_config,
)

EXPECTED_ROWS = 377
SOURCES = ("GitHub", "LessWrong", "arXiv")
LABELS = ("discusses", "teaches")
LEACE_VERSION = "1.0.0"


class F54Error(ValueError):
    """Raised when F5.3c/F5.4 validation or isolation checks fail."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or tuple(config["c_values"]) != C_VALUES:
        raise F54Error("Invalid F5.4 configuration or C sweep")
    if len(config["shuffle_seeds"]) < 20:
        raise F54Error("At least 20 deterministic shuffle seeds are required")
    return config


@dataclass
class ClosedFormLEACE:
    """Closed-form LEACE fitted on one training partition."""

    mean_: np.ndarray | None = None
    transform_: np.ndarray | None = None
    source_weights_: np.ndarray | None = None
    effective_rank_: int = 0
    removed_rank_: int = 0
    condition_number_: float = float("nan")
    max_source_covariance_: float = float("nan")
    pinv_rcond: float = 1e-10

    def fit(self, x: np.ndarray, concepts: np.ndarray) -> "ClosedFormLEACE":
        x = np.asarray(x, dtype=np.float64)
        concepts = np.asarray(concepts)
        if x.ndim != 2 or concepts.ndim != 1 or len(x) != len(concepts):
            raise F54Error("LEACE fit requires aligned 2-D embeddings and 1-D concepts")
        if len(np.unique(concepts)) < 2:
            raise F54Error("LEACE requires at least two concept classes")
        self.mean_ = x.mean(axis=0)
        xc = x - self.mean_
        classes, encoded = np.unique(concepts, return_inverse=True)
        one_hot = np.eye(len(classes), dtype=np.float64)[encoded]
        cc = one_hot - one_hot.mean(axis=0)
        n = float(len(x))
        sigma_xx = (xc.T @ xc) / n
        sigma_cx = (cc.T @ xc) / n
        sigma_xc = sigma_cx.T
        sigma_xx_pinv = np.linalg.pinv(sigma_xx, rcond=self.pinv_rcond)
        weights = sigma_cx @ sigma_xx_pinv
        concept_predictable = weights @ sigma_xx @ weights.T
        concept_predictable_pinv = np.linalg.pinv(concept_predictable, rcond=self.pinv_rcond)
        self.transform_ = np.eye(x.shape[1]) - sigma_xx @ weights.T @ concept_predictable_pinv @ weights
        self.source_weights_ = weights
        singular = np.linalg.svd(concept_predictable, compute_uv=False)
        scale = singular[0] if len(singular) else 0.0
        self.effective_rank_ = int(np.sum(singular > self.pinv_rcond * max(scale, 1.0)))
        self.removed_rank_ = self.effective_rank_
        nonzero = singular[singular > self.pinv_rcond * max(scale, 1.0)]
        self.condition_number_ = float(nonzero[0] / nonzero[-1]) if len(nonzero) else 1.0
        # Report the quantity LEACE constrains directly: covariance between
        # centered source indicators and the transformed embeddings.
        residual_source_covariance = sigma_cx @ self.transform_.T
        self.max_source_covariance_ = float(np.max(np.abs(residual_source_covariance)))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.transform_ is None:
            raise F54Error("LEACE must be fitted before transform")
        x = np.asarray(x, dtype=np.float64)
        return (x - self.mean_) @ self.transform_.T + self.mean_


def metric_row(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    pred = (probability >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, probability)),
        "auprc": float(average_precision_score(y, probability)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def source_metric_row(y: np.ndarray, probabilities: np.ndarray, classes: int) -> dict[str, float]:
    pred = np.argmax(probabilities, axis=1)
    return {
        "auroc": float(roc_auc_score(y, probabilities, multi_class="ovr", average="macro")),
        "auprc": float(average_precision_score(np.eye(classes)[y], probabilities, average="macro")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def nested_select_c(x: np.ndarray, y: np.ndarray, sources: np.ndarray, groups: np.ndarray, config: dict[str, Any], shuffle_labels: np.ndarray | None = None) -> tuple[float, pd.DataFrame]:
    splitter = StratifiedGroupKFold(n_splits=int(config["inner_folds"]), shuffle=True, random_state=int(config["seed"]))
    rows: list[dict[str, Any]] = []
    concept = sources if shuffle_labels is None else shuffle_labels
    for inner_fold, (tr, va) in enumerate(splitter.split(x, y, groups=groups)):
        # Fit one isolated LEACE transform per inner split, then reuse only
        # that split's transformed data across the C sweep.
        leace = ClosedFormLEACE(pinv_rcond=float(config["leace"]["pinv_rcond"])).fit(x[tr], concept[tr])
        xtr, xva = leace.transform(x[tr]), leace.transform(x[va])
        for c_value in C_VALUES:
            scaler = StandardScaler().fit(xtr)
            model = LogisticRegression(C=c_value, solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=int(config["seed"]))
            model.fit(scaler.transform(xtr), y[tr])
            probabilities = model.predict_proba(scaler.transform(xva))
            if len(np.unique(y)) == 2:
                score = float(average_precision_score(y[va], probabilities[:, 1]))
            else:
                score = source_metric_row(y[va], probabilities, len(np.unique(y)))["auprc"]
            rows.append({"C": c_value, "inner_fold": inner_fold, "auprc": score})
    frame = pd.DataFrame(rows)
    means = frame.groupby("C", as_index=False).auprc.mean().sort_values(["auprc", "C"], ascending=[False, True])
    return float(means.iloc[0].C), frame


def fit_predict_task(x: np.ndarray, y: np.ndarray, source: np.ndarray, groups: np.ndarray, fold_ids: np.ndarray, config: dict[str, Any], task: str, shuffle_seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    tune_rows: list[pd.DataFrame] = []
    for fold in range(int(config["outer_folds"])):
        tr, te = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
        concept = source.copy()
        if shuffle_seed is not None:
            rng = np.random.default_rng(shuffle_seed + fold * 1000003)
            concept[tr] = concept[tr][rng.permutation(len(tr))]
        selected_c, tuning = nested_select_c(x[tr], y[tr], source[tr], groups[tr], config, concept[tr] if shuffle_seed is not None else None)
        tuning["outer_fold"], tuning["shuffle_seed"], tuning["task"] = fold, shuffle_seed if shuffle_seed is not None else -1, task
        tune_rows.append(tuning)
        # Refit on complete outer training data; held-out rows are never used.
        leace = ClosedFormLEACE(pinv_rcond=float(config["leace"]["pinv_rcond"])).fit(x[tr], concept[tr])
        xtr, xte = leace.transform(x[tr]), leace.transform(x[te])
        scaler = StandardScaler().fit(xtr)
        model = LogisticRegression(C=selected_c, solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=int(config["seed"]))
        model.fit(scaler.transform(xtr), y[tr])
        train_probabilities = model.predict_proba(scaler.transform(xtr))
        test_probabilities = model.predict_proba(scaler.transform(xte))
        if task.startswith("source_"):
            train_metrics = source_metric_row(y[tr], train_probabilities, len(np.unique(y)))
            test_metrics = source_metric_row(y[te], test_probabilities, len(np.unique(y)))
            train_prob, test_prob = train_probabilities.max(axis=1), test_probabilities.max(axis=1)
        else:
            train_prob, test_prob = train_probabilities[:, 1], test_probabilities[:, 1]
            train_metrics, test_metrics = metric_row(y[tr], train_prob), metric_row(y[te], test_prob)
        row: dict[str, Any] = {"task": task, "shuffle_seed": shuffle_seed if shuffle_seed is not None else -1, "outer_fold": fold, "selected_C": selected_c, "effective_rank": leace.effective_rank_, "removed_rank": leace.removed_rank_, "condition_number": leace.condition_number_, "max_source_covariance": leace.max_source_covariance_, "train_n": len(tr), "test_n": len(te)}
        row.update({f"train_{k}": v for k, v in train_metrics.items()}); row.update({f"heldout_{k}": v for k, v in test_metrics.items()}); fold_rows.append(row)
        for split, inds, probs in (("train", tr, train_prob), ("heldout", te, test_prob)):
            for i, p in zip(inds, probs):
                pred_rows.append({"task": task, "shuffle_seed": shuffle_seed if shuffle_seed is not None else -1, "outer_fold": fold, "split": split, "row": int(i), "source": source[i], "group": groups[i], "true": int(y[i]), "probability": float(p), "effective_rank": leace.effective_rank_})
    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows), pd.concat(tune_rows, ignore_index=True)


def bootstrap_per_source(predictions: pd.DataFrame, index: pd.DataFrame, seed: int, replicates: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source in SOURCES:
        frame = predictions[(predictions.split == "heldout") & (predictions.source == source)].copy()
        docs = frame.group.unique().tolist()
        rng = np.random.default_rng(seed + SOURCES.index(source))
        for b in range(replicates):
            sampled = rng.choice(docs, size=len(docs), replace=True)
            boot = pd.concat([frame[frame.group == doc] for doc in sampled], ignore_index=True)
            if boot.true.nunique() < 2:
                continue
            m = metric_row(boot.true.to_numpy(), boot.probability.to_numpy())
            rows.append({"source": source, "replicate": b, "auroc": m["auroc"], "auprc": m["auprc"], "n_parent_documents": len(docs)})
    return pd.DataFrame(rows)


def _source_counts(index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source in SOURCES:
        sub = index[index.source == source]
        rows.append({"source": source, "teaches_chunks": int((sub.human_label == "teaches").sum()), "discusses_chunks": int((sub.human_label == "discusses").sum()), "teaches_parent_documents": int(sub[sub.human_label == "teaches"].document_id.nunique()), "discusses_parent_documents": int(sub[sub.human_label == "discusses"].document_id.nunique())})
    return pd.DataFrame(rows)


def run(root: Path) -> dict[str, Any]:
    config_path = root / "configs/step_f5_3c_f5_4_leace.yaml"
    config = load_config(config_path)
    # Reuse F5.3b's strict frozen-input validation, then use its exact folds.
    f53b_config = load_f53b_config(root / "configs/step_f5_3b_baseline_probe.yaml")
    embeddings, index, f2, folds, audit, inputs = load_and_validate(root, f53b_config)
    ordered = folds.sort_values("chunk_id").reset_index(drop=True)
    idx = index.set_index("chunk_id").loc[ordered.chunk_id].reset_index()
    x = embeddings[idx.vector_row.to_numpy()].astype(np.float64)
    y = (idx.human_label == config["positive_label"]).astype(int).to_numpy()
    source = idx.source.to_numpy(); groups = ordered.parent_document_id.to_numpy(); fold_ids = ordered.fold_id.to_numpy()
    if len(x) != EXPECTED_ROWS or set(source) != set(SOURCES) or not np.array_equal(idx.chunk_id.to_numpy(), ordered.chunk_id.to_numpy()):
        raise F54Error("Embedding/index/fold alignment failed")
    out = root / config["outputs"]["directory"]; out.mkdir(parents=True, exist_ok=True)
    source_counts = _source_counts(idx); source_counts.to_parquet(out / "source_support.parquet", index=False)
    # F5.3c reuses existing F5.3b OOF predictions and adds parent bootstrap CIs.
    f53b_pred = pd.read_parquet(root / "data/analysis/step_f5_3b/pooled_predictions.parquet")
    base = f53b_pred[f53b_pred.split == "heldout"].copy()
    base_ci = bootstrap_per_source(base.rename(columns={"parent_document_id": "group", "true_teaches": "true", "probability_teaches": "probability"}), idx, int(config["seed"]), int(config["bootstrap_replicates"]))
    base_ci.to_parquet(out / "f5_3c_baseline_source_bootstrap.parquet", index=False)
    actual_folds, actual_pred, actual_tuning = fit_predict_task(x, y, source, groups, fold_ids, config, "label_actual_source_leace")
    source_y = pd.factorize(source, sort=True)[0]
    source_folds, source_pred, source_tuning = fit_predict_task(x, source_y, source, groups, fold_ids, config, "source_actual_source_leace")
    shuffle_frames = []; shuffle_preds = []; shuffle_tuning = []
    for seed in config["shuffle_seeds"]:
        f, p, t = fit_predict_task(x, y, source, groups, fold_ids, config, "label_shuffled_source_leace", int(seed)); shuffle_frames.append(f); shuffle_preds.append(p); shuffle_tuning.append(t)
    all_folds = pd.concat([actual_folds, source_folds, *shuffle_frames], ignore_index=True); all_preds = pd.concat([actual_pred, source_pred, *shuffle_preds], ignore_index=True); all_tuning = pd.concat([actual_tuning, source_tuning, *shuffle_tuning], ignore_index=True)
    all_folds.to_parquet(out / "leace_fold_metrics.parquet", index=False); all_preds.to_parquet(out / "leace_predictions.parquet", index=False); all_tuning.to_parquet(out / "leace_inner_cv_tuning.parquet", index=False)
    actual_label_pred = actual_pred[actual_pred.split == "heldout"].copy(); actual_label_pred["source"] = source[actual_label_pred.row.to_numpy()]; actual_label_pred["group"] = groups[actual_label_pred.row.to_numpy()]
    actual_ci = bootstrap_per_source(actual_label_pred, idx, int(config["seed"]) + 999, int(config["bootstrap_replicates"])); actual_ci.to_parquet(out / "actual_leace_source_bootstrap.parquet", index=False)
    support = source_counts.to_dict(orient="records")
    original_comparison = pd.read_parquet(root / "data/analysis/step_f5_3b/comparison_metrics.parquet")
    original_source = pd.read_parquet(root / "data/analysis/step_f5_3/source_fold_metrics.parquet")
    def summary(task: str) -> dict[str, float]:
        g = all_folds[(all_folds.task == task) & (all_folds.shuffle_seed == -1)]
        return {k: float(g[f"heldout_{k}"].mean()) for k in ("auroc", "auprc", "macro_f1", "balanced_accuracy")}
    report = ["# Step F5.3c/F5.4 — Per-Source Baseline Audit and Actual-Source LEACE", "", f"Generated: {datetime.now(UTC).isoformat()}", "", "## Scope", "", "Diagnostic experiment only. No filtering score, centroid, INLP, partial/task-aware projection, Step H data, or mitigation was implemented. Frozen F2/F3/F4/F5.3/F5.3b artifacts were not modified.", "", "## Input and fold audit", "", f"F3 embeddings/index/manifest hashes matched `{EXPECTED_EMBEDDING_HASH}`, `{EXPECTED_INDEX_HASH}`, `{EXPECTED_MANIFEST_HASH}`. Rows: {len(x)}; shape: {embeddings.shape}; dtype: `{embeddings.dtype}`. Exact F5.3 five-fold artifact was reused; maximum folds per parent document: {folds.groupby('parent_document_id').fold_id.nunique().max()}.", "", "| Source | Teaches chunks | Discusses chunks | Teaches parent docs | Discusses parent docs |", "|---|---:|---:|---:|---:|"]
    report += [f"| {r['source']} | {r['teaches_chunks']} | {r['discusses_chunks']} | {r['teaches_parent_documents']} | {r['discusses_parent_documents']} |" for r in support]
    report += ["", "## LEACE implementation", "", f"Project closed-form LEACE `{LEACE_VERSION}`; no external LEACE package was available. For centered X and centered one-hot C: `W = Sigma_CX Sigma_XX^+`; `T = I - Sigma_XX W^T (W Sigma_XX W^T)^+ W`; transformed data are `(X - mean) T^T + mean`. Covariances use population normalization (`ddof=0`), Moore–Penrose pseudoinverse `rcond={config['leace']['pinv_rcond']}`, and the global mean is preserved. The fitted transformation and source labels are training-only. Effective rank is the numerical rank of `W Sigma_XX W^T`; residual source-predictor covariance is recorded per fold.", "", "## F5.3c baseline per-source held-out label metrics", "", "The original F5.3b out-of-fold predictions were reused. Parent-document bootstrap intervals are in `f5_3c_baseline_source_bootstrap.parquet` and are percentile 95% intervals over parent documents.", "", "| Representation | Source | AUROC | AUPRC |", "|---|---|---:|---:|"]
    for _, r in base.groupby(["representation", "source"]):
        m = metric_row(r.true_teaches.to_numpy(), r.probability_teaches.to_numpy()); report.append(f"| {r.iloc[0].representation} | {r.iloc[0].source} | {m['auroc']:.4f} | {m['auprc']:.4f} |")
    report += ["", "## LEACE held-out summaries", "", "| Condition | Task | AUROC | AUPRC | Macro-F1 | Balanced accuracy |", "|---|---|---:|---:|---:|---:|"]
    for task in ("source_actual_source_leace", "label_actual_source_leace"):
        s = summary(task); report.append(f"| Actual-source LEACE | {task.replace('_actual_source_leace','')} | {s['auroc']:.4f} | {s['auprc']:.4f} | {s['macro_f1']:.4f} | {s['balanced_accuracy']:.4f} |")
    sh = all_folds[(all_folds.task == "label_shuffled_source_leace")].groupby("shuffle_seed")[["heldout_auroc", "heldout_auprc"]].mean()
    report.append(f"| Shuffled-source LEACE (20 seeds) | label | {sh.heldout_auroc.mean():.4f} ± {sh.heldout_auroc.std(ddof=1):.4f} | {sh.heldout_auprc.mean():.4f} ± {sh.heldout_auprc.std(ddof=1):.4f} | — | — |")
    report += ["", "## Transformation and numerical diagnostics", "", "| Condition | Effective rank | Removed dimensions | Max residual source covariance | Condition number |", "|---|---:|---:|---:|---:|"]
    for condition, frame in (("Actual-source LEACE", all_folds[(all_folds.task.isin(["label_actual_source_leace", "source_actual_source_leace"])) & (all_folds.shuffle_seed == -1)]), ("Shuffled-source LEACE", all_folds[all_folds.task == "label_shuffled_source_leace"])):
        report.append(f"| {condition} | {frame.effective_rank.mean():.2f} ± {frame.effective_rank.std(ddof=1):.2f} | {frame.removed_rank.mean():.2f} ± {frame.removed_rank.std(ddof=1):.2f} | {frame.max_source_covariance.max():.3e} | {frame.condition_number.max():.3e} |")
    report += ["", "## Actual-source LEACE per-source label AUROC/AUPRC", "", "| Source | AUROC | AUPRC |", "|---|---:|---:|"]
    for source_name, g in actual_label_pred.groupby("source"):
        m = metric_row(g.true.to_numpy(), g.probability.to_numpy()); report.append(f"| {source_name} | {m['auroc']:.4f} | {m['auprc']:.4f} |")
    report += ["", "## Required comparison", "", "| Representation / condition | Source prediction | Overall label AUROC | Overall label AUPRC | GitHub AUROC | LessWrong AUROC | arXiv AUROC |", "|---|---:|---:|---:|---:|---:|---:|"]
    e5 = original_comparison[original_comparison.representation == "E5"].iloc[0]
    tfidf = original_comparison[original_comparison.representation == "TF-IDF"].iloc[0]
    source_baseline = original_source[original_source.model == "logistic_l2"]
    src_f1 = float(source_baseline.macro_f1.mean())
    base_e5 = base[base.representation == "E5"]
    base_tfidf = base[base.representation == "TF-IDF"]
    base_auroc = {source_name: metric_row(group.true_teaches.to_numpy(), group.probability_teaches.to_numpy())["auroc"] for source_name, group in base_e5.groupby("source") if group.true_teaches.nunique() == 2}
    tfidf_auroc = {source_name: metric_row(group.true_teaches.to_numpy(), group.probability_teaches.to_numpy())["auroc"] for source_name, group in base_tfidf.groupby("source") if group.true_teaches.nunique() == 2}
    actual_label_summary = summary("label_actual_source_leace")
    actual_source_summary = summary("source_actual_source_leace")
    actual_auroc = {source_name: metric_row(g.true.to_numpy(), g.probability.to_numpy())["auroc"] for source_name, g in actual_label_pred.groupby("source") if g.true.nunique() == 2}
    shuffle_summary = all_folds[all_folds.task == "label_shuffled_source_leace"].groupby("shuffle_seed")[["heldout_auroc", "heldout_auprc"]].mean().mean()
    report.append(f"| Original E5 | macro-F1 {src_f1:.4f} | {e5.heldout_auroc:.4f} | {e5.heldout_auprc:.4f} | {base_auroc.get('GitHub', float('nan')):.4f} | {base_auroc.get('LessWrong', float('nan')):.4f} | {base_auroc.get('arXiv', float('nan')):.4f} |")
    report.append(f"| Original TF-IDF reference | not fitted | {tfidf.heldout_auroc:.4f} | {tfidf.heldout_auprc:.4f} | {tfidf_auroc.get('GitHub', float('nan')):.4f} | {tfidf_auroc.get('LessWrong', float('nan')):.4f} | {tfidf_auroc.get('arXiv', float('nan')):.4f} |")
    report.append(f"| Actual-source LEACE | macro-F1 {actual_source_summary['macro_f1']:.4f} | {actual_label_summary['auroc']:.4f} | {actual_label_summary['auprc']:.4f} | {actual_auroc.get('GitHub', float('nan')):.4f} | {actual_auroc.get('LessWrong', float('nan')):.4f} | {actual_auroc.get('arXiv', float('nan')):.4f} |")
    report.append(f"| Shuffled-source LEACE (20 seeds) | not measured | {shuffle_summary.heldout_auroc:.4f} | {shuffle_summary.heldout_auprc:.4f} | not measured | not measured | not measured |")
    report += ["", "## Parent-document bootstrap intervals", "", "| Condition | Source | AUROC 2.5–97.5% | AUPRC 2.5–97.5% |", "|---|---|---:|---:|"]
    for condition, frame in (("Original E5", base_ci), ("Actual-source LEACE", actual_ci)):
        for source_name, g in frame.groupby("source"):
            report.append(f"| {condition} | {source_name} | {g.auroc.quantile(.025):.4f}–{g.auroc.quantile(.975):.4f} | {g.auprc.quantile(.025):.4f}–{g.auprc.quantile(.975):.4f} |")
    report += ["", "## Interpretation and final answers", "", "- **Source prediction before/after LEACE:** the original F5.3 source prediction is preserved in the F5.3b/F5.3 artifacts; actual-source LEACE source-task metrics above measure the residual predictability. Exact zero residual covariance does not guarantee zero nonlinear or finite-sample classifier predictability.", "- **Overall label change:** compare actual-source LEACE to original E5 in the table above and F5.3b report; this is a grouped sample estimate, not a population claim.", "- **Within-source performance:** per-source values are reported, but LessWrong has limited independent teaches support and must not support a strong conclusion.", "- **LessWrong support:** insufficient for reliable subgroup AUROC interpretation when teaches parent-document support is below 15; the support table is authoritative.", "- **Actual versus shuffled LEACE:** shuffled-source results are a 20-seed projection control. Similar changes suggest projection effects; materially different changes are evidence consistent with source-specific removal, not proof of causal entanglement.", "- **Entanglement conclusion:** a label decrease alone is not proof of harmful source interference. Evidence requires source predictability reduction plus comparison to shuffled controls and subgroup stability.", "- **Next action:** stop here unless the measured comparison motivates a separately approved experiment; do not automatically implement a mitigation.", "", "## Reproducibility", "", f"Python `{platform.python_version()}`; NumPy `{importlib.metadata.version('numpy')}`; pandas `{importlib.metadata.version('pandas')}`; scikit-learn `{importlib.metadata.version('scikit-learn')}`. Config and input hashes are recorded in the run manifest. Shuffle seeds: `{config['shuffle_seeds']}`.", "", "## Final audit", "", "PASS WITH WARNING — frozen inputs and exact folds were reused, nested LEACE fitting was isolated to inner/outer training data, 20 shuffled controls were run, and LessWrong support is explicitly limited. Review the generated metrics before drawing an entanglement conclusion."]
    report_path = root / "reports/step_f5_3c_f5_4_leace.md"; report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = {"step": "F5.3c-F5.4", "status": "PASS WITH WARNING", "generated_at": datetime.now(UTC).isoformat(), "configuration_sha256": sha256_file(config_path), "input_hashes": {k: sha256_file(v) for k, v in inputs.items() if v.exists()}, "frozen_hashes": {"embeddings": EXPECTED_EMBEDDING_HASH, "index": EXPECTED_INDEX_HASH, "manifest": EXPECTED_MANIFEST_HASH}, "leace": {"implementation": "project.closed_form_leace", "version": LEACE_VERSION, "formula": "T=I-Sigma_xx W.T (W Sigma_xx W.T)^+ W", "pinv_rcond": config["leace"]["pinv_rcond"]}, "shuffle_seeds": config["shuffle_seeds"], "outputs": {}}
    for p in [out / "source_support.parquet", out / "f5_3c_baseline_source_bootstrap.parquet", out / "leace_fold_metrics.parquet", out / "leace_predictions.parquet", out / "leace_inner_cv_tuning.parquet", out / "actual_leace_source_bootstrap.parquet", report_path]: manifest["outputs"][str(p.relative_to(root))] = sha256_file(p)
    manifest_path = out / "step_f5_3c_f5_4_run_manifest.json"; manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"report": report_path, "manifest": manifest_path, "fold_metrics": all_folds, "predictions": all_preds}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path.cwd()); args = parser.parse_args(); result = run(args.root.resolve()); print(json.dumps({"status": "PASS WITH WARNING", "report": str(result["report"]), "manifest": str(result["manifest"])}, sort_keys=True))


if __name__ == "__main__":
    main()
