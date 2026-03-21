"""
Model Evaluation
================
Computes classification metrics and generates reports / plots for the
trained IDS model.

Metrics produced
----------------
* Accuracy, Precision, Recall, F1 Score (weighted & per-class)
* Confusion matrix
* Classification report (text)
* Optional: saves confusion-matrix heatmap as PNG

Usage::

    from ml_pipeline.evaluate_model import full_evaluation
    metrics = full_evaluation(model, X_test, y_test, label_encoder=le)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ml_pipeline.decision_policy import DEFAULT_BENIGN_LABELS, apply_decision_policy

logger = logging.getLogger("ids.ml_pipeline.evaluate")


def full_evaluation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder=None,
    decision_policy: Optional[Dict[str, Any]] = None,
    benign_labels: Optional[Iterable[str]] = None,
    unknown_label: str = "UNKNOWN",
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate *model* on the test split and return a metrics dictionary.

    Parameters
    ----------
    model
        A fitted scikit-learn estimator.
    X_test, y_test
        Test features and labels.
    label_encoder : LabelEncoder, optional
        For decoding numeric labels in the report.
    output_dir : path, optional
        If provided, artefacts (report, confusion matrix) are saved there.

    Returns
    -------
    dict
        Keys: accuracy, precision, recall, f1, confusion_matrix,
        classification_report_text, per_class_metrics.
    """
    benign_set = set(DEFAULT_BENIGN_LABELS if benign_labels is None else benign_labels)

    if label_encoder is not None:
        y_true_labels = label_encoder.inverse_transform(y_test.astype(int)).astype(str)
        class_names = [str(c) for c in label_encoder.classes_]
    else:
        y_true_labels = y_test.astype(str)
        class_names = sorted(set(y_true_labels.tolist()))

    used_decision_policy = bool(decision_policy and hasattr(model, "predict_proba"))
    max_confidences: Optional[np.ndarray] = None

    if used_decision_policy:
        probabilities = model.predict_proba(X_test)
        y_pred_labels, max_confidences, unknown_mask = apply_decision_policy(
            probabilities,
            class_names=class_names,
            decision_policy=decision_policy,
        )
        unknown_label = str(decision_policy.get("unknown_label", unknown_label))
    else:
        y_pred = model.predict(X_test)
        if label_encoder is not None:
            y_pred_labels = label_encoder.inverse_transform(y_pred.astype(int)).astype(str)
        else:
            y_pred_labels = y_pred.astype(str)
        unknown_mask = np.zeros(len(y_pred_labels), dtype=bool)

    # ---- scalar metrics ---------------------------------------------------
    labels_for_metrics = class_names + ([unknown_label] if np.any(unknown_mask) else [])

    acc = accuracy_score(y_true_labels, y_pred_labels)
    bal_acc = balanced_accuracy_score(y_true_labels, y_pred_labels)
    prec_weighted = precision_score(y_true_labels, y_pred_labels, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true_labels, y_pred_labels, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true_labels, y_pred_labels, average="weighted", zero_division=0)
    prec_macro = precision_score(y_true_labels, y_pred_labels, average="macro", zero_division=0)
    rec_macro = recall_score(y_true_labels, y_pred_labels, average="macro", zero_division=0)
    f1_macro = f1_score(y_true_labels, y_pred_labels, average="macro", zero_division=0)

    # ---- IDS Metric Warnings (Critical for Imbalanced Data) ----------------
    weighted_macro_gap = f1_weighted - f1_macro
    accuracy_macro_gap = acc - f1_macro

    logger.info("=" * 60)
    logger.info("EVALUATION METRICS (IDS-AWARE)")
    logger.info("=" * 60)
    logger.info("Accuracy           : %.4f  [!] DO NOT USE FOR IDS DECISIONS", acc)
    logger.info("Balanced Accuracy  : %.4f  <- Better for imbalanced data", bal_acc)
    logger.info("-" * 60)
    logger.info("F1 Score  (MACRO)  : %.4f  <- PRIMARY METRIC FOR IDS", f1_macro)
    logger.info("F1 Score  (weighted): %.4f", f1_weighted)
    logger.info("Precision (macro/weighted): %.4f / %.4f", prec_macro, prec_weighted)
    logger.info("Recall    (macro/weighted): %.4f / %.4f", rec_macro, rec_weighted)
    logger.info("-" * 60)

    if weighted_macro_gap > 0.15:
        logger.warning(
            "[!] MINORITY CLASS FAILURE DETECTED: weighted F1 (%.4f) >> macro F1 (%.4f). "
            "Gap of %.4f indicates rare attack classes are poorly detected!",
            f1_weighted, f1_macro, weighted_macro_gap
        )
    if accuracy_macro_gap > 0.20:
        logger.warning(
            "[!] ACCURACY IS MISLEADING: Accuracy (%.4f) >> Macro F1 (%.4f). "
            "Gap of %.4f suggests model is biased toward dominant class!",
            acc, f1_macro, accuracy_macro_gap
        )

    # ---- confusion matrix -------------------------------------------------
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=labels_for_metrics)
    cm_row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm,
        cm_row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=cm_row_sums != 0,
    )

    # ---- classification report --------------------------------------------
    target_names = labels_for_metrics

    report_text = classification_report(
        y_true_labels, y_pred_labels, labels=labels_for_metrics,
        target_names=target_names, zero_division=0,
    )
    logger.info("\n%s", report_text)

    # ---- per-class metrics ------------------------------------------------
    report_dict = classification_report(
        y_true_labels, y_pred_labels, labels=labels_for_metrics,
        target_names=target_names,
        output_dict=True, zero_division=0,
    )
    per_class = {
        k: v for k, v in report_dict.items()
        if isinstance(v, dict)
    }

    # IDS-centric binary view: attack vs benign/unknown
    true_attack = np.asarray([lbl not in benign_set for lbl in y_true_labels], dtype=bool)
    pred_attack = np.asarray([
        (lbl not in benign_set) and (lbl != unknown_label)
        for lbl in y_pred_labels
    ], dtype=bool)

    tp = int(np.sum(pred_attack & true_attack))
    fp = int(np.sum(pred_attack & (~true_attack)))
    fn = int(np.sum((~pred_attack) & true_attack))
    tn = int(np.sum((~pred_attack) & (~true_attack)))

    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) else 0.0

    per_class_error: Dict[str, Dict[str, float]] = {}
    for idx, label in enumerate(labels_for_metrics):
        tp_c = int(cm[idx, idx])
        fn_c = int(np.sum(cm[idx, :]) - tp_c)
        fp_c = int(np.sum(cm[:, idx]) - tp_c)
        tn_c = int(np.sum(cm) - tp_c - fn_c - fp_c)
        per_class_error[label] = {
            "fpr": round(float(fp_c / (fp_c + tn_c)) if (fp_c + tn_c) else 0.0, 4),
            "fnr": round(float(fn_c / (fn_c + tp_c)) if (fn_c + tp_c) else 0.0, 4),
        }

    # ---- IDS-specific warnings for rare & poorly detected classes ----------
    logger.info("-" * 60)
    logger.info("IDS CLASS-LEVEL ANALYSIS:")
    for label, metrics_dict in per_class.items():
        if not isinstance(metrics_dict, dict) or "support" not in metrics_dict:
            continue
        support = int(metrics_dict.get("support", 0))
        recall = float(metrics_dict.get("recall", 0))
        precision = float(metrics_dict.get("precision", 0))
        class_fnr = per_class_error.get(label, {}).get("fnr", 0.0)
        class_fpr = per_class_error.get(label, {}).get("fpr", 0.0)

        # Skip benign classes for attack warnings
        if label in benign_set:
            continue

        # Rare class warning
        if support < 50:
            logger.warning(
                "⚠️ RARE CLASS '%s': Only %d samples in test set. "
                "Metrics are unreliable!", label, support
            )
        # High miss rate warning
        if class_fnr > 0.30 and support > 10:
            logger.warning(
                "⚠️ HIGH MISS RATE for '%s': FNR=%.2f%% (recall=%.4f). "
                "This attack type may be frequently MISSED!",
                label, class_fnr * 100, recall
            )
        # High false alarm warning
        if class_fpr > 0.05 and support > 10:
            logger.warning(
                "⚠️ HIGH FALSE ALARM for '%s': FPR=%.2f%%. "
                "This may generate excessive false alerts!",
                label, class_fpr * 100
            )
    logger.info("-" * 60)

    # ---- save artefacts ---------------------------------------------------
    # Identify problematic classes for IDS
    rare_classes = [
        label for label, m in per_class.items()
        if isinstance(m, dict) and m.get("support", 0) < 50 and label not in benign_set
    ]
    high_fnr_classes = [
        label for label, err in per_class_error.items()
        if err.get("fnr", 0) > 0.30 and label not in benign_set
    ]
    high_fpr_classes = [
        label for label, err in per_class_error.items()
        if err.get("fpr", 0) > 0.05 and label not in benign_set
    ]

    metrics: Dict[str, Any] = {
        # Primary IDS metrics (TRUST THESE)
        "f1_macro": round(f1_macro, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        # Secondary metrics (USE WITH CAUTION)
        "accuracy": round(acc, 4),
        "f1_weighted": round(f1_weighted, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        # IDS-specific validity checks
        "ids_warnings": {
            "accuracy_misleading": accuracy_macro_gap > 0.20,
            "minority_class_failure": weighted_macro_gap > 0.15,
            "weighted_macro_gap": round(weighted_macro_gap, 4),
            "accuracy_macro_gap": round(accuracy_macro_gap, 4),
            "rare_classes": rare_classes,
            "high_fnr_classes": high_fnr_classes,
            "high_fpr_classes": high_fpr_classes,
        },
        "confusion_matrix": cm.tolist(),
        "confusion_labels": labels_for_metrics,
        "confusion_matrix_normalized": np.round(cm_normalized, 4).tolist(),
        "classification_report_text": report_text,
        "per_class_metrics": per_class,
        "attack_level": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
        },
        "per_class_error_rates": per_class_error,
        "decision_policy_used": used_decision_policy,
        "unknown_rate": round(float(np.mean(unknown_mask)), 4),
    }

    if max_confidences is not None:
        metrics["confidence_summary"] = {
            "mean": round(float(np.mean(max_confidences)), 4),
            "p10": round(float(np.quantile(max_confidences, 0.10)), 4),
            "p50": round(float(np.quantile(max_confidences, 0.50)), 4),
            "p90": round(float(np.quantile(max_confidences, 0.90)), 4),
        }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save report text
        (output_dir / "classification_report.txt").write_text(report_text,encoding = "utf-8")

        # Save metrics JSON
        metrics_json = {k: v for k, v in metrics.items() if k != "classification_report_text"}
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics_json, indent=2, default=str)
        )

        # Try to save confusion matrix heatmap
        _save_confusion_matrix_plot(cm, target_names, output_dir / "confusion_matrix.png")

        logger.info("Evaluation artefacts saved -> %s", output_dir)

    return metrics


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: Optional[List[str]],
    path: Path,
) -> None:
    """Best-effort confusion matrix heatmap (requires matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(max(8, len(cm)), max(6, len(cm) * 0.8)))
        sns.heatmap(
            cm, annot=len(cm) <= 15, fmt="d",
            xticklabels=labels or "auto",
            yticklabels=labels or "auto",
            cmap="Blues", ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix plot saved -> %s", path)
    except ImportError:
        logger.debug("matplotlib/seaborn not installed - skipping plot.")
