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
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger("ids.ml_pipeline.evaluate")


def full_evaluation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder=None,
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
    y_pred = model.predict(X_test)

    # ---- scalar metrics ---------------------------------------------------
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    logger.info("Accuracy  : %.4f", acc)
    logger.info("Precision : %.4f", prec)
    logger.info("Recall    : %.4f", rec)
    logger.info("F1 Score  : %.4f", f1)

    # ---- confusion matrix -------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)

    # ---- classification report --------------------------------------------
    target_names = None
    if label_encoder is not None:
        target_names = [str(c) for c in label_encoder.classes_]

    report_text = classification_report(
        y_test, y_pred, target_names=target_names, zero_division=0,
    )
    logger.info("\n%s", report_text)

    # ---- per-class metrics ------------------------------------------------
    report_dict = classification_report(
        y_test, y_pred, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    per_class = {
        k: v for k, v in report_dict.items()
        if isinstance(v, dict)
    }

    # ---- save artefacts ---------------------------------------------------
    metrics: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "per_class_metrics": per_class,
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save report text
        (output_dir / "classification_report.txt").write_text(report_text)

        # Save metrics JSON
        metrics_json = {k: v for k, v in metrics.items() if k != "classification_report_text"}
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics_json, indent=2, default=str)
        )

        # Try to save confusion matrix heatmap
        _save_confusion_matrix_plot(cm, target_names, output_dir / "confusion_matrix.png")

        logger.info("Evaluation artefacts saved → %s", output_dir)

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
        logger.info("Confusion matrix plot saved → %s", path)
    except ImportError:
        logger.debug("matplotlib/seaborn not installed – skipping plot.")
