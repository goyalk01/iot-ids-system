"""
Decision Policy for IDS Inference
=================================
Transforms probabilistic classifier outputs into IDS decisions using:

1) Per-class thresholds (preferred)
2) Global fallback threshold
3) UNKNOWN routing for low-confidence predictions

This converts the system from forced argmax classification into an
uncertainty-aware decision engine.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_BENIGN_LABELS = {"BENIGN", "benign", "Normal", "normal", "0"}


def _safe_div(n: float, d: float) -> float:
    return float(n / d) if d else 0.0


def apply_decision_policy(
    probabilities: np.ndarray,
    class_names: Sequence[str],
    decision_policy: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply threshold policy to class probabilities.

    Returns
    -------
    predicted_labels : np.ndarray[str]
    confidences : np.ndarray[float]
    is_unknown : np.ndarray[bool]
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a 2D array")
    if probabilities.shape[1] != len(class_names):
        raise ValueError("class_names length must match probability columns")

    class_thresholds = decision_policy.get("class_thresholds", {})
    global_threshold = float(decision_policy.get("global_threshold", 0.7))
    unknown_label = str(decision_policy.get("unknown_label", "UNKNOWN"))

    out_labels: List[str] = []
    out_confidences: List[float] = []
    unknown_mask: List[bool] = []

    risk_weights_raw = decision_policy.get("class_risk_weights", {})
    risk_weights = {
        str(k): max(0.1, float(v))
        for k, v in dict(risk_weights_raw).items()
    }

    for row in probabilities:
        row = np.asarray(row, dtype=float)

        # Primary decision path: choose the class with the best positive
        # margin over its risk-adjusted threshold.
        candidates: List[Tuple[float, float, str]] = []
        for idx, label in enumerate(class_names):
            lbl = str(label)
            prob = float(row[idx])
            base_threshold = float(class_thresholds.get(lbl, global_threshold))
            risk_weight = float(risk_weights.get(lbl, 1.0))
            effective_threshold = min(0.999, max(0.0, base_threshold * risk_weight))
            margin = prob - effective_threshold
            if margin >= 0.0:
                candidates.append((margin, prob, lbl))

        if candidates:
            # Tie-break by probability first, then by margin.
            candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
            _, conf, selected_label = candidates[0]
            out_labels.append(selected_label)
            out_confidences.append(conf)
            unknown_mask.append(False)
            continue

        # Global fallback: only return top class if it is strong enough.
        fallback_idx = int(np.argmax(row))
        fallback_conf = float(row[fallback_idx])
        if fallback_conf >= global_threshold:
            out_labels.append(str(class_names[fallback_idx]))
            out_confidences.append(fallback_conf)
            unknown_mask.append(False)
        else:
            out_labels.append(unknown_label)
            out_confidences.append(fallback_conf)
            unknown_mask.append(True)

    return (
        np.asarray(out_labels, dtype=object),
        np.asarray(out_confidences, dtype=float),
        np.asarray(unknown_mask, dtype=bool),
    )


def tune_thresholds_from_validation(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    benign_labels: Optional[Iterable[str]] = None,
    unknown_label: str = "UNKNOWN",
    class_precision_targets: Optional[Mapping[str, float]] = None,
    default_precision_target: float = 0.8,
    min_recall: float = 0.2,
    threshold_grid: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Tune per-class confidence thresholds on validation predictions.

    Strategy:
    - For each class, find a threshold that satisfies target precision while
      maintaining minimum recall where possible.
    - If constraints cannot be satisfied, use the best utility fallback.

    This is intentionally precision-biased to reduce IDS false alarms.
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be 2D")
    if probabilities.shape[1] != len(class_names):
        raise ValueError("class_names length mismatch")

    y_true = np.asarray(y_true)
    class_names = [str(c) for c in class_names]
    benign = set(DEFAULT_BENIGN_LABELS if benign_labels is None else benign_labels)
    precision_targets = dict(class_precision_targets or {})

    if threshold_grid is None:
        threshold_grid = np.linspace(0.30, 0.99, 70)

    class_thresholds: Dict[str, float] = {}
    diagnostics: Dict[str, Dict[str, float]] = {}

    for idx, cls in enumerate(class_names):
        scores = probabilities[:, idx]
        truth = y_true == idx

        target_precision = float(precision_targets.get(cls, default_precision_target))
        cls_min_recall = min_recall
        if cls in benign:
            target_precision = 0.60
            cls_min_recall = 0.50

        best_feasible: Optional[Tuple[float, float, float, float]] = None
        best_fallback: Optional[Tuple[float, float, float, float]] = None
        # tuple: threshold, precision, recall, utility

        for thr in threshold_grid:
            pred_pos = scores >= thr

            tp = int(np.sum(pred_pos & truth))
            fp = int(np.sum(pred_pos & (~truth)))
            fn = int(np.sum((~pred_pos) & truth))
            tn = int(np.sum((~pred_pos) & (~truth)))

            precision = _safe_div(tp, tp + fp)
            recall = _safe_div(tp, tp + fn)
            fpr = _safe_div(fp, fp + tn)

            utility = (2.5 * precision) + (1.0 * recall) - (2.0 * fpr)

            candidate = (float(thr), precision, recall, utility)
            if best_fallback is None or utility > best_fallback[3]:
                best_fallback = candidate

            if precision >= target_precision and recall >= cls_min_recall:
                if best_feasible is None or utility > best_feasible[3]:
                    best_feasible = candidate

        selected = best_feasible or best_fallback
        if selected is None:
            selected = (0.7, 0.0, 0.0, -1.0)

        class_thresholds[cls] = round(float(selected[0]), 4)
        diagnostics[cls] = {
            "threshold": round(float(selected[0]), 4),
            "precision": round(float(selected[1]), 4),
            "recall": round(float(selected[2]), 4),
            "utility": round(float(selected[3]), 4),
            "target_precision": round(target_precision, 4),
            "min_recall": round(cls_min_recall, 4),
            "support": int(np.sum(truth)),
        }

    attack_thresholds = [
        v for k, v in class_thresholds.items()
        if k not in benign
    ]
    global_threshold = float(np.median(attack_thresholds)) if attack_thresholds else 0.7

    # Optional class-specific risk weights. >1.0 means stricter threshold.
    class_risk_weights = {
        cls: (1.0 if cls in benign else 1.15)
        for cls in class_names
    }

    return {
        "type": "probability_threshold_policy",
        "unknown_label": unknown_label,
        "global_threshold": round(global_threshold, 4),
        "class_thresholds": class_thresholds,
        "class_risk_weights": class_risk_weights,
        "diagnostics": diagnostics,
        "benign_labels": sorted(benign),
    }
