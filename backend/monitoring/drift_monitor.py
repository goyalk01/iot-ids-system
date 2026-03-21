"""
Runtime monitoring and drift heuristics for IDS decisions.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

import numpy as np


@dataclass
class PredictionEvent:
    timestamp: float
    label: str
    confidence: float
    is_unknown: bool
    is_attack: bool


class DriftMonitor:
    """
    Runtime monitoring for IDS model drift detection.

    Monitors:
    - Unknown/uncertain prediction rate
    - Confidence distribution shifts (KL divergence, PSI)
    - Per-class precision/recall from operator feedback

    Production thresholds are intentionally aggressive to catch
    drift early rather than missing degradation.
    """

    def __init__(
        self,
        window_size: int = 2000,
        unknown_rate_alert: float = 0.15,  # PRODUCTION: 15% unknown = alert
        low_confidence_alert: float = 0.55,  # PRODUCTION: P10 confidence < 55%
        kl_alert_threshold: float = 0.10,  # PRODUCTION: Lower for distribution shift
        psi_alert_threshold: float = 0.15,  # PRODUCTION: PSI > 0.15 = significant drift
        baseline_size: int = 500,
    ) -> None:
        self.window_size = max(100, int(window_size))
        self.unknown_rate_alert = float(unknown_rate_alert)
        self.low_confidence_alert = float(low_confidence_alert)
        self.kl_alert_threshold = float(kl_alert_threshold)
        self.psi_alert_threshold = float(psi_alert_threshold)
        self.baseline_size = max(100, int(baseline_size))
        self._events: Deque[PredictionEvent] = deque(maxlen=self.window_size)
        self._baseline_hist: Optional[np.ndarray] = None
        self._hist_edges = np.linspace(0.0, 1.0, 11)

        # Feedback-based metrics (from validated labels)
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._tn = 0
        self._per_class_tp: Counter[str] = Counter()
        self._per_class_fp: Counter[str] = Counter()
        self._per_class_fn: Counter[str] = Counter()
        self._baseline_resets: int = 0
        self._last_baseline_reset_ts: float = 0.0

    def record_prediction(self, label: str, confidence: float, is_unknown: bool, is_attack: bool) -> None:
        self._events.append(
            PredictionEvent(
                timestamp=time.time(),
                label=str(label),
                confidence=float(confidence),
                is_unknown=bool(is_unknown),
                is_attack=bool(is_attack),
            )
        )

    def record_feedback(self, true_label: str, predicted_label: str, true_is_attack: bool, predicted_is_attack: bool) -> None:
        if predicted_is_attack and true_is_attack:
            self._tp += 1
        elif predicted_is_attack and (not true_is_attack):
            self._fp += 1
        elif (not predicted_is_attack) and true_is_attack:
            self._fn += 1
        else:
            self._tn += 1

        if predicted_label == true_label:
            self._per_class_tp[true_label] += 1
        else:
            self._per_class_fp[predicted_label] += 1
            self._per_class_fn[true_label] += 1

    def reset_baseline(self) -> None:
        """DRIFT MONITOR FIX: Reset baseline after model retraining.
        
        Call this method after deploying a new model to reset drift detection
        and establish a new baseline distribution.
        """
        self._baseline_hist = None
        self._events.clear()
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._tn = 0
        self._per_class_tp.clear()
        self._per_class_fp.clear()
        self._per_class_fn.clear()
        self._baseline_resets += 1
        self._last_baseline_reset_ts = time.time()

    def _safe_div(self, n: float, d: float) -> float:
        return float(n / d) if d else 0.0

    def _to_distribution(self, values: np.ndarray) -> np.ndarray:
        hist, _ = np.histogram(values, bins=self._hist_edges)
        probs = hist.astype(float)
        total = np.sum(probs)
        if total <= 0:
            return np.ones_like(probs) / len(probs)
        probs = probs / total
        eps = 1e-6
        probs = np.clip(probs, eps, None)
        probs = probs / np.sum(probs)
        return probs

    def _kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        return float(np.sum(p * np.log(p / q)))

    def _psi(self, expected: np.ndarray, actual: np.ndarray) -> float:
        return float(np.sum((actual - expected) * np.log(actual / expected)))

    def get_metrics(self) -> Dict[str, object]:
        events = list(self._events)
        total = len(events)
        if total == 0:
            return {
                "window_size": self.window_size,
                "events": 0,
                "unknown_rate": 0.0,
                "attack_rate": 0.0,
                "confidence_mean": 0.0,
                "confidence_p10": 0.0,
                "confidence_p90": 0.0,
                "fpr": 0.0,
                "fnr": 0.0,
                "per_class_precision": {},
                "per_class_recall": {},
                "drift_alerts": [],
                "baseline_resets": self._baseline_resets,
                "last_baseline_reset_ts": self._last_baseline_reset_ts,
            }

        confidences = sorted([e.confidence for e in events])
        conf_arr = np.asarray(confidences, dtype=float)
        unknown_rate = sum(1 for e in events if e.is_unknown) / total
        attack_rate = sum(1 for e in events if e.is_attack) / total

        p10_idx = max(0, int(0.10 * (len(confidences) - 1)))
        p90_idx = max(0, int(0.90 * (len(confidences) - 1)))

        fpr = self._safe_div(self._fp, self._fp + self._tn)
        fnr = self._safe_div(self._fn, self._fn + self._tp)

        labels = set(self._per_class_tp.keys()) | set(self._per_class_fp.keys()) | set(self._per_class_fn.keys())
        per_class_precision = {
            lbl: round(self._safe_div(self._per_class_tp[lbl], self._per_class_tp[lbl] + self._per_class_fp[lbl]), 4)
            for lbl in labels
        }
        per_class_recall = {
            lbl: round(self._safe_div(self._per_class_tp[lbl], self._per_class_tp[lbl] + self._per_class_fn[lbl]), 4)
            for lbl in labels
        }

        drift_alerts = []
        if unknown_rate >= self.unknown_rate_alert:
            drift_alerts.append(f"unknown_rate high: {unknown_rate:.3f}")
        if confidences[p10_idx] <= self.low_confidence_alert:
            drift_alerts.append(f"confidence_p10 low: {confidences[p10_idx]:.3f}")

        current_dist = self._to_distribution(conf_arr)
        if self._baseline_hist is None and total >= self.baseline_size:
            self._baseline_hist = current_dist

        kl_div = 0.0
        psi_score = 0.0
        if self._baseline_hist is not None:
            kl_div = self._kl_divergence(self._baseline_hist, current_dist)
            psi_score = self._psi(self._baseline_hist, current_dist)
            if kl_div >= self.kl_alert_threshold:
                drift_alerts.append(f"confidence_kl high: {kl_div:.3f}")
            if psi_score >= self.psi_alert_threshold:
                drift_alerts.append(f"confidence_psi high: {psi_score:.3f}")

        return {
            "window_size": self.window_size,
            "events": total,
            "unknown_rate": round(unknown_rate, 4),
            "attack_rate": round(attack_rate, 4),
            "confidence_mean": round(float(statistics.fmean(confidences)), 4),
            "confidence_p10": round(float(confidences[p10_idx]), 4),
            "confidence_p90": round(float(confidences[p90_idx]), 4),
            "confidence_kl": round(kl_div, 4),
            "confidence_psi": round(psi_score, 4),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "per_class_precision": per_class_precision,
            "per_class_recall": per_class_recall,
            "drift_alerts": drift_alerts,
            "baseline_resets": self._baseline_resets,
            "last_baseline_reset_ts": round(self._last_baseline_reset_ts, 3),
        }
