"""
Machine-Learning Anomaly Detection Engine
==========================================
Loads pre-trained models (Random Forest, KNN) and classifies incoming
flow-feature vectors in real time.

Architecture
------------
``MLDetector`` wraps one or more scikit-learn models.  During inference it:

1. Receives a feature dict from the ``FeatureExtractor``.
2. Scales features using the persisted ``StandardScaler``.
3. Predicts a label + probability via the loaded model.
4. Returns a ``DetectionResult`` if the confidence exceeds the threshold.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.feature_engineering.extractor import FeatureScaler

logger = logging.getLogger("ids.detection.ml")


# ---------------------------------------------------------------------------
# Detection result
# ---------------------------------------------------------------------------
@dataclass
class DetectionResult:
    """Outcome of an ML classification."""

    label: str
    confidence: float
    model_name: str
    feature_hash: str = ""
    is_attack: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "model_name": self.model_name,
            "feature_hash": self.feature_hash,
            "is_attack": self.is_attack,
        }


# ---------------------------------------------------------------------------
# ML Detector
# ---------------------------------------------------------------------------
class MLDetector:
    """
    Real-time ML-based anomaly detector.

    Parameters
    ----------
    model_path : Path or str
        Path to the serialised scikit-learn model (joblib).
    scaler_path : Path or str
        Path to the serialised scaler artifact.
    label_encoder_path : Path or str, optional
        Path to a serialised ``LabelEncoder`` for decoding numeric labels.
    confidence_threshold : float
        Minimum predicted probability to flag as anomaly.
    """

    BENIGN_LABELS = {"BENIGN", "benign", "Normal", "normal", "0"}

    def __init__(
        self,
        model_path: str | Path,
        scaler_path: str | Path,
        label_encoder_path: Optional[str | Path] = None,
        confidence_threshold: float = 0.6,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.label_encoder_path = (
            Path(label_encoder_path) if label_encoder_path else None
        )
        self.confidence_threshold = confidence_threshold
        self.feature_names = feature_names

        self._model: Any = None
        self._label_encoder: Any = None
        self._scaler = FeatureScaler()
        self._loaded = False

    # ---- lifecycle --------------------------------------------------------
    def load(self) -> None:
        """Deserialise model, scaler, and (optionally) label encoder."""
        import joblib

        if not self.model_path.exists():
            logger.warning("Model file not found: %s", self.model_path)
            return
        if not self.scaler_path.exists():
            logger.warning("Scaler file not found: %s", self.scaler_path)
            return

        self._model = joblib.load(self.model_path)
        self._scaler.load(str(self.scaler_path))

        if self.label_encoder_path and self.label_encoder_path.exists():
            self._label_encoder = joblib.load(self.label_encoder_path)
            logger.info("Label encoder loaded from %s", self.label_encoder_path)

        self._loaded = True
        model_type = type(self._model).__name__
        logger.info(
            "ML Detector ready – model=%s (%s), threshold=%.2f",
            self.model_path.name,
            model_type,
            self.confidence_threshold,
        )

    @property
    def is_ready(self) -> bool:
        return self._loaded

    # ---- inference --------------------------------------------------------
    def predict(self, feature_dict: Dict[str, float]) -> Optional[DetectionResult]:
        """
        Classify a single feature vector.

        Returns ``DetectionResult`` if the prediction has sufficient
        confidence, otherwise ``None``.
        """
        if not self._loaded:
            logger.debug("Detector not loaded – skipping prediction.")
            return None

        try:
            scaled = self._scaler.transform(feature_dict).reshape(1, -1)

            # Probability prediction
            if hasattr(self._model, "predict_proba"):
                probas = self._model.predict_proba(scaled)[0]
                pred_idx = int(np.argmax(probas))
                confidence = float(probas[pred_idx])
            else:
                raw_pred = self._model.predict(scaled)[0]
                # Handle both numeric and string-typed predictions
                if hasattr(self._model, "classes_"):
                    pred_idx = int(np.where(self._model.classes_ == raw_pred)[0][0])
                else:
                    pred_idx = int(raw_pred)
                confidence = 1.0  # no proba available

            # Decode label
            if self._label_encoder is not None:
                label = str(self._label_encoder.inverse_transform([pred_idx])[0])
            else:
                classes = getattr(self._model, "classes_", None)
                label = str(classes[pred_idx]) if classes is not None else str(pred_idx)

            is_attack = label not in self.BENIGN_LABELS

            if is_attack and confidence < self.confidence_threshold:
                return None  # below threshold – treat as benign

            fhash = hashlib.sha256(
                json.dumps(feature_dict, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]

            return DetectionResult(
                label=label,
                confidence=round(confidence, 4),
                model_name=self.model_path.stem,
                feature_hash=fhash,
                is_attack=is_attack,
            )
        except Exception as exc:
            logger.error("ML prediction error: %s", exc, exc_info=True)
            return None

    def predict_batch(
        self, feature_dicts: List[Dict[str, float]]
    ) -> List[Optional[DetectionResult]]:
        """Run ``predict`` on multiple feature dicts.

        Uses vectorised scaling when possible for better throughput.
        """
        if not self._loaded or not feature_dicts:
            return [None] * len(feature_dicts)
        return [self.predict(fd) for fd in feature_dicts]
