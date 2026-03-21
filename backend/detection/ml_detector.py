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
    is_uncertain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "model_name": self.model_name,
            "feature_hash": self.feature_hash,
            "is_attack": self.is_attack,
            "is_uncertain": self.is_uncertain,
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
        decision_policy_path: Optional[str | Path] = None,
        model_hash_path: Optional[str | Path] = None,
        enforce_model_integrity: bool = True,  # SECURITY: Default to True for production
        confidence_threshold: float = 0.6,
        feature_names: Optional[List[str]] = None,
        strict_feature_schema: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.label_encoder_path = (
            Path(label_encoder_path) if label_encoder_path else None
        )
        self.decision_policy_path = (
            Path(decision_policy_path) if decision_policy_path else None
        )
        self.model_hash_path = (
            Path(model_hash_path) if model_hash_path else None
        )
        self.enforce_model_integrity = enforce_model_integrity
        self.confidence_threshold = confidence_threshold
        self.feature_names = feature_names
        self.strict_feature_schema = strict_feature_schema

        self._model: Any = None
        self._label_encoder: Any = None
        self._decision_policy: Optional[Dict[str, Any]] = None
        self._scaler = FeatureScaler(strict_schema=self.strict_feature_schema)
        self._loaded = False
        self._load_error: Optional[str] = None
        self._feature_schema_hash: Optional[str] = None

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _verify_with_sidecar(self, artifact_path: Path, required: bool = True) -> None:
        sidecar = artifact_path.with_suffix(artifact_path.suffix + ".sha256")
        if not sidecar.exists():
            if required:
                raise ValueError(f"Missing checksum sidecar: {sidecar}")
            logger.warning("Checksum sidecar not found for optional artifact: %s", artifact_path)
            return

        expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
        actual = self._sha256(artifact_path)
        if expected.lower() != actual.lower():
            raise ValueError(f"Integrity check failed for {artifact_path.name}")

    def _verify_model_integrity(self) -> None:
        if not self.enforce_model_integrity:
            return

        if self.model_hash_path is not None:
            if not self.model_hash_path.exists():
                raise ValueError(f"Model integrity enabled but hash file is missing: {self.model_hash_path}")
            expected = self.model_hash_path.read_text(encoding="utf-8").strip().split()[0]
            actual = self._sha256(self.model_path)
            if expected.lower() != actual.lower():
                raise ValueError("Model integrity check failed: SHA256 mismatch")
        else:
            self._verify_with_sidecar(self.model_path, required=True)

        self._verify_with_sidecar(self.scaler_path, required=True)
        if self.label_encoder_path and self.label_encoder_path.exists():
            self._verify_with_sidecar(self.label_encoder_path, required=False)

        policy_path = self.decision_policy_path if self.decision_policy_path else self.model_path.with_name("decision_policy.json")
        if policy_path.exists():
            self._verify_with_sidecar(policy_path, required=False)

    # Allowed scikit-learn model types for security validation
    _ALLOWED_MODEL_TYPES = frozenset({
        "RandomForestClassifier",
        "KNeighborsClassifier",
        "GradientBoostingClassifier",
        "ExtraTreesClassifier",
        "DecisionTreeClassifier",
        "AdaBoostClassifier",
        "BaggingClassifier",
    })

    # ---- lifecycle --------------------------------------------------------
    def load(self) -> None:
        """Deserialise model, scaler, and (optionally) label encoder."""
        import joblib

        self._load_error = None

        if not self.model_path.exists():
            self._load_error = f"Model file not found: {self.model_path}"
            logger.warning(self._load_error)
            return
        if not self.scaler_path.exists():
            self._load_error = f"Scaler file not found: {self.scaler_path}"
            logger.warning(self._load_error)
            return

        try:
            # SECURITY: Always verify integrity BEFORE loading untrusted pickle
            self._verify_model_integrity()

            # Load and validate model type for security
            loaded_model = joblib.load(self.model_path)
            model_type_name = type(loaded_model).__name__
            if model_type_name not in self._ALLOWED_MODEL_TYPES:
                raise ValueError(
                    f"Loaded object type '{model_type_name}' is not an allowed model type. "
                    f"Allowed: {sorted(self._ALLOWED_MODEL_TYPES)}"
                )
            self._model = loaded_model
            self._scaler.load(str(self.scaler_path))
        except Exception as exc:
            self._load_error = str(exc)
            logger.critical("Failed to load ML artifacts: %s", exc)
            self._loaded = False
            return

        if self.label_encoder_path and self.label_encoder_path.exists():
            self._label_encoder = joblib.load(self.label_encoder_path)
            logger.info("Label encoder loaded from %s", self.label_encoder_path)

        policy_path = self.decision_policy_path
        if policy_path is None:
            policy_path = self.model_path.with_name("decision_policy.json")
        if policy_path.exists():
            try:
                self._decision_policy = json.loads(policy_path.read_text(encoding="utf-8"))
                logger.info("Decision policy loaded from %s", policy_path)
            except Exception as exc:
                self._decision_policy = None
                logger.error("Decision policy could not be parsed (%s): %s", policy_path, exc)
        else:
            logger.warning("Decision policy not found at %s; fallback threshold path will be used", policy_path)

        # SCHEMA FIX: Load and validate feature schema if available
        self._load_feature_schema()

        self._loaded = True
        model_type = type(self._model).__name__
        logger.info(
            "ML Detector ready – model=%s (%s), threshold=%.2f",
            self.model_path.name,
            model_type,
            self.confidence_threshold,
        )

    def _load_feature_schema(self) -> None:
        """Load feature schema from sidecar file for validation.
        
        SCHEMA FIX: Loads feature names to validate incoming data matches training features.
        """
        schema_path = self.model_path.with_name("model_features.json")
        if not schema_path.exists():
            logger.debug("Feature schema file not found at %s", schema_path)
            return
        
        try:
            schema_data = json.loads(schema_path.read_text(encoding="utf-8"))
            if "feature_names" in schema_data:
                self.feature_names = schema_data["feature_names"]
                self._feature_schema_hash = schema_data.get("feature_schema_hash")
                logger.info("Loaded schema with %d features from %s", len(self.feature_names), schema_path)
                
                if "feature_count" in schema_data and schema_data["feature_count"] != len(self.feature_names):
                    logger.warning(
                        "Feature schema mismatch: expected %d, got %d",
                        schema_data["feature_count"], len(self.feature_names)
                    )
        except Exception as exc:
            logger.warning("Failed to load feature schema from %s: %s", schema_path, exc)

        if self._decision_policy is not None:
            policy_hash = self._decision_policy.get("feature_schema_hash")
            if policy_hash:
                self._feature_schema_hash = str(policy_hash)
            policy_features = self._decision_policy.get("feature_names")
            if policy_features and self.feature_names and list(policy_features) != list(self.feature_names):
                raise ValueError("Feature schema mismatch between decision policy and feature schema artifact")

    def _validate_feature_schema(self, feature_dict: Dict[str, float]) -> None:
        """Validate that incoming features match the expected schema.
        
        SCHEMA FIX: Detects feature mismatch early and logs warnings.
        """
        if not self.feature_names:
            return
        
        incoming_keys = set(feature_dict.keys())
        expected_keys = set(self.feature_names)
        
        missing_keys = expected_keys - incoming_keys
        extra_keys = incoming_keys - expected_keys
        
        if missing_keys:
            raise ValueError(f"Feature schema mismatch: missing features {sorted(missing_keys)}")
        
        if extra_keys:
            logger.debug("Ignoring extra runtime features not used by model: %s", sorted(extra_keys))

        if self._feature_schema_hash:
            incoming_hash = hashlib.sha256(
                json.dumps(self.feature_names, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if incoming_hash != self._feature_schema_hash:
                raise ValueError(
                    "Feature schema hash mismatch between runtime contract and model artifacts"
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

        # SCHEMA FIX: Validate incoming features
        if self.feature_names and self.strict_feature_schema:
            self._validate_feature_schema(feature_dict)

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

            is_uncertain = False
            unknown_label = "UNKNOWN"
            if self._decision_policy is not None:
                class_thresholds = self._decision_policy.get("class_thresholds", {})
                global_threshold = float(self._decision_policy.get("global_threshold", self.confidence_threshold))
                unknown_label = str(self._decision_policy.get("unknown_label", "UNKNOWN"))
                threshold = float(class_thresholds.get(label, global_threshold))
                if confidence < threshold:
                    label = unknown_label
                    is_uncertain = True
            else:
                is_attack_tmp = label not in self.BENIGN_LABELS
                if is_attack_tmp and confidence < self.confidence_threshold:
                    return None  # fallback behavior when no policy is configured

            is_attack = (label not in self.BENIGN_LABELS) and (label != unknown_label) and (not is_uncertain)

            fhash = hashlib.sha256(
                json.dumps(feature_dict, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]

            return DetectionResult(
                label=label,
                confidence=round(confidence, 4),
                model_name=self.model_path.stem,
                feature_hash=fhash,
                is_attack=is_attack,
                is_uncertain=is_uncertain,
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
