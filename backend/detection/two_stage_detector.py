"""
Two-stage IDS detector.

Stage 1: binary attack gate (attack vs benign)
Stage 2: attack-type classifier (only if stage 1 predicts attack)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from backend.detection.ml_detector import DetectionResult, MLDetector


@dataclass
class TwoStagePaths:
    stage1_model: Path
    stage1_scaler: Path
    stage1_label_encoder: Optional[Path]
    stage1_policy: Optional[Path]
    stage1_hash: Optional[Path]

    stage2_model: Path
    stage2_scaler: Path
    stage2_label_encoder: Optional[Path]
    stage2_policy: Optional[Path]
    stage2_hash: Optional[Path]


class TwoStageMLDetector:
    def __init__(
        self,
        paths: TwoStagePaths,
        confidence_threshold: float = 0.6,
        enforce_model_integrity: bool = True,
        strict_feature_schema: bool = True,
        stage1_attack_labels: Optional[set[str]] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.stage1 = MLDetector(
            model_path=paths.stage1_model,
            scaler_path=paths.stage1_scaler,
            label_encoder_path=paths.stage1_label_encoder,
            decision_policy_path=paths.stage1_policy,
            model_hash_path=paths.stage1_hash,
            enforce_model_integrity=enforce_model_integrity,
            confidence_threshold=confidence_threshold,
            strict_feature_schema=strict_feature_schema,
        )
        self.stage2 = MLDetector(
            model_path=paths.stage2_model,
            scaler_path=paths.stage2_scaler,
            label_encoder_path=paths.stage2_label_encoder,
            decision_policy_path=paths.stage2_policy,
            model_hash_path=paths.stage2_hash,
            enforce_model_integrity=enforce_model_integrity,
            confidence_threshold=confidence_threshold,
            strict_feature_schema=strict_feature_schema,
        )
        self.stage1_attack_labels = stage1_attack_labels or {"ATTACK", "attack", "1", "True", "true"}

    @property
    def model_path(self) -> Path:
        return self.stage2.model_path

    def load(self) -> None:
        self.stage1.load()
        self.stage2.load()
        if self.stage1.feature_names and self.stage2.feature_names:
            if list(self.stage1.feature_names) != list(self.stage2.feature_names):
                raise ValueError("Two-stage feature pipeline mismatch: stage1 and stage2 feature schemas differ")

    @property
    def is_ready(self) -> bool:
        return self.stage1.is_ready and self.stage2.is_ready

    def predict(self, feature_dict: Dict[str, float]) -> Optional[DetectionResult]:
        if not self.is_ready:
            return None

        s1 = self.stage1.predict(feature_dict)
        if s1 is None:
            return None

        stage1_attack = s1.label in self.stage1_attack_labels and not s1.is_uncertain
        if not stage1_attack:
            return DetectionResult(
                label="BENIGN",
                confidence=s1.confidence,
                model_name="two_stage",
                feature_hash=s1.feature_hash,
                is_attack=False,
                is_uncertain=s1.is_uncertain,
            )

        s2 = self.stage2.predict(feature_dict)
        if s2 is None:
            return DetectionResult(
                label="UNKNOWN",
                confidence=s1.confidence,
                model_name="two_stage",
                feature_hash=s1.feature_hash,
                is_attack=False,
                is_uncertain=True,
            )

        return DetectionResult(
            label=s2.label,
            confidence=s2.confidence,
            model_name="two_stage",
            feature_hash=s2.feature_hash,
            is_attack=s2.is_attack,
            is_uncertain=s2.is_uncertain,
        )
