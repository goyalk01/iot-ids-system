"""
Two-stage IDS training pipeline.

Stage 1: Binary ATTACK vs BENIGN gate
Stage 2: Multi-class attack typing (existing training pipeline)

Outputs all runtime-compatible artifacts and checksum sidecars.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml_pipeline.data_preprocessing import clean_data, encode_labels, load_dataset, scale_features
from ml_pipeline.decision_policy import DEFAULT_BENIGN_LABELS, tune_thresholds_from_validation
from ml_pipeline.evaluate_model import full_evaluation
from ml_pipeline.feature_selection import select_features
from ml_pipeline.train_model import train as train_stage2

logger = logging.getLogger("ids.ml_pipeline.train_two_stage")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "cicids2017"
DEFAULT_OUTPUT_DIR = BASE_DIR / "ml_pipeline" / "models"


def _write_sha256(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    out = path.with_suffix(path.suffix + ".sha256")
    out.write_text(digest + "\n", encoding="utf-8")
    return out


def _binary_label(raw_label: str) -> str:
    lbl = str(raw_label).strip()
    if lbl in DEFAULT_BENIGN_LABELS:
        return "BENIGN"
    return "ATTACK"


def _build_resampler(name: str, y_train: np.ndarray, random_state: int):
    if name == "none":
        return None

    try:
        from imblearn.combine import SMOTEENN
        from imblearn.over_sampling import ADASYN, SMOTE
    except ImportError as exc:
        raise ImportError("imbalanced-learn is required for resampling") from exc

    unique, counts = np.unique(y_train, return_counts=True)
    min_count = int(np.min(counts))
    if min_count < 2:
        return None
    if min_count < 6:
        logger.warning(
            "Stage1 minority class count (%d) too small for safe SMOTE/ADASYN; disabling resampling.",
            min_count,
        )
        return None
    k_neighbors = max(1, min(4, min_count - 1))

    if name == "smote":
        return SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    if name == "adasyn":
        return ADASYN(n_neighbors=k_neighbors, random_state=random_state)
    if name == "smoteenn":
        return SMOTEENN(smote=SMOTE(k_neighbors=k_neighbors, random_state=random_state), random_state=random_state)
    raise ValueError(f"Unknown resampler: {name}")


def train_stage1_binary(
    data_dir: str | Path,
    output_dir: str | Path,
    test_size: float = 0.2,
    top_k_features: int = 30,
    resampler: str = "smote",
    calibration_size: float = 0.15,
    random_state: int = 42,
    sample_frac: Optional[float] = None,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    logger.info("Stage 1: loading and cleaning data")
    df = load_dataset(data_dir, sample_frac=sample_frac, random_state=random_state)
    df = clean_data(df)

    logger.info("Stage 1: mapping labels to ATTACK/BENIGN")
    df = df.copy()
    df["label"] = df["label"].astype(str).map(_binary_label)

    le_path = output_dir / "stage1_label_encoder.pkl"
    df, label_encoder = encode_labels(df, encoder_path=le_path)

    X_df = df.drop(columns=["label"])
    y = df["label"].values

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    fs_df = X_train_df.copy()
    fs_df["label"] = y_train
    selected = select_features(fs_df, top_k=top_k_features, variance_threshold=0.0, correlation_threshold=0.98)
    selected = [c for c in selected if c in X_train_df.columns]

    X_train_raw = X_train_df[selected].values
    X_test_raw = X_test_df[selected].values

    scaler_path = output_dir / "stage1_scaler.pkl"
    X_train, X_test, _ = scale_features(X_train_raw, X_test_raw, selected, scaler_path=scaler_path)

    X_model_train, X_calib, y_model_train, y_calib = train_test_split(
        X_train,
        y_train,
        test_size=calibration_size,
        stratify=y_train,
        random_state=random_state,
    )

    resampler_obj = _build_resampler(resampler, y_model_train, random_state)
    if resampler_obj is not None:
        X_fit, y_fit = resampler_obj.fit_resample(X_model_train, y_model_train)
    else:
        X_fit, y_fit = X_model_train, y_model_train

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=8,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_fit, y_fit)

    class_names = [str(c) for c in label_encoder.classes_]
    calib_prob = model.predict_proba(X_calib)
    decision_policy = tune_thresholds_from_validation(
        y_true=y_calib,
        probabilities=calib_prob,
        class_names=class_names,
        benign_labels={"BENIGN", "benign"},
        unknown_label="UNKNOWN",
        class_precision_targets={"ATTACK": 0.93},
        default_precision_target=0.85,
        min_recall=0.35,
    )

    policy_path = output_dir / "stage1_decision_policy.json"
    policy_path.write_text(json.dumps(decision_policy, indent=2), encoding="utf-8")

    metrics = full_evaluation(
        model,
        X_test,
        y_test,
        label_encoder=label_encoder,
        decision_policy=decision_policy,
        benign_labels={"BENIGN", "benign"},
        unknown_label="UNKNOWN",
        output_dir=output_dir / "stage1_eval",
    )

    model_path = output_dir / "stage1_model.pkl"
    joblib.dump(model, model_path)

    (output_dir / "stage1_feature_names.txt").write_text("\n".join(selected), encoding="utf-8")

    model_hash = _write_sha256(model_path)
    scaler_hash = _write_sha256(scaler_path)
    le_hash = _write_sha256(le_path)
    policy_hash = _write_sha256(policy_path)

    elapsed = time.time() - t0
    stage1_meta = {
        "stage": "stage1_binary",
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "label_encoder_path": str(le_path),
        "decision_policy_path": str(policy_path),
        "feature_names_path": str(output_dir / "stage1_feature_names.txt"),
        "model_hash_path": str(model_hash),
        "scaler_hash_path": str(scaler_hash),
        "label_encoder_hash_path": str(le_hash),
        "decision_policy_hash_path": str(policy_hash),
        "training_time_s": round(elapsed, 2),
        "resampler": resampler,
        "metrics": metrics,
    }

    (output_dir / "stage1_metadata.json").write_text(json.dumps(stage1_meta, indent=2), encoding="utf-8")
    return stage1_meta


def train_two_stage(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    sample_frac: Optional[float] = None,
    random_state: int = 42,
    stage1_resampler: str = "smote",
    stage2_resampler: str = "smote",
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Training stage 1 (binary gate)")
    stage1 = train_stage1_binary(
        data_dir=data_dir,
        output_dir=output_dir,
        sample_frac=sample_frac,
        random_state=random_state,
        resampler=stage1_resampler,
    )

    logger.info("Training stage 2 (multi-class type classifier)")
    shared_feature_file = output_dir / "stage1_feature_names.txt"
    if not shared_feature_file.exists():
        raise ValueError("Stage1 feature file missing; cannot enforce shared two-stage feature pipeline")

    stage2 = train_stage2(
        data_dir=data_dir,
        model_type="rf",
        sample_frac=sample_frac,
        output_dir=output_dir,
        random_state=random_state,
        resampler=stage2_resampler,
        rare_class_strategy="merge",
        min_class_count=20,
        class_weight_mode="auto",
        calibration_size=0.15,
        merge_web_attacks=True,
        forced_feature_names=[
            line.strip()
            for line in shared_feature_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ],
    )

    summary = {
        "stage1": stage1,
        "stage2": stage2,
    }
    (output_dir / "two_stage_training_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)-8s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Train two-stage IDS models")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--sample", type=float, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--stage1-resampler", type=str, default="smote", choices=["none", "smote", "adasyn", "smoteenn"])
    parser.add_argument("--stage2-resampler", type=str, default="smote", choices=["none", "smote", "adasyn", "smoteenn"])
    args = parser.parse_args()

    results = train_two_stage(
        data_dir=args.data_dir,
        output_dir=args.output,
        sample_frac=args.sample,
        random_state=args.random_state,
        stage1_resampler=args.stage1_resampler,
        stage2_resampler=args.stage2_resampler,
    )

    print("\nTwo-stage training completed:")
    print(json.dumps({
        "stage1_model": results["stage1"]["model_path"],
        "stage2_model": results["stage2"]["model_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
