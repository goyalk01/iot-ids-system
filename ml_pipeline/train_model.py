"""
Model Training Pipeline
=======================
End-to-end training pipeline for the IDS machine-learning models.

Supported models
----------------
* **Random Forest** – high accuracy, embarrassingly parallel
* **K-Nearest Neighbours** – simple, distance-based anomaly detection

Pipeline steps
--------------
1. Load & clean data  (``data_preprocessing``)
2. Encode labels
3. Feature selection   (``feature_selection``)
4. Train / test split
5. Feature scaling
6. Model training (with cross-validation & optional hyper-parameter search)
7. Evaluation
8. Model serialisation

Usage::

    python -m ml_pipeline.train_model --data-dir data/cicids2017 --model rf
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

# Project imports
from ml_pipeline.data_preprocessing import (
    clean_data,
    encode_labels,
    load_dataset,
    scale_features,
)
from ml_pipeline.decision_policy import DEFAULT_BENIGN_LABELS, tune_thresholds_from_validation
from ml_pipeline.feature_selection import select_features
from ml_pipeline.evaluate_model import full_evaluation

logger = logging.getLogger("ids.ml_pipeline.train")

# Defaults
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "cicids2017"
MODEL_DIR = BASE_DIR / "ml_pipeline" / "models"

# Labels below this count are either merged or dropped depending on strategy.
DEFAULT_MIN_CLASS_COUNT = 20

# Canonical merged class for CICIDS web attacks.
WEB_ATTACK_CLASS = "Web Attack"


def _normalise_label_name(label: str) -> str:
    """Normalise label strings to make merge rules robust to dataset variants."""
    txt = str(label).strip().replace("�", "-")
    txt = re.sub(r"\s+", " ", txt)
    return txt


def _merge_web_attack_variants(label: str) -> str:
    """Collapse CICIDS web attack variants into one class."""
    original = _normalise_label_name(label)
    probe = re.sub(r"[^a-z0-9]+", " ", original.lower()).strip()
    if "web attack" in probe:
        return WEB_ATTACK_CLASS
    if probe in {"xss", "sql injection", "brute force"}:
        return WEB_ATTACK_CLASS
    return original


def _apply_label_policy(
    labels: List[str],
    rare_class_strategy: str,
    min_class_count: int,
    merge_web_attacks: bool,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Apply class-policy rules before encoding/splitting.

    rare_class_strategy:
        keep  -> keep all classes
        merge -> merge classes below min_class_count into RARE_ATTACK
        drop  -> remove samples from classes below min_class_count
    """
    labels_processed = [_normalise_label_name(x) for x in labels]
    if merge_web_attacks:
        labels_processed = [_merge_web_attack_variants(x) for x in labels_processed]

    counts = Counter(labels_processed)
    rare = sorted([k for k, v in counts.items() if v < min_class_count])
    meta: Dict[str, Any] = {
        "rare_classes": rare,
        "class_counts_before": dict(sorted(counts.items(), key=lambda kv: kv[0])),
        "rare_class_strategy": rare_class_strategy,
    }

    if not rare:
        meta["rows_dropped"] = 0
        meta["class_counts_after"] = meta["class_counts_before"]
        return labels_processed, meta

    if rare_class_strategy == "keep":
        meta["rows_dropped"] = 0
        meta["class_counts_after"] = meta["class_counts_before"]
        return labels_processed, meta

    if rare_class_strategy == "merge":
        merged = ["RARE_ATTACK" if x in rare else x for x in labels_processed]
        meta["rows_dropped"] = 0
        meta["class_counts_after"] = dict(sorted(Counter(merged).items(), key=lambda kv: kv[0]))
        return merged, meta

    if rare_class_strategy == "drop":
        marked = ["__DROP__" if x in rare else x for x in labels_processed]
        kept = [x for x in marked if x != "__DROP__"]
        meta["rows_dropped"] = len(labels_processed) - len(kept)
        meta["class_counts_after"] = dict(sorted(Counter(kept).items(), key=lambda kv: kv[0]))
        return marked, meta

    raise ValueError(f"Unknown rare_class_strategy: {rare_class_strategy}")


def _build_resampler(name: str, y_train: np.ndarray, random_state: int):
    """Create an imbalanced-learn resampler with a safe neighbor count.
    
    ML FIX: More robust k_neighbors handling to prevent edge case crashes.
    """
    if name == "none":
        return None

    try:
        from imblearn.combine import SMOTEENN
        from imblearn.over_sampling import ADASYN, SMOTE
    except ImportError as exc:
        raise ImportError(
            "imbalanced-learn is required for SMOTE/ADASYN/SMOTEENN. "
            "Install it with: pip install imbalanced-learn"
        ) from exc

    class_counts = Counter(y_train.tolist())
    min_count = min(class_counts.values())
    if min_count < 2:
        raise ValueError(
            "Resampling requested but at least one class has <2 samples in training split. "
            "Use rare_class_strategy='merge' or 'drop', or disable resampling."
        )

    if min_count < 6:
        raise ValueError(
            "Resampling requested but minority class has <6 samples in training split. "
            "Disable resampling or merge/drop rare classes first."
        )

    # ML FIX: Safer k_neighbors calculation
    # SMOTE/ADASYN need k <= (min_count - 1) in the minority class
    # Use max(1, min(4, min_count - 1)) for safety margin
    k_neighbors = max(1, min(4, min_count - 1))
    
    logger.info(
        "Building resampler '%s' with k_neighbors=%d (min_class_count=%d)",
        name, k_neighbors, min_count
    )

    try:
        if name == "smote":
            return SMOTE(k_neighbors=k_neighbors, random_state=random_state)
        if name == "adasyn":
            return ADASYN(n_neighbors=k_neighbors, random_state=random_state)
        if name == "smoteenn":
            return SMOTEENN(
                smote=SMOTE(k_neighbors=k_neighbors, random_state=random_state),
                random_state=random_state
            )
    except Exception as e:
        logger.error("Failed to build resampler '%s': %s", name, e)
        raise

    raise ValueError(f"Unknown resampler: {name}")


def _cross_validate_training_setup(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model,
    resampler_name: str,
    cv_folds: int,
    random_state: int,
) -> Dict[str, float]:
    """Leakage-safe CV: scaler/resampler/model are all inside the CV pipeline."""
    steps: List[Tuple[str, Any]] = [("scaler", StandardScaler())]

    if resampler_name != "none":
        from imblearn.pipeline import Pipeline as ImbPipeline

        resampler = _build_resampler(resampler_name, y_train, random_state)
        steps.append(("resampler", resampler))
        steps.append(("model", model))
        cv_pipeline = ImbPipeline(steps)
    else:
        steps.append(("model", model))
        cv_pipeline = SkPipeline(steps)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "balanced_accuracy": "balanced_accuracy",
    }
    scores = cross_validate(cv_pipeline, X_train, y_train, scoring=scoring, cv=cv, n_jobs=-1)

    return {
        "cv_f1_macro_mean": round(float(np.mean(scores["test_f1_macro"])), 4),
        "cv_f1_macro_std": round(float(np.std(scores["test_f1_macro"])), 4),
        "cv_f1_weighted_mean": round(float(np.mean(scores["test_f1_weighted"])), 4),
        "cv_balanced_accuracy_mean": round(float(np.mean(scores["test_balanced_accuracy"])), 4),
    }


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def _build_random_forest(params: Dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params.get("n_estimators", 400),
        max_depth=params.get("max_depth", None),
        min_samples_split=params.get("min_samples_split", 10),
        min_samples_leaf=params.get("min_samples_leaf", 2),
        max_features=params.get("max_features", "sqrt"),
        bootstrap=params.get("bootstrap", True),
        n_jobs=params.get("n_jobs", -1),
        random_state=params.get("random_state", 42),
        class_weight=params.get("class_weight", "balanced_subsample"),
    )


def _build_knn(params: Dict[str, Any]) -> KNeighborsClassifier:
    return KNeighborsClassifier(
        n_neighbors=params.get("n_neighbors", 5),
        weights=params.get("weights", "distance"),
        metric=params.get("metric", "minkowski"),
        n_jobs=params.get("n_jobs", -1),
        # Note: KNN has no random_state parameter
    )


MODEL_BUILDERS = {
    "random_forest": _build_random_forest,
    "rf": _build_random_forest,
    "knn": _build_knn,
}


# ---------------------------------------------------------------------------
# Hyper-parameter grids for GridSearchCV
# ---------------------------------------------------------------------------
HP_GRIDS = {
    "random_forest": {
        "n_estimators": [300, 500],
        "max_depth": [20, None],
        "min_samples_split": [2, 10],
        "min_samples_leaf": [1, 3],
        "max_features": ["sqrt", 0.5],
    },
    "knn": {
        "n_neighbors": [3, 5, 7],
        "weights": ["uniform", "distance"],
    },
}


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------
def train(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_type: str = "random_forest",
    test_size: float = 0.2,
    top_k_features: int = 30,
    cv_folds: int = 5,
    tune_hyperparams: bool = False,
    resampler: str = "smote",
    rare_class_strategy: str = "merge",
    min_class_count: int = DEFAULT_MIN_CLASS_COUNT,
    merge_web_attacks: bool = True,
    class_weight_mode: str = "auto",
    selection_variance_threshold: float = 0.0,
    selection_correlation_threshold: float = 0.98,
    calibration_size: float = 0.15,
    unknown_label: str = "UNKNOWN",
    sample_frac: Optional[float] = None,
    output_dir: str | Path = MODEL_DIR,
    random_state: int = 42,
    forced_feature_names: Optional[List[str]] = None,
    tune_strategy: str = "random",
    tune_iterations: int = 12,
) -> Dict[str, Any]:
    """
    Run the full training pipeline and return evaluation metrics.

    Parameters
    ----------
    data_dir : path
        Directory containing CICIDS2017 CSV files.
    model_type : str
        ``'random_forest'`` or ``'knn'``.
    test_size : float
        Fraction of data to hold out for testing.
    top_k_features : int
        Number of features to select.
    cv_folds : int
        Stratified K-Fold cross-validation folds.
    tune_hyperparams : bool
        If True, run ``GridSearchCV`` (slower but better params).
    sample_frac : float, optional
        Downsample the dataset for quick experiments.
    output_dir : path
        Where to save the trained model and scaler.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict
        Evaluation metrics (accuracy, precision, recall, f1, confusion matrix).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # 1. Load & clean
    logger.info("=" * 60)
    logger.info("Step 1/8 - Loading dataset from %s", data_dir)
    df = load_dataset(data_dir, sample_frac=sample_frac, random_state=random_state)
    df = clean_data(df)

    # 2. Label policy + encode labels
    logger.info("Step 2/8 - Applying label policy and encoding labels")
    original_labels = df["label"].astype(str).tolist()
    processed_labels, label_policy = _apply_label_policy(
        original_labels,
        rare_class_strategy=rare_class_strategy,
        min_class_count=min_class_count,
        merge_web_attacks=merge_web_attacks,
    )

    if rare_class_strategy == "drop" and label_policy.get("rows_dropped", 0) > 0:
        keep_mask = [lbl != "__DROP__" for lbl in processed_labels]
        df = df.loc[keep_mask].copy()
        processed_labels = [lbl for lbl in processed_labels if lbl != "__DROP__"]

    df["label"] = processed_labels

    le_path = output_dir / "label_encoder.pkl"
    df, label_encoder = encode_labels(df, encoder_path=le_path)

    # 3. Train / test split (before feature selection to avoid leakage)
    logger.info("Step 3/8 - Train/test split (test=%.0f%%)", test_size * 100)
    X_df = df.drop(columns=["label"])
    y = df["label"].values
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 4. Feature selection fitted on train only
    logger.info("Step 4/8 - Selecting features on train split only")
    train_for_fs = X_train_df.copy()
    train_for_fs["label"] = y_train
    if forced_feature_names:
        selected = [c for c in forced_feature_names if c in X_train_df.columns]
        missing_forced = [c for c in forced_feature_names if c not in X_train_df.columns]
        if missing_forced:
            raise ValueError(
                "Forced feature pipeline mismatch: missing training columns "
                f"{missing_forced}"
            )
    else:
        selected = select_features(
            train_for_fs,
            top_k=top_k_features,
            variance_threshold=selection_variance_threshold,
            correlation_threshold=selection_correlation_threshold,
        )
        selected = [c for c in selected if c in X_train_df.columns]

    if not selected:
        raise ValueError("No features selected for training")

    X_train_raw = X_train_df[selected].values
    X_test_raw = X_test_df[selected].values

    # 5. CV diagnostics with leakage-safe pipeline
    logger.info("Step 5/8 - Running CV diagnostics (macro-focused)")
    model_params: Dict[str, Any] = {"random_state": random_state}

    if class_weight_mode == "auto":
        model_params["class_weight"] = None if resampler != "none" else "balanced_subsample"
    elif class_weight_mode == "none":
        model_params["class_weight"] = None
    else:
        model_params["class_weight"] = class_weight_mode

    builder = MODEL_BUILDERS.get(model_type)
    if builder is None:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(MODEL_BUILDERS)}")
    if model_type == "knn":
        logger.warning("KNN selected: inference latency and memory usage are high for real-time IDS workloads.")

    effective_resampler = resampler
    min_train_count = min(Counter(y_train.tolist()).values())
    if resampler != "none" and min_train_count < 6:
        logger.warning(
            "Rare class support too small for safe SMOTE/ADASYN (min_count=%d); disabling resampler.",
            min_train_count,
        )
        effective_resampler = "none"

    base_for_cv = builder(model_params)
    cv_metrics = _cross_validate_training_setup(
        X_train_raw,
        y_train,
        model=base_for_cv,
        resampler_name=effective_resampler,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    # 6. Hyper-parameter search (optional), scoring by macro-f1
    logger.info("Step 6/8 - Training %s model", model_type)
    best_params: Dict[str, Any] = {}
    if tune_hyperparams:
        logger.info("Running %s hyperparameter search (macro F1, %d folds)...", tune_strategy, cv_folds)
        steps: List[Tuple[str, Any]] = [("scaler", StandardScaler())]
        if effective_resampler != "none":
            from imblearn.pipeline import Pipeline as ImbPipeline

            steps.append(("resampler", _build_resampler(effective_resampler, y_train, random_state)))
            steps.append(("model", builder(model_params)))
            search_pipeline = ImbPipeline(steps)
        else:
            steps.append(("model", builder(model_params)))
            search_pipeline = SkPipeline(steps)

        raw_grid = HP_GRIDS.get(model_type, {})
        param_grid = {f"model__{k}": v for k, v in raw_grid.items()}

        if tune_strategy == "grid":
            searcher = GridSearchCV(
                search_pipeline,
                param_grid=param_grid,
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
                scoring=make_scorer(f1_score, average="macro", zero_division=0),
                n_jobs=-1,
                verbose=1,
            )
        else:
            searcher = RandomizedSearchCV(
                search_pipeline,
                param_distributions=param_grid,
                n_iter=max(1, int(tune_iterations)),
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
                scoring=make_scorer(f1_score, average="macro", zero_division=0),
                n_jobs=-1,
                random_state=random_state,
                verbose=1,
            )

        searcher.fit(X_train_raw, y_train)
        best_params = {
            k.replace("model__", ""): v
            for k, v in searcher.best_params_.items()
            if k.startswith("model__")
        }
        logger.info("Best model params: %s", best_params)

    # Build final model with resolved params.
    final_params = {**model_params, **best_params}
    model = builder(final_params)

    # 7. Scale + resample train only + fit final model
    logger.info("Step 7/8 - Scaling, calibration split, and final fit")
    scaler_path = output_dir / "scaler.pkl"
    X_train, X_test, scaler = scale_features(
        X_train_raw, X_test_raw, selected, scaler_path=scaler_path,
    )

    try:
        X_model_train, X_calib, y_model_train, y_calib = train_test_split(
            X_train,
            y_train,
            test_size=calibration_size,
            random_state=random_state,
            stratify=y_train,
        )
    except ValueError:
        logger.warning(
            "ML FIX: Calibration split could not be stratified (rare classes too small); "
            "attempting to preserve rare classes in both splits with proportional sampling."
        )
        # Fallback split keeps at least one sample per class in calibration when possible.
        y_arr = np.asarray(y_train)
        rng = np.random.default_rng(random_state)
        calib_idx: List[int] = []
        train_idx: List[int] = []
        for cls in np.unique(y_arr):
            cls_idx = np.where(y_arr == cls)[0]
            cls_idx = rng.permutation(cls_idx)
            if len(cls_idx) <= 1:
                train_idx.extend(cls_idx.tolist())
                continue
            take = int(round(len(cls_idx) * calibration_size))
            take = max(1, min(take, len(cls_idx) - 1))
            calib_idx.extend(cls_idx[:take].tolist())
            train_idx.extend(cls_idx[take:].tolist())

        X_model_train = X_train[np.asarray(train_idx, dtype=int)]
        y_model_train = y_arr[np.asarray(train_idx, dtype=int)]
        X_calib = X_train[np.asarray(calib_idx, dtype=int)]
        y_calib = y_arr[np.asarray(calib_idx, dtype=int)]

        if len(y_calib) == 0 or len(np.unique(y_calib)) == 0:
            raise ValueError("Calibration split failed to produce usable samples")
        # Log per-class split to detect if any class is missing
        class_counts_train = Counter(y_model_train.tolist())
        class_counts_calib = Counter(y_calib.tolist())
        all_classes = set(y_train)
        missing_in_train = all_classes - set(class_counts_train.keys())
        missing_in_calib = all_classes - set(class_counts_calib.keys())
        if missing_in_train or missing_in_calib:
            logger.warning(
                "ML WARNING: Classes missing from splits - "
                "train missing: %s, calib missing: %s",
                missing_in_train, missing_in_calib
            )

    if effective_resampler != "none":
        resampler_obj = _build_resampler(effective_resampler, y_model_train, random_state)
        X_fit, y_fit = resampler_obj.fit_resample(X_model_train, y_model_train)
        logger.info("Resampled train set: %s -> %s", X_model_train.shape, X_fit.shape)
    else:
        X_fit, y_fit = X_model_train, y_model_train

    model.fit(X_fit, y_fit)

    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba for IDS decision policy")

    calib_prob = model.predict_proba(X_calib)
    class_names = [str(c) for c in label_encoder.classes_]
    decision_policy = tune_thresholds_from_validation(
        y_true=y_calib,
        probabilities=calib_prob,
        class_names=class_names,
        benign_labels=DEFAULT_BENIGN_LABELS,
        unknown_label=unknown_label,
        class_precision_targets={
            cls: 0.92
            for cls in class_names
            if cls.lower() in {"bot", "xss"}
        },
        default_precision_target=0.82,
        min_recall=0.20,
    )

    feature_schema_hash = hashlib.sha256(
        json.dumps(selected, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    decision_policy["feature_schema_hash"] = feature_schema_hash
    decision_policy["feature_names"] = selected
    decision_policy["feature_count"] = len(selected)

    policy_path = output_dir / "decision_policy.json"
    policy_path.write_text(json.dumps(decision_policy, indent=2), encoding="utf-8")
    logger.info("Decision policy saved -> %s", policy_path)
    policy_hash_path = output_dir / "decision_policy.json.sha256"
    policy_hash_path.write_text(hashlib.sha256(policy_path.read_bytes()).hexdigest() + "\n", encoding="utf-8")

    # 8. Evaluation
    logger.info("Step 8/8 - Evaluating model")
    metrics = full_evaluation(
        model,
        X_test,
        y_test,
        label_encoder=label_encoder,
        decision_policy=decision_policy,
        benign_labels=DEFAULT_BENIGN_LABELS,
        unknown_label=unknown_label,
        output_dir=output_dir,
    )

    # Save model
    model_filename = f"{model_type}_model.pkl"
    model_path = output_dir / model_filename
    joblib.dump(model, model_path)
    logger.info("Model saved -> %s", model_path)

    # Save model checksum for runtime integrity verification.
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model_hash_path = output_dir / f"{model_filename}.sha256"
    model_hash_path.write_text(model_hash + "\n", encoding="utf-8")
    logger.info("Model SHA256 saved -> %s", model_hash_path)

    scaler_hash_path = output_dir / "scaler.pkl.sha256"
    scaler_hash_path.write_text(hashlib.sha256(scaler_path.read_bytes()).hexdigest() + "\n", encoding="utf-8")

    le_hash_path = output_dir / "label_encoder.pkl.sha256"
    le_hash_path.write_text(hashlib.sha256(le_path.read_bytes()).hexdigest() + "\n", encoding="utf-8")

    # Save feature list
    feature_list_path = output_dir / "feature_names.txt"
    feature_list_path.write_text("\n".join(selected))
    logger.info("Feature list saved -> %s", feature_list_path)

    # SCHEMA FIX: Save feature schema in JSON format for runtime validation
    feature_schema_path = output_dir / "model_features.json"
    feature_schema_path.write_text(
        json.dumps({
            "feature_names": selected,
            "feature_count": len(selected),
            "feature_schema_hash": feature_schema_hash,
            "created_at": datetime.datetime.now().isoformat(),
        }, indent=2),
        encoding="utf-8"
    )
    logger.info("Feature schema saved -> %s", feature_schema_path)

    elapsed = time.time() - t0
    logger.info("Training complete in %.1f s", elapsed)
    logger.info("=" * 60)

    metrics["model_path"] = str(model_path)
    metrics["scaler_path"] = str(scaler_path)
    metrics["label_encoder_path"] = str(le_path)
    metrics["model_hash_path"] = str(model_hash_path)
    metrics["scaler_hash_path"] = str(scaler_hash_path)
    metrics["label_encoder_hash_path"] = str(le_hash_path)
    metrics["decision_policy_hash_path"] = str(policy_hash_path)
    metrics["training_time_s"] = round(elapsed, 2)
    metrics["features_used"] = selected
    metrics["resampler"] = effective_resampler
    metrics["rare_class_strategy"] = rare_class_strategy
    metrics["min_class_count"] = min_class_count
    metrics["class_weight_mode"] = class_weight_mode
    metrics["label_policy"] = label_policy
    metrics["decision_policy_path"] = str(policy_path)
    metrics["calibration_size"] = calibration_size
    metrics.update(cv_metrics)

    # MODEL VERSIONING FIX: Add version tracking and metadata
    model_version = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics["model_version"] = model_version
    metrics["model_sha256"] = model_hash

    # Save training metadata for auditability and post-mortem debugging.
    metadata = {
        "model_version": model_version,  # MODEL VERSIONING FIX
        "model_sha256": model_hash,      # MODEL VERSIONING FIX
        "model_path": str(model_path),
        "created_at": datetime.datetime.now().isoformat(),
        "selected_features": selected,
        "best_params": best_params,
        "label_policy": label_policy,
        "resampler": resampler,
        "effective_resampler": effective_resampler,
        "class_weight_mode": class_weight_mode,
        "cv_metrics": cv_metrics,
        "decision_policy": decision_policy,
        "calibration_size": calibration_size,
        "feature_schema_hash": feature_schema_hash,
    }
    
    metadata_path = output_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Training metadata saved -> %s", metadata_path)
    
    # Add version info to metrics file
    metrics["metadata_path"] = str(metadata_path)

    return metrics


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)-8s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Train IDS ML model")
    parser.add_argument(
        "--data-dir", type=str, default=str(DEFAULT_DATA_DIR),
        help="Path to CICIDS2017 CSV directory",
    )
    parser.add_argument(
        "--model", type=str, default="random_forest",
        choices=["random_forest", "rf", "knn"],
        help="Model type to train",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=30, help="Top-k features to select")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--tune", action="store_true", help="Run hyper-parameter search")
    parser.add_argument(
        "--tune-strategy",
        type=str,
        default="random",
        choices=["random", "grid"],
        help="Hyper-parameter search strategy when --tune is enabled",
    )
    parser.add_argument(
        "--tune-iterations",
        type=int,
        default=12,
        help="Number of parameter samples for randomized tuning",
    )
    parser.add_argument(
        "--resampler",
        type=str,
        default="smote",
        choices=["none", "smote", "adasyn", "smoteenn"],
        help="Class-imbalance strategy for training split",
    )
    parser.add_argument(
        "--rare-strategy",
        type=str,
        default="merge",
        choices=["keep", "merge", "drop"],
        help="How to handle classes with very low support",
    )
    parser.add_argument(
        "--min-class-count",
        type=int,
        default=DEFAULT_MIN_CLASS_COUNT,
        help="Classes with support below this count are rare",
    )
    parser.add_argument(
        "--class-weight",
        type=str,
        default="auto",
        choices=["auto", "none", "balanced", "balanced_subsample"],
        help="RandomForest class_weight policy",
    )
    parser.add_argument(
        "--merge-web-attacks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge CICIDS Web Attack variants into a single class",
    )
    parser.add_argument(
        "--calibration-size",
        type=float,
        default=0.15,
        help="Fraction of training split used for decision-threshold calibration",
    )
    parser.add_argument(
        "--unknown-label",
        type=str,
        default="UNKNOWN",
        help="Label returned when confidence is below threshold",
    )
    parser.add_argument("--sample", type=float, default=None, help="Fraction to sample")
    parser.add_argument("--output", type=str, default=str(MODEL_DIR))
    parser.add_argument(
        "--forced-feature-file",
        type=str,
        default=None,
        help="Optional path to newline-separated feature names to force a shared pipeline",
    )

    args = parser.parse_args()

    forced_features: Optional[List[str]] = None
    if args.forced_feature_file:
        forced_features = [
            line.strip()
            for line in Path(args.forced_feature_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    results = train(
        data_dir=args.data_dir,
        model_type=args.model,
        test_size=args.test_size,
        top_k_features=args.top_k,
        cv_folds=args.cv_folds,
        tune_hyperparams=args.tune,
        resampler=args.resampler,
        rare_class_strategy=args.rare_strategy,
        min_class_count=args.min_class_count,
        merge_web_attacks=args.merge_web_attacks,
        class_weight_mode=args.class_weight,
        calibration_size=args.calibration_size,
        unknown_label=args.unknown_label,
        sample_frac=args.sample,
        output_dir=args.output,
        forced_feature_names=forced_features,
        tune_strategy=args.tune_strategy,
        tune_iterations=args.tune_iterations,
    )

    print("\n📊 Training Results:")
    for k, v in results.items():
        if k not in ("confusion_matrix", "classification_report_text", "features_used"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
