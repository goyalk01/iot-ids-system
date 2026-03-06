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
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# Project imports
from ml_pipeline.data_preprocessing import (
    clean_data,
    encode_labels,
    load_dataset,
    scale_features,
)
from ml_pipeline.feature_selection import select_features
from ml_pipeline.evaluate_model import full_evaluation

logger = logging.getLogger("ids.ml_pipeline.train")

# Defaults
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "cicids2017"
MODEL_DIR = BASE_DIR / "ml_pipeline" / "models"


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def _build_random_forest(params: Dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params.get("n_estimators", 100),
        max_depth=params.get("max_depth", 20),
        min_samples_split=params.get("min_samples_split", 5),
        n_jobs=params.get("n_jobs", -1),
        random_state=params.get("random_state", 42),
        class_weight="balanced",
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
        "n_estimators": [50, 100],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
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
    sample_frac: Optional[float] = None,
    output_dir: str | Path = MODEL_DIR,
    random_state: int = 42,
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
    logger.info("Step 1/7 – Loading dataset from %s", data_dir)
    df = load_dataset(data_dir, sample_frac=sample_frac, random_state=random_state)
    df = clean_data(df)

    # 2. Encode labels
    logger.info("Step 2/7 – Encoding labels")
    le_path = output_dir / "label_encoder.pkl"
    df, label_encoder = encode_labels(df, encoder_path=le_path)

    # 3. Feature selection
    logger.info("Step 3/7 – Selecting features")
    selected = select_features(df, top_k=top_k_features)

    # Make sure selected features exist in df
    available = [c for c in selected if c in df.columns]
    if len(available) < len(selected):
        logger.warning(
            "Some selected features not in dataset. Using %d / %d",
            len(available), len(selected),
        )
    selected = available

    X = df[selected].values
    y = df["label"].values

    # 4. Train / test split
    logger.info("Step 4/7 – Train/test split (test=%.0f%%)", test_size * 100)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    # 5. Feature scaling
    logger.info("Step 5/7 – Scaling features")
    scaler_path = output_dir / "scaler.pkl"
    X_train, X_test, scaler = scale_features(
        X_train, X_test, selected, scaler_path=scaler_path,
    )

    # 6. Model training
    logger.info("Step 6/7 – Training %s model", model_type)
    builder = MODEL_BUILDERS.get(model_type)
    if builder is None:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(MODEL_BUILDERS)}")

    if tune_hyperparams:
        logger.info("Running hyperparameter search (GridSearchCV, %d folds)…", cv_folds)
        base_model = builder({"random_state": random_state})
        grid = HP_GRIDS.get(model_type, {})
        gs = GridSearchCV(
            base_model,
            param_grid=grid,
            cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
            scoring="f1_weighted",
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        logger.info("Best params: %s", gs.best_params_)
    else:
        model = builder({"random_state": random_state})
        model.fit(X_train, y_train)

    # 7. Evaluation
    logger.info("Step 7/7 – Evaluating model")
    metrics = full_evaluation(
        model, X_test, y_test, label_encoder=label_encoder, output_dir=output_dir,
    )

    # Save model
    model_filename = f"{model_type}_model.pkl"
    model_path = output_dir / model_filename
    joblib.dump(model, model_path)
    logger.info("Model saved → %s", model_path)

    # Save feature list
    feature_list_path = output_dir / "feature_names.txt"
    feature_list_path.write_text("\n".join(selected))
    logger.info("Feature list saved → %s", feature_list_path)

    elapsed = time.time() - t0
    logger.info("Training complete in %.1f s", elapsed)
    logger.info("=" * 60)

    metrics["model_path"] = str(model_path)
    metrics["scaler_path"] = str(scaler_path)
    metrics["label_encoder_path"] = str(le_path)
    metrics["training_time_s"] = round(elapsed, 2)
    metrics["features_used"] = selected

    return metrics


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)-8s %(name)s │ %(message)s",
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
    parser.add_argument("--sample", type=float, default=None, help="Fraction to sample")
    parser.add_argument("--output", type=str, default=str(MODEL_DIR))

    args = parser.parse_args()

    results = train(
        data_dir=args.data_dir,
        model_type=args.model,
        test_size=args.test_size,
        top_k_features=args.top_k,
        cv_folds=args.cv_folds,
        tune_hyperparams=args.tune,
        sample_frac=args.sample,
        output_dir=args.output,
    )

    print("\n📊 Training Results:")
    for k, v in results.items():
        if k not in ("confusion_matrix", "classification_report_text", "features_used"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
