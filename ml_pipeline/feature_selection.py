"""
Feature Selection
=================
Selects the most discriminative features from the cleaned CICIDS2017 dataset
to reduce dimensionality and improve model efficiency – critical for
deployment on resource-constrained devices like Raspberry Pi.

Methods implemented
-------------------
1. **Variance threshold** – remove near-zero-variance features.
2. **Correlation filter** – remove highly correlated features (redundancy).
3. **Tree-based importance** – rank features using a lightweight
   ``RandomForestClassifier`` and select the top-k.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold

logger = logging.getLogger("ids.ml_pipeline.feature_selection")


# ---------------------------------------------------------------------------
# Variance threshold
# ---------------------------------------------------------------------------
def remove_low_variance(
    df: pd.DataFrame,
    threshold: float = 0.01,
    exclude_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Drop numeric columns whose variance is below *threshold*."""
    exclude_cols = exclude_cols or []
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    candidates = [c for c in numeric if c not in exclude_cols]

    selector = VarianceThreshold(threshold=threshold)
    selector.fit(df[candidates])
    kept = [c for c, s in zip(candidates, selector.get_support()) if s]
    dropped = set(candidates) - set(kept)

    if dropped:
        logger.info(
            "Variance filter dropped %d columns: %s", len(dropped), sorted(dropped)
        )

    return df[kept + exclude_cols]


# ---------------------------------------------------------------------------
# Correlation filter
# ---------------------------------------------------------------------------
def remove_correlated(
    df: pd.DataFrame,
    threshold: float = 0.95,
    exclude_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Drop one of each pair of features with Pearson |r| > *threshold*."""
    exclude_cols = exclude_cols or []
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    candidates = [c for c in numeric if c not in exclude_cols]

    corr_matrix = df[candidates].corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    )
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    if to_drop:
        logger.info(
            "Correlation filter dropped %d columns: %s", len(to_drop), sorted(to_drop)
        )

    keep = [c for c in df.columns if c not in to_drop]
    return df[keep]


# ---------------------------------------------------------------------------
# Tree-based importance
# ---------------------------------------------------------------------------
def select_by_importance(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    top_k: int = 30,
    n_estimators: int = 50,
    random_state: int = 42,
) -> List[str]:
    """
    Train a quick Random Forest and return the *top_k* most important feature names.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_k]
    selected = [feature_names[i] for i in indices]

    logger.info("Top-%d features by importance:", top_k)
    for rank, idx in enumerate(indices, 1):
        logger.info(
            "  %2d. %-40s  importance = %.4f",
            rank, feature_names[idx], importances[idx],
        )

    return selected


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------
def select_features(
    df: pd.DataFrame,
    label_col: str = "label",
    variance_threshold: float = 0.01,
    correlation_threshold: float = 0.95,
    top_k: int = 30,
) -> List[str]:
    """
    Run the full feature-selection pipeline and return selected feature names.

    Steps:
        1. Remove low-variance features
        2. Remove highly correlated features
        3. Rank remaining by tree importance → pick top_k
    """
    # Step 1
    df_v = remove_low_variance(df, threshold=variance_threshold, exclude_cols=[label_col])

    # Step 2
    df_vc = remove_correlated(df_v, threshold=correlation_threshold, exclude_cols=[label_col])

    # Step 3
    feature_cols = [c for c in df_vc.columns if c != label_col]
    X = df_vc[feature_cols].values
    y = df_vc[label_col].values

    selected = select_by_importance(X, y, feature_cols, top_k=top_k)
    logger.info("Final selected features (%d): %s", len(selected), selected)
    return selected
