"""
Data Preprocessing
==================
Loads the CICIDS2017 dataset (CSV), cleans it, handles missing values,
encodes labels, and prepares it for downstream feature selection and
model training.

Expected input
--------------
One or more CSV files from the CICIDS2017 dataset placed in
``data/cicids2017/``.  The script auto-detects column names and remaps
them to the internal snake_case convention.

Output
------
* Cleaned ``pandas.DataFrame`` with numeric features and an encoded label
  column.
* Persisted ``LabelEncoder`` for later decoding during inference.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger("ids.ml_pipeline.preprocess")

# ---------------------------------------------------------------------------
# Column name normalisation
# ---------------------------------------------------------------------------
def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip, and snake-case column names."""
    df.columns = [
        re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")
        for col in df.columns
    ]
    return df


# Mapping from common CICIDS2017 header names → our internal names
_COL_MAP = {
    "flow_duration": "flow_duration",
    "total_fwd_packets": "total_fwd_packets",
    "total_backward_packets": "total_bwd_packets",
    "total_length_of_fwd_packets": "total_length_fwd_packets",
    "total_length_of_bwd_packets": "total_length_bwd_packets",
    "fwd_packet_length_max": "fwd_packet_length_max",
    "fwd_packet_length_min": "fwd_packet_length_min",
    "fwd_packet_length_mean": "fwd_packet_length_mean",
    "fwd_packet_length_std": "fwd_packet_length_std",
    "bwd_packet_length_max": "bwd_packet_length_max",
    "bwd_packet_length_min": "bwd_packet_length_min",
    "bwd_packet_length_mean": "bwd_packet_length_mean",
    "bwd_packet_length_std": "bwd_packet_length_std",
    "flow_bytes_s": "flow_bytes_per_s",
    "flow_packets_s": "flow_packets_per_s",
    "flow_iat_mean": "flow_iat_mean",
    "flow_iat_std": "flow_iat_std",
    "flow_iat_max": "flow_iat_max",
    "flow_iat_min": "flow_iat_min",
    "fwd_iat_total": "fwd_iat_total",
    "fwd_iat_mean": "fwd_iat_mean",
    "fwd_iat_std": "fwd_iat_std",
    "fwd_iat_max": "fwd_iat_max",
    "fwd_iat_min": "fwd_iat_min",
    "bwd_iat_total": "bwd_iat_total",
    "bwd_iat_mean": "bwd_iat_mean",
    "bwd_iat_std": "bwd_iat_std",
    "bwd_iat_max": "bwd_iat_max",
    "bwd_iat_min": "bwd_iat_min",
    "fwd_psh_flags": "fwd_psh_flags",
    "bwd_psh_flags": "bwd_psh_flags",
    "fwd_urg_flags": "fwd_urg_flags",
    "bwd_urg_flags": "bwd_urg_flags",
    "fwd_header_length": "fwd_header_length",
    "bwd_header_length": "bwd_header_length",
    "fwd_packets_s": "fwd_packets_per_s",
    "bwd_packets_s": "bwd_packets_per_s",
    "min_packet_length": "min_packet_length",
    "max_packet_length": "max_packet_length",
    "packet_length_mean": "packet_length_mean",
    "packet_length_std": "packet_length_std",
    "packet_length_variance": "packet_length_variance",
    "fin_flag_count": "fin_flag_count",
    "syn_flag_count": "syn_flag_count",
    "rst_flag_count": "rst_flag_count",
    "psh_flag_count": "psh_flag_count",
    "ack_flag_count": "ack_flag_count",
    "urg_flag_count": "urg_flag_count",
    "down_up_ratio": "down_up_ratio",
    "average_packet_size": "avg_packet_size",
    "avg_fwd_segment_size": "avg_fwd_segment_size",
    "avg_bwd_segment_size": "avg_bwd_segment_size",
    "init_win_bytes_forward": "init_win_bytes_forward",
    "init_win_bytes_backward": "init_win_bytes_backward",
    "active_mean": "active_mean",
    "active_std": "active_std",
    "active_max": "active_max",
    "active_min": "active_min",
    "idle_mean": "idle_mean",
    "idle_std": "idle_std",
    "idle_max": "idle_max",
    "idle_min": "idle_min",
    "source_port": "src_port",
    "destination_port": "dst_port",
    "protocol": "protocol",
    "label": "label",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_dataset(
    data_dir: str | Path,
    sample_frac: Optional[float] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load and concatenate all CICIDS2017 CSV files from *data_dir*.

    Parameters
    ----------
    data_dir : path
        Directory containing one or more CSV files.
    sample_frac : float, optional
        If provided, randomly sample this fraction of rows (useful for
        quick experiments on large datasets).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Combined and column-normalised dataframe.
    """
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    frames: List[pd.DataFrame] = []
    for fp in csv_files:
        logger.info("Loading %s...", fp.name)
        df = pd.read_csv(fp, low_memory=False, encoding="utf-8", encoding_errors="replace")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = _normalise_columns(combined)
    combined.rename(columns=_COL_MAP, inplace=True)

    if sample_frac and 0 < sample_frac < 1:
        combined = combined.sample(frac=sample_frac, random_state=random_state)

    logger.info("Dataset loaded: %d rows × %d columns", *combined.shape)
    return combined


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the loaded dataset:

    * Drop duplicate rows
    * Replace infinities with NaN
    * Fill NaN with column median
    * Drop constant-value columns
    * Strip whitespace from the label column
    """
    df = df.copy()
    initial = len(df)

    # Duplicates
    df = df.drop_duplicates()
    logger.info("Dropped %d duplicate rows", initial - len(df))

    # Inf → NaN → median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    medians = df[numeric_cols].median()
    df[numeric_cols] = df[numeric_cols].fillna(medians)

    # Constant columns
    constant_cols = [c for c in numeric_cols if df[c].nunique() <= 1]
    if constant_cols:
        logger.info("Dropping %d constant columns: %s", len(constant_cols), constant_cols)
        df = df.drop(columns=constant_cols)

    # Label cleanup
    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip()

    logger.info("Cleaned dataset: %d rows × %d columns", *df.shape)
    return df


def encode_labels(
    df: pd.DataFrame,
    label_col: str = "label",
    encoder_path: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, LabelEncoder]:
    """
    Encode the label column to integers and optionally persist the encoder.

    Returns the modified DataFrame and the fitted LabelEncoder.
    """
    df = df.copy()
    le = LabelEncoder()
    df[label_col] = le.fit_transform(df[label_col])

    logger.info("Label classes (%d): %s", len(le.classes_), list(le.classes_))

    if encoder_path:
        import joblib
        Path(encoder_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(le, encoder_path)
        logger.info("LabelEncoder saved -> %s", encoder_path)

    return df, le


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    scaler_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on *X_train* and transform both splits.

    Optionally persist the scaler + feature names for inference.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if scaler_path:
        import joblib
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        artifact = {"scaler": scaler, "feature_names": feature_names}
        joblib.dump(artifact, scaler_path)
        logger.info("Scaler saved -> %s", scaler_path)

    return X_train_scaled, X_test_scaled, scaler
