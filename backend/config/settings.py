"""
Central configuration for the IoT Intrusion Detection System.

All system-wide settings, paths, thresholds, and tunable parameters
are defined here for easy management and deployment customization.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # iot-ids-system/
BACKEND_DIR = BASE_DIR / "backend"
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "ml_pipeline" / "models"
LOG_DIR = BASE_DIR / "logs"
SNORT_DIR = BASE_DIR / "snort"

# Ensure critical directories exist
for _d in (DATA_DIR, MODEL_DIR, LOG_DIR, SNORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Network / capture settings
# ---------------------------------------------------------------------------
@dataclass
class CaptureConfig:
    """Settings for the traffic capture module."""
    interface: str = "eth0"
    bpf_filter: str = ""  # Berkeley Packet Filter expression
    capture_timeout: int = 0  # 0 = infinite
    packet_count: int = 0  # 0 = infinite
    snapshot_length: int = 65535
    promiscuous: bool = True
    pcap_output_dir: Path = DATA_DIR / "pcaps"

    def __post_init__(self) -> None:
        self.pcap_output_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature extraction settings
# ---------------------------------------------------------------------------
@dataclass
class FeatureConfig:
    """Settings for the feature extraction pipeline."""
    flow_timeout: float = 120.0  # seconds before a flow is considered finished
    activity_timeout: float = 5.0  # seconds of inactivity to close a flow
    selected_features: List[str] = field(default_factory=lambda: [
        "flow_duration", "total_fwd_packets", "total_bwd_packets",
        "total_length_fwd_packets", "total_length_bwd_packets",
        "fwd_packet_length_max", "fwd_packet_length_min",
        "fwd_packet_length_mean", "fwd_packet_length_std",
        "bwd_packet_length_max", "bwd_packet_length_min",
        "bwd_packet_length_mean", "bwd_packet_length_std",
        "flow_bytes_per_s", "flow_packets_per_s",
        "fwd_iat_mean", "fwd_iat_std", "fwd_iat_max", "fwd_iat_min",
        "bwd_iat_mean", "bwd_iat_std", "bwd_iat_max", "bwd_iat_min",
        "fwd_psh_flags", "bwd_psh_flags",
        "fwd_urg_flags", "bwd_urg_flags",
        "fwd_header_length", "bwd_header_length",
        "fwd_packets_per_s", "bwd_packets_per_s",
        "min_packet_length", "max_packet_length",
        "packet_length_mean", "packet_length_std", "packet_length_variance",
        "fin_flag_count", "syn_flag_count", "rst_flag_count",
        "psh_flag_count", "ack_flag_count", "urg_flag_count",
        "down_up_ratio", "avg_packet_size",
        "avg_fwd_segment_size", "avg_bwd_segment_size",
        "init_win_bytes_forward", "init_win_bytes_backward",
        "active_mean", "active_std", "active_max", "active_min",
        "idle_mean", "idle_std", "idle_max", "idle_min",
        "src_port", "dst_port", "protocol",
    ])


# ---------------------------------------------------------------------------
# Machine-learning settings
# ---------------------------------------------------------------------------
@dataclass
class MLConfig:
    """Settings for machine-learning detection & training."""
    model_type: str = "random_forest"  # random_forest | knn
    model_path: Path = MODEL_DIR / "rf_model.pkl"
    scaler_path: Path = MODEL_DIR / "scaler.pkl"
    label_encoder_path: Path = MODEL_DIR / "label_encoder.pkl"
    confidence_threshold: float = 0.6
    test_size: float = 0.2
    random_state: int = 42
    # Random Forest hyper-parameters
    rf_n_estimators: int = 100
    rf_max_depth: Optional[int] = 20
    rf_min_samples_split: int = 5
    rf_n_jobs: int = -1
    # KNN hyper-parameters
    knn_n_neighbors: int = 5
    knn_weights: str = "distance"
    knn_metric: str = "minkowski"
    # Cross-validation
    cv_folds: int = 5


# ---------------------------------------------------------------------------
# Snort / signature detection settings
# ---------------------------------------------------------------------------
@dataclass
class SnortConfig:
    """Settings for Snort signature-based detection."""
    snort_binary: str = "snort"
    config_path: Path = SNORT_DIR / "snort.conf"
    rules_dir: Path = SNORT_DIR / "rules"
    alert_file: Path = SNORT_DIR / "alert"
    log_dir: Path = SNORT_DIR / "log"
    interface: str = "eth0"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.rules_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Alert / logging / notification settings
# ---------------------------------------------------------------------------
@dataclass
class AlertConfig:
    """Settings for the alert processing sub-system."""
    severity_levels: List[str] = field(
        default_factory=lambda: ["low", "medium", "high", "critical"]
    )
    alert_retention_days: int = 30


@dataclass
class LogConfig:
    """Settings for application logging."""
    log_file: Path = LOG_DIR / "ids.log"
    log_level: str = "INFO"
    max_bytes: int = 10 * 1024 * 1024  # 10 MB
    backup_count: int = 5
    structured: bool = True  # JSON structured logs


@dataclass
class NotificationConfig:
    """Settings for the notification sub-system."""
    enable_cli: bool = True
    enable_dashboard: bool = True
    enable_email: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    alert_recipients: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Database settings
# ---------------------------------------------------------------------------
@dataclass
class DatabaseConfig:
    """Settings for the backing data store."""
    db_type: str = "sqlite"  # sqlite | postgresql
    sqlite_path: Path = DATA_DIR / "ids.db"
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_user: str = "ids"
    pg_password: str = ""
    pg_database: str = "ids_db"

    @property
    def connection_url(self) -> str:
        if self.db_type == "sqlite":
            return f"sqlite:///{self.sqlite_path}"
        return (
            f"postgresql://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_database}"
        )


# ---------------------------------------------------------------------------
# API settings
# ---------------------------------------------------------------------------
@dataclass
class APIConfig:
    """Settings for the FastAPI REST layer."""
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    cors_origins: List[str] = field(
        default_factory=lambda: ["http://localhost:3000"]
    )


# ---------------------------------------------------------------------------
# Master configuration – aggregates all sub-configs
# ---------------------------------------------------------------------------
@dataclass
class SystemConfig:
    """Top-level configuration container."""
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    snort: SnortConfig = field(default_factory=SnortConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    log: LogConfig = field(default_factory=LogConfig)
    notification: NotificationConfig = field(default_factory=NotificationConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    api: APIConfig = field(default_factory=APIConfig)


def load_config() -> SystemConfig:
    """Create a SystemConfig, optionally overriding from environment vars."""
    cfg = SystemConfig()

    # Allow environment-variable overrides for key settings
    if iface := os.getenv("IDS_INTERFACE"):
        cfg.capture.interface = iface
        cfg.snort.interface = iface
    if db_url := os.getenv("IDS_DATABASE_URL"):
        if "postgresql" in db_url:
            cfg.database.db_type = "postgresql"
            # Parse pg URL components if needed
        else:
            cfg.database.db_type = "sqlite"
            # Extract path from sqlite:/// URL
            path_part = db_url.replace("sqlite:///", "")
            if path_part:
                cfg.database.sqlite_path = Path(path_part)
    if os.getenv("IDS_DEBUG"):
        cfg.api.debug = True
        cfg.log.log_level = "DEBUG"

    return cfg
