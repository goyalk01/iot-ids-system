"""
Central configuration for the IoT Intrusion Detection System.

All system-wide settings, paths, thresholds, and tunable parameters
are defined here for easy management and deployment customization.
"""

from __future__ import annotations

import os
import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


logger = logging.getLogger("ids.config")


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
        if self.capture_timeout < 0:
            raise ValueError("capture_timeout must be >= 0")
        if self.packet_count < 0:
            raise ValueError("packet_count must be >= 0")
        if self.snapshot_length <= 0:
            raise ValueError("snapshot_length must be > 0")
        if self.interface and not re.fullmatch(r"[a-zA-Z0-9_.:-]+", self.interface):
            raise ValueError(f"Invalid interface name: {self.interface}")
        self.pcap_output_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Feature extraction settings
# ---------------------------------------------------------------------------
@dataclass
class FeatureConfig:
    """Settings for the feature extraction pipeline."""
    flow_timeout: float = 120.0  # seconds before a flow is considered finished
    activity_timeout: float = 30.0  # seconds of inactivity to close a flow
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
    decision_policy_path: Path = MODEL_DIR / "decision_policy.json"
    model_hash_path: Path = MODEL_DIR / "rf_model.pkl.sha256"
    enforce_model_integrity: bool = True
    strict_feature_schema: bool = True
    enable_two_stage: bool = False
    stage1_model_path: Path = MODEL_DIR / "stage1_model.pkl"
    stage1_scaler_path: Path = MODEL_DIR / "stage1_scaler.pkl"
    stage1_label_encoder_path: Path = MODEL_DIR / "stage1_label_encoder.pkl"
    stage1_decision_policy_path: Path = MODEL_DIR / "stage1_decision_policy.json"
    stage1_model_hash_path: Path = MODEL_DIR / "stage1_model.pkl.sha256"
    stage1_attack_labels: List[str] = field(default_factory=lambda: ["ATTACK", "1", "attack", "True", "true"])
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

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be between 0 and 1")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if self.rf_n_estimators <= 0:
            raise ValueError("rf_n_estimators must be > 0")
        if self.rf_min_samples_split < 2:
            raise ValueError("rf_min_samples_split must be >= 2")
        if self.knn_n_neighbors < 1:
            raise ValueError("knn_n_neighbors must be >= 1")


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
        if self.interface and not re.fullmatch(r"[a-zA-Z0-9_.:-]+", self.interface):
            raise ValueError(f"Invalid interface name: {self.interface}")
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

    def __post_init__(self) -> None:
        if self.smtp_port <= 0 or self.smtp_port > 65535:
            raise ValueError("smtp_port must be in 1..65535")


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
    pg_user: str = ""  # SECURITY FIX: Default empty, load from env
    pg_password: str = ""  # SECURITY FIX: Never hardcode
    pg_database: str = "ids_db"

    @property
    def connection_url(self) -> str:
        if self.db_type == "sqlite":
            return f"sqlite:///{self.sqlite_path}"
        if self.pg_port <= 0 or self.pg_port > 65535:
            raise ValueError("pg_port must be in 1..65535")
        from urllib.parse import quote
        # URL-encode password to handle special characters
        encoded_password = quote(self.pg_password, safe="")
        return (
            f"postgresql://{self.pg_user}:{encoded_password}"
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
    auth_token: str = ""
    auth_secret: str = ""
    require_auth: bool = True
    rate_limit_per_minute: int = 120
    rate_limit_block_seconds: int = 60
    rate_limit_redis_url: str = ""
    rate_limit_redis_prefix: str = "ids:ratelimit"
    max_request_body_bytes: int = 1_000_000
    cors_origins: List[str] = field(
        default_factory=lambda: ["http://localhost:3000"]
    )
    # HTTPS/TLS settings (SECURITY FIX)
    use_https: bool = True  # Enforce HTTPS in production
    ssl_certfile: Optional[str] = None  # Path to SSL certificate
    ssl_keyfile: Optional[str] = None  # Path to SSL key file
    ssl_ca_certs: Optional[str] = None  # CA bundle for client auth
    require_client_cert: bool = False  # Mutual TLS

    def __post_init__(self) -> None:
        if self.port <= 0 or self.port > 65535:
            raise ValueError("API port must be in 1..65535")
        if self.rate_limit_per_minute <= 0:
            raise ValueError("rate_limit_per_minute must be > 0")
        if self.rate_limit_block_seconds <= 0:
            raise ValueError("rate_limit_block_seconds must be > 0")
        if self.max_request_body_bytes <= 0:
            raise ValueError("max_request_body_bytes must be > 0")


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
    debug_env = os.getenv("IDS_DEBUG")
    if debug_env and debug_env.strip().lower() in {"1", "true", "yes", "on"}:
        cfg.api.debug = True
        cfg.log.log_level = "DEBUG"

    # SECURITY FIX: Load database credentials from environment
    # Never hardcode credentials in code or config files
    if pg_user := os.getenv("IDS_POSTGRES_USER"):
        cfg.database.pg_user = pg_user
    if pg_password := os.getenv("IDS_POSTGRES_PASSWORD"):
        cfg.database.pg_password = pg_password
    if pg_host := os.getenv("IDS_POSTGRES_HOST"):
        cfg.database.pg_host = pg_host
    if pg_port_str := os.getenv("IDS_POSTGRES_PORT"):
        try:
            cfg.database.pg_port = int(pg_port_str)
        except ValueError:
            logger.warning("Invalid IDS_POSTGRES_PORT=%r; keeping default port %d", pg_port_str, cfg.database.pg_port)

    # Optional API auth token for production API access control.
    cfg.api.auth_token = os.getenv("IDS_API_TOKEN", cfg.api.auth_token)
    cfg.api.auth_secret = os.getenv("IDS_API_SECRET", cfg.api.auth_secret)
    cfg.api.rate_limit_redis_url = os.getenv("IDS_REDIS_URL", cfg.api.rate_limit_redis_url)
    cfg.api.rate_limit_redis_prefix = os.getenv("IDS_REDIS_PREFIX", cfg.api.rate_limit_redis_prefix)
    if os.getenv("IDS_DISABLE_AUTH"):
        cfg.api.require_auth = False

    # HTTPS/TLS configuration (SECURITY FIX)
    if ssl_cert := os.getenv("IDS_SSL_CERTFILE"):
        cfg.api.ssl_certfile = ssl_cert
    if ssl_key := os.getenv("IDS_SSL_KEYFILE"):
        cfg.api.ssl_keyfile = ssl_key
    if ssl_ca := os.getenv("IDS_SSL_CA_CERTS"):
        cfg.api.ssl_ca_certs = ssl_ca
    if os.getenv("IDS_REQUIRE_CLIENT_CERT"):
        cfg.api.require_client_cert = True
    if os.getenv("IDS_DISABLE_HTTPS"):
        cfg.api.use_https = False

    # CORS configuration (SECURITY FIX)
    if cors_origins := os.getenv("IDS_CORS_ORIGINS"):
        cfg.api.cors_origins = [o.strip() for o in cors_origins.split(",")]

    if not cfg.api.cors_origins:
        raise ValueError("IDS_CORS_ORIGINS cannot be empty")
    if "*" in cfg.api.cors_origins and not cfg.api.debug:
        raise ValueError("Wildcard CORS origin is not allowed outside debug mode")

    if cfg.features.activity_timeout <= 0 or cfg.features.activity_timeout > cfg.features.flow_timeout:
        raise ValueError("activity_timeout must be > 0 and <= flow_timeout")

    # Prefer environment variable for SMTP password over static config.
    smtp_pw = os.getenv("IDS_SMTP_PASSWORD")
    if smtp_pw is not None:
        cfg.notification.smtp_password = smtp_pw
    if cfg.notification.enable_email and not cfg.notification.smtp_password:
        cfg.notification.enable_email = False

    strict_config = os.getenv("IDS_STRICT_CONFIG", "0").strip().lower() in {"1", "true", "yes"}
    if strict_config and cfg.api.require_auth and not cfg.api.auth_secret and not cfg.api.auth_token:
        raise ValueError("Auth enabled but IDS_API_SECRET or IDS_API_TOKEN is not configured")

    return cfg
