"""
Structured Logging System
=========================
Provides JSON-structured logging for all IDS components with automatic
database persistence and rotating file handlers.

Log Format::

    {
        "timestamp": "2026-03-06T12:00:00.000Z",
        "level": "WARNING",
        "module": "detection.ml",
        "message": "Anomaly detected",
        "source_ip": "192.168.1.50",
        "destination_ip": "10.0.0.1",
        "attack_type": "DDoS",
        "detection_method": "ml",
        "confidence_score": 0.92
    }
"""

from __future__ import annotations

import datetime
import json
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config.settings import LogConfig, load_config

# ---------------------------------------------------------------------------
# JSON Formatter
# ---------------------------------------------------------------------------
class JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }
        # Attach extra fields injected by IDS modules
        for key in (
            "source_ip", "destination_ip", "attack_type",
            "detection_method", "confidence_score", "extra",
        ):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, default=str)


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def setup_logging(config: Optional[LogConfig] = None) -> logging.Logger:
    """
    Configure the root *ids* logger with console + rotating-file handlers.

    Returns the configured ``ids`` logger instance.
    """
    if config is None:
        config = load_config().log

    root_logger = logging.getLogger("ids")
    root_logger.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))

    # Prevent duplicate handlers on repeated calls
    if root_logger.handlers:
        return root_logger

    # --- Console handler (coloured plain text for dev) ---
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)-24s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console.setFormatter(console_fmt)
    root_logger.addHandler(console)

    # --- Rotating file handler (JSON structured) ---
    config.log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        filename=str(config.log_file),
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    if config.structured:
        file_handler.setFormatter(JSONFormatter())
    else:
        file_handler.setFormatter(console_fmt)
    root_logger.addHandler(file_handler)

    root_logger.info("Logging initialised – level=%s file=%s", config.log_level, config.log_file)
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the *ids* namespace."""
    return logging.getLogger(f"ids.{name}")


# ---------------------------------------------------------------------------
# Database log writer (optional – called by alert processor)
# ---------------------------------------------------------------------------
class DBLogWriter:
    """Persist structured log entries into the system_logs table."""

    def write(
        self,
        level: str,
        module: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        from backend.database.models import SystemLog, session_scope

        try:
            with session_scope() as session:
                entry = SystemLog(
                    level=level,
                    module=module,
                    message=message,
                    extra=json.dumps(extra) if extra else None,
                )
                session.add(entry)
        except Exception as exc:
            logging.getLogger("ids.db_log").error("DB log write failed: %s", exc)
