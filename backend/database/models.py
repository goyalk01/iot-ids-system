"""
SQLAlchemy database models for the IDS.

Tables:
    - network_events : raw captured network event metadata
    - alerts         : processed detection alerts
    - model_predictions : ML model inference records
    - system_logs    : operational system log entries
"""

from __future__ import annotations

import datetime
import threading
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from backend.config.settings import load_config

Base = declarative_base()


def _utcnow() -> datetime.datetime:
    """Timezone-aware UTC timestamp compatible with Python 3.12+."""
    return datetime.datetime.now(datetime.timezone.utc)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class NetworkEvent(Base):
    """Raw network event captured by the traffic module."""

    __tablename__ = "network_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=_utcnow, index=True)
    source_ip = Column(String(45), nullable=False, index=True)
    destination_ip = Column(String(45), nullable=False, index=True)
    source_port = Column(Integer)
    destination_port = Column(Integer)
    protocol = Column(String(10))
    packet_length = Column(Integer)
    flags = Column(String(32))
    payload_summary = Column(Text)


class Alert(Base):
    """Unified alert produced by either Snort or ML detection."""

    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=_utcnow, index=True)
    source_ip = Column(String(45), nullable=False)
    destination_ip = Column(String(45), nullable=False)
    source_port = Column(Integer)
    destination_port = Column(Integer)
    attack_type = Column(String(128), nullable=False, index=True)
    detection_method = Column(String(32), nullable=False, index=True)  # snort | ml
    severity = Column(String(16), default="medium")
    confidence_score = Column(Float, default=0.0)
    description = Column(Text)
    raw_data = Column(Text)


class ModelPrediction(Base):
    """Individual ML model prediction record."""

    __tablename__ = "model_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=_utcnow)
    model_name = Column(String(64), nullable=False)
    predicted_label = Column(String(128), nullable=False)
    confidence = Column(Float)
    feature_hash = Column(String(64))
    source_ip = Column(String(45))
    destination_ip = Column(String(45))


class SystemLog(Base):
    """Structured operational system log entry."""

    __tablename__ = "system_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=_utcnow, index=True)
    level = Column(String(16), nullable=False, index=True)
    module = Column(String(64))
    message = Column(Text, nullable=False)
    extra = Column(Text)


# ---------------------------------------------------------------------------
# Engine / Session helpers
# ---------------------------------------------------------------------------
_engine = None
_SessionLocal = None
_lock = threading.Lock()


def get_engine(config=None):
    """Get or create the SQLAlchemy engine (thread-safe singleton)."""
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:  # double-checked locking
                if config is None:
                    config = load_config()
                _engine = create_engine(
                    config.database.connection_url,
                    echo=False,
                    pool_pre_ping=True,
                )
    return _engine


def get_session(config=None) -> Session:
    """Get a new database session."""
    global _SessionLocal
    if _SessionLocal is None:
        with _lock:
            if _SessionLocal is None:
                engine = get_engine(config)
                _SessionLocal = sessionmaker(bind=engine)
    return _SessionLocal()


@contextmanager
def session_scope(config=None) -> Generator[Session, None, None]:
    """Context manager that auto-commits / rolls-back / closes the session."""
    session = get_session(config)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(config=None) -> None:
    """Create all tables if they don't already exist."""
    engine = get_engine(config)
    Base.metadata.create_all(engine)
