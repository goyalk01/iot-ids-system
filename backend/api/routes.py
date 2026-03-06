"""
FastAPI REST + WebSocket API
============================
Exposes the IDS data to the Next.js dashboard and any other consumers.

Endpoints
---------
GET  /api/health              – System health check
GET  /api/alerts              – Recent alerts (paginated)
GET  /api/alerts/stats        – Alert statistics (counts by severity / type)
GET  /api/traffic/summary     – Network traffic summary
GET  /api/model/info          – Loaded ML model metadata
GET  /api/system/logs         – System log entries
GET  /api/system/stats        – CPU / memory / uptime
WS   /ws/alerts               – Real-time alert stream
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import platform
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config.settings import load_config

logger = logging.getLogger("ids.api")

# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = "ok"
    uptime_s: float
    version: str = "1.0.0"
    platform: str = platform.system()

class AlertOut(BaseModel):
    id: Optional[int] = None
    timestamp: str
    source_ip: str
    destination_ip: str
    source_port: int = 0
    destination_port: int = 0
    attack_type: str
    detection_method: str
    severity: str
    confidence_score: float = 0.0
    description: str = ""

class AlertStats(BaseModel):
    total: int = 0
    by_severity: Dict[str, int] = {}
    by_type: Dict[str, int] = {}
    by_method: Dict[str, int] = {}

class TrafficSummary(BaseModel):
    packets_processed: int = 0
    flows_emitted: int = 0
    capture_running: bool = False

class ModelInfo(BaseModel):
    model_loaded: bool = False
    model_type: str = ""
    model_path: str = ""
    confidence_threshold: float = 0.0

class SystemStats(BaseModel):
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    uptime_s: float = 0.0
    platform: str = platform.system()
    python_version: str = platform.python_version()


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
_start_time = time.time()

# These are lazily set by the IDS engine after startup
_alert_processor = None
_feature_extractor = None
_ml_detector = None
_capture = None
_dashboard_notifier = None


def set_components(
    alert_processor=None,
    feature_extractor=None,
    ml_detector=None,
    capture=None,
    dashboard_notifier=None,
):
    """Inject running IDS components into the API module."""
    global _alert_processor, _feature_extractor, _ml_detector, _capture, _dashboard_notifier
    _alert_processor = alert_processor
    _feature_extractor = feature_extractor
    _ml_detector = ml_detector
    _capture = capture
    _dashboard_notifier = dashboard_notifier


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""
    config = load_config()

    app = FastAPI(
        title="IoT Intrusion Detection System API",
        version="1.0.0",
        description="REST + WebSocket API for the Hybrid IDS",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/api/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(uptime_s=round(time.time() - _start_time, 1))

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------
    @app.get("/api/alerts", response_model=List[AlertOut])
    async def get_alerts(limit: int = Query(50, ge=1, le=500)):
        if _alert_processor is None:
            return []
        rows = _alert_processor.get_recent_alerts(limit=limit)
        return [AlertOut(**r) for r in rows]

    @app.get("/api/alerts/stats", response_model=AlertStats)
    async def alert_stats():
        if _alert_processor is None:
            return AlertStats()
        rows = _alert_processor.get_recent_alerts(limit=1000)
        stats = AlertStats(total=len(rows))
        for r in rows:
            sev = r.get("severity", "unknown")
            stats.by_severity[sev] = stats.by_severity.get(sev, 0) + 1
            atype = r.get("attack_type", "unknown")
            stats.by_type[atype] = stats.by_type.get(atype, 0) + 1
            method = r.get("detection_method", "unknown")
            stats.by_method[method] = stats.by_method.get(method, 0) + 1
        return stats

    # ------------------------------------------------------------------
    # Traffic
    # ------------------------------------------------------------------
    @app.get("/api/traffic/summary", response_model=TrafficSummary)
    async def traffic_summary():
        if _feature_extractor is None:
            return TrafficSummary()
        fstats = _feature_extractor.stats
        return TrafficSummary(
            packets_processed=fstats.get("packets_processed", 0),
            flows_emitted=fstats.get("flows_emitted", 0),
            capture_running=_capture.is_running if _capture else False,
        )

    # ------------------------------------------------------------------
    # Model info
    # ------------------------------------------------------------------
    @app.get("/api/model/info", response_model=ModelInfo)
    async def model_info():
        if _ml_detector is None:
            return ModelInfo()
        return ModelInfo(
            model_loaded=_ml_detector.is_ready,
            model_type=type(getattr(_ml_detector, "_model", None)).__name__
            if _ml_detector.is_ready else "",
            model_path=str(_ml_detector.model_path),
            confidence_threshold=_ml_detector.confidence_threshold,
        )

    # ------------------------------------------------------------------
    # System stats
    # ------------------------------------------------------------------
    @app.get("/api/system/stats", response_model=SystemStats)
    async def system_stats():
        cpu = mem = 0.0
        try:
            import psutil
            cpu = psutil.cpu_percent(interval=0.1)
            mem = psutil.virtual_memory().percent
        except ImportError:
            pass
        return SystemStats(
            cpu_percent=cpu,
            memory_percent=mem,
            uptime_s=round(time.time() - _start_time, 1),
        )

    # ------------------------------------------------------------------
    # System logs
    # ------------------------------------------------------------------
    @app.get("/api/system/logs")
    async def system_logs(limit: int = Query(100, ge=1, le=1000)):
        from backend.database.models import SystemLog, session_scope
        try:
            with session_scope() as session:
                rows = (
                    session.query(SystemLog)
                    .order_by(SystemLog.timestamp.desc())
                    .limit(limit)
                    .all()
                )
                return [
                    {
                        "id": r.id,
                        "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                        "level": r.level,
                        "module": r.module,
                        "message": r.message,
                    }
                    for r in rows
                ]
        except Exception as exc:
            logger.error("Failed to fetch system logs: %s", exc)
            return []

    # ------------------------------------------------------------------
    # WebSocket – real-time alerts
    # ------------------------------------------------------------------
    @app.websocket("/ws/alerts")
    async def ws_alerts(websocket: WebSocket):
        await websocket.accept()
        logger.info("WebSocket client connected")
        try:
            while True:
                # Check for incoming messages to keep connection alive
                try:
                    await asyncio.wait_for(
                        websocket.receive_text(), timeout=0.1
                    )
                except asyncio.TimeoutError:
                    pass  # No client message — expected

                if _dashboard_notifier:
                    pending = _dashboard_notifier.get_pending()
                    for alert in pending:
                        await websocket.send_json(alert)
                await asyncio.sleep(0.3)
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")
        except Exception as exc:
            logger.debug("WebSocket closed: %s", exc)

    return app
