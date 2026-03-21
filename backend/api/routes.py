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
import os
import platform as platform_module
import time
import hashlib
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from backend.config.settings import load_config
from backend.security.auth import AuthContext, revoke_token, verify_token
from backend.security.rate_limit import RateLimiter, RateLimitMiddleware

logger = logging.getLogger("ids.api")

# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = "ok"
    uptime_s: float
    version: str = "1.0.0"
    platform: str = platform_module.system()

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
    alert_level: str = "MEDIUM"
    route: str = "soc_queue"
    decision_state: str = "confirmed"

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
    model_mode: str = "single-stage"
    model_path: str = ""
    confidence_threshold: float = 0.0


class SystemLogOut(BaseModel):
    id: int
    timestamp: str = ""
    level: str = Field(default="INFO", max_length=16)
    module: str = Field(default="", max_length=64)
    message: str = Field(default="", max_length=2048)

class SystemStats(BaseModel):
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    uptime_s: float = 0.0
    platform: str = platform_module.system()
    python_version: str = platform_module.python_version()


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
_drift_monitor = None


def set_components(
    alert_processor=None,
    feature_extractor=None,
    ml_detector=None,
    capture=None,
    dashboard_notifier=None,
    drift_monitor=None,
):
    """Inject running IDS components into the API module."""
    global _alert_processor, _feature_extractor, _ml_detector, _capture, _dashboard_notifier, _drift_monitor
    _alert_processor = alert_processor
    _feature_extractor = feature_extractor
    _ml_detector = ml_detector
    _capture = capture
    _dashboard_notifier = dashboard_notifier
    _drift_monitor = drift_monitor


class FeedbackIn(BaseModel):
    true_label: str = Field(min_length=1, max_length=128)
    predicted_label: str = Field(min_length=1, max_length=128)
    true_is_attack: bool
    predicted_is_attack: bool

    @field_validator("true_label", "predicted_label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- ")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("label cannot be empty")
        if any(ch not in allowed for ch in cleaned):
            raise ValueError("label contains unsafe characters")
        return cleaned


class RevokeTokenIn(BaseModel):
    token: str = Field(min_length=20, max_length=4096)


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

    app.add_middleware(
        RateLimitMiddleware,
        limiter=RateLimiter(
            requests_per_minute=config.api.rate_limit_per_minute,
            block_seconds=config.api.rate_limit_block_seconds,
            redis_url=config.api.rate_limit_redis_url,
            redis_prefix=config.api.rate_limit_redis_prefix,
        ),
    )

    limiter = RateLimiter(
        requests_per_minute=config.api.rate_limit_per_minute,
        block_seconds=config.api.rate_limit_block_seconds,
        redis_url=config.api.rate_limit_redis_url,
        redis_prefix=f"{config.api.rate_limit_redis_prefix}:ws",
    )

    active_ws_clients: Dict[str, int] = {}
    ws_clients_lock = asyncio.Lock()

    @app.middleware("http")
    async def limit_request_body(request, call_next):
        content_length_raw = request.headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except (TypeError, ValueError, OverflowError):
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
            if content_length < 0 or content_length > config.api.max_request_body_bytes:
                return JSONResponse(status_code=413, content={"detail": "Payload too large"})
        return await call_next(request)

    api_token = config.api.auth_token or os.getenv("IDS_API_TOKEN", "")
    api_secret = config.api.auth_secret or os.getenv("IDS_API_SECRET", "")

    def _extract_token(authorization: Optional[str], x_api_token: Optional[str]) -> str:
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return x_api_token or ""

    def require_auth(
        authorization: Optional[str] = Header(default=None),
        x_api_token: Optional[str] = Header(default=None),
    ) -> AuthContext:
        if not config.api.require_auth:
            # When auth is disabled, grant viewer role (not admin) for safety
            return AuthContext(subject="anonymous", role="viewer", expires_at=2**31 - 1)

        token = _extract_token(authorization, x_api_token)
        if not token:
            raise HTTPException(status_code=401, detail="Unauthorized")

        if not api_secret and not api_token:
            raise HTTPException(status_code=500, detail="Auth is enabled but no token/secret configured")

        context = verify_token(token=token, secret=api_secret, static_token=api_token)
        if context is None:
            raise HTTPException(status_code=401, detail="Unauthorized")
        return context

    def require_admin(ctx: AuthContext = Depends(require_auth)) -> AuthContext:
        if ctx.role != "admin":
            raise HTTPException(status_code=403, detail="Forbidden")
        return ctx

    def ws_token_ok(websocket: WebSocket) -> Optional[AuthContext]:
        """Validate WebSocket auth and return AuthContext with expiry info, or None on failure."""
        if not config.api.require_auth:
            # When auth is disabled, grant viewer role (not admin) for safety
            return AuthContext(subject="anonymous", role="viewer", expires_at=2**31 - 1)
        supplied = websocket.headers.get("authorization")
        x_api_key = websocket.headers.get("x-api-token")
        if not supplied and not x_api_key:
            ws_protocols = websocket.headers.get("sec-websocket-protocol", "")
            for item in ws_protocols.split(","):
                item = item.strip()
                if item.startswith("token."):
                    x_api_key = item[len("token.") :]
                    break

        token = _extract_token(supplied, x_api_key)
        if not token:
            return None
        return verify_token(token=token, secret=api_secret, static_token=api_token)

    def ws_client_key(websocket: WebSocket) -> str:
        auth = websocket.headers.get("authorization", "")
        token = websocket.headers.get("x-api-token", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip() or token
        if token:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"token:{token_hash}"

        host = websocket.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if not host:
            host = websocket.client.host if websocket.client else "unknown"
        return f"ip:{host}"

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
    async def get_alerts(limit: int = Query(50, ge=1, le=500), _auth: None = Depends(require_auth)):
        if _alert_processor is None:
            return []
        rows = _alert_processor.get_recent_alerts(limit=limit)
        return [AlertOut(**r) for r in rows]

    @app.get("/api/alerts/stats", response_model=AlertStats)
    async def alert_stats(_auth: None = Depends(require_auth)):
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
    async def traffic_summary(_auth: None = Depends(require_auth)):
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
    async def model_info(_auth: None = Depends(require_auth)):
        if _ml_detector is None:
            return ModelInfo()
        if hasattr(_ml_detector, "stage2"):
            model_type = type(getattr(_ml_detector.stage2, "_model", None)).__name__ if _ml_detector.is_ready else ""
            model_mode = "two-stage"
        else:
            model_type = type(getattr(_ml_detector, "_model", None)).__name__ if _ml_detector.is_ready else ""
            model_mode = "single-stage"
        return ModelInfo(
            model_loaded=_ml_detector.is_ready,
            model_type=model_type,
            model_mode=model_mode,
            model_path=str(_ml_detector.model_path),
            confidence_threshold=_ml_detector.confidence_threshold,
        )

    # ------------------------------------------------------------------
    # System stats
    # ------------------------------------------------------------------
    @app.get("/api/system/stats", response_model=SystemStats)
    async def system_stats(_auth: None = Depends(require_auth)):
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
    @app.get("/api/system/logs", response_model=List[SystemLogOut])
    async def system_logs(limit: int = Query(100, ge=1, le=1000), _auth: None = Depends(require_admin)):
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
                        "level": str(r.level or "")[:16],
                        "module": str(r.module or "")[:64],
                        "message": str(r.message or "")[:2048],
                    }
                    for r in rows
                ]
        except Exception as exc:
            logger.error("Failed to fetch system logs: %s", exc)
            return []

    @app.get("/api/monitoring/metrics")
    async def monitoring_metrics(_auth: None = Depends(require_auth)):
        if _drift_monitor is None:
            return {
                "events": 0,
                "drift_alerts": [],
            }
        return _drift_monitor.get_metrics()

    @app.post("/api/monitoring/feedback")
    async def monitoring_feedback(payload: FeedbackIn, _auth: None = Depends(require_admin)):
        if _drift_monitor is None:
            return {"status": "ignored", "reason": "monitor_disabled"}
        _drift_monitor.record_feedback(
            true_label=payload.true_label,
            predicted_label=payload.predicted_label,
            true_is_attack=payload.true_is_attack,
            predicted_is_attack=payload.predicted_is_attack,
        )
        return {"status": "ok"}

    @app.post("/api/auth/revoke")
    async def revoke_api_token(payload: RevokeTokenIn, _auth: None = Depends(require_admin)):
        if not api_secret:
            raise HTTPException(status_code=500, detail="Token revocation requires IDS_API_SECRET")
        if not revoke_token(token=payload.token, secret=api_secret):
            raise HTTPException(status_code=400, detail="Invalid or non-revocable token")
        return {"status": "revoked"}

    # ------------------------------------------------------------------
    # WebSocket – real-time alerts
    # ------------------------------------------------------------------
    @app.websocket("/ws/alerts")
    async def ws_alerts(websocket: WebSocket):
        client_key = ws_client_key(websocket)
        async with ws_clients_lock:
            if active_ws_clients.get(client_key, 0) >= 3:
                await websocket.close(code=1008, reason="Too many concurrent connections")
                return

        ok, _retry_after = limiter.check(websocket)
        if not ok:
            await websocket.close(code=1008, reason="Rate limit exceeded")
            return

        auth_context = ws_token_ok(websocket)
        if config.api.require_auth and auth_context is None:
            await websocket.close(code=1008)
            return
        await websocket.accept()
        async with ws_clients_lock:
            active_ws_clients[client_key] = active_ws_clients.get(client_key, 0) + 1
        logger.info("WebSocket client connected")

        # Track expiry for periodic re-validation
        token_expires_at = auth_context.expires_at if auth_context else 2**31 - 1
        last_expiry_check = time.time()
        EXPIRY_CHECK_INTERVAL = 30.0  # Re-check token validity every 30 seconds
        supplied = websocket.headers.get("authorization")
        x_api_key = websocket.headers.get("x-api-token")
        if not supplied and not x_api_key:
            ws_protocols = websocket.headers.get("sec-websocket-protocol", "")
            for item in ws_protocols.split(","):
                item = item.strip()
                if item.startswith("token."):
                    x_api_key = item[len("token.") :]
                    break
        ws_token_value = _extract_token(supplied, x_api_key)

        try:
            while True:
                # Periodically verify token hasn't expired (production security requirement)
                now = time.time()
                if now - last_expiry_check >= EXPIRY_CHECK_INTERVAL:
                    last_expiry_check = now
                    if now >= token_expires_at:
                        logger.info("WebSocket token expired; closing connection")
                        await websocket.close(code=1008, reason="Token expired")
                        return
                    if config.api.require_auth and ws_token_value:
                        refreshed_ctx = verify_token(token=ws_token_value, secret=api_secret, static_token=api_token)
                        if refreshed_ctx is None:
                            logger.info("WebSocket token revoked/invalid; closing connection")
                            await websocket.close(code=1008, reason="Token invalid")
                            return
                        token_expires_at = refreshed_ctx.expires_at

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
        finally:
            async with ws_clients_lock:
                current = active_ws_clients.get(client_key, 0)
                if current <= 1:
                    active_ws_clients.pop(client_key, None)
                else:
                    active_ws_clients[client_key] = current - 1

    return app
