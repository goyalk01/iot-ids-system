from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect

from backend.api.routes import create_app
from backend.detection.ml_detector import MLDetector
from backend.security.auth import issue_token
from backend.security.rate_limit import RateLimiter
from ml_pipeline.decision_policy import apply_decision_policy


def _request_with_headers(headers: list[tuple[bytes, bytes]], client_host: str = "10.1.1.5") -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/api/test",
        "raw_path": b"/api/test",
        "query_string": b"",
        "headers": headers,
        "client": (client_host, 50000),
        "server": ("testserver", 80),
    }
    return Request(scope)


def test_decision_policy_routes_unknown() -> None:
    probabilities = np.array([[0.52, 0.48], [0.95, 0.05]])
    class_names = ["BENIGN", "DDoS"]
    policy = {
        "global_threshold": 0.7,
        "unknown_label": "UNKNOWN",
        "class_thresholds": {"BENIGN": 0.9, "DDoS": 0.8},
    }

    labels, confidences, unknown = apply_decision_policy(probabilities, class_names, policy)

    assert labels.tolist()[0] == "UNKNOWN"
    assert bool(unknown[0]) is True
    assert labels.tolist()[1] == "BENIGN"
    assert float(confidences[1]) == pytest.approx(0.95)


def test_api_rejects_invalid_content_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDS_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("IDS_API_TOKEN", "static-token")

    app = create_app()
    client = TestClient(app)

    response = client.get("/api/health", headers={"content-length": "not-an-int"})
    assert response.status_code == 400
    assert "Invalid Content-Length" in response.text


def test_api_does_not_use_auth_fallback_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDS_DISABLE_AUTH", raising=False)
    monkeypatch.delenv("IDS_API_SECRET", raising=False)
    monkeypatch.delenv("IDS_API_TOKEN", raising=False)

    app = create_app()
    client = TestClient(app)

    response = client.get("/api/alerts", headers={"x-api-token": "dummy"})
    assert response.status_code == 500


def test_websocket_does_not_accept_query_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDS_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("IDS_API_SECRET", "super-secret")
    monkeypatch.delenv("IDS_API_TOKEN", raising=False)

    app = create_app()
    client = TestClient(app)

    token = issue_token(subject="alice", role="admin", ttl_seconds=300, secret="super-secret")

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/alerts?token={token}"):
            pass


def test_websocket_accepts_subprotocol_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IDS_DISABLE_AUTH", raising=False)
    monkeypatch.setenv("IDS_API_SECRET", "super-secret")
    monkeypatch.delenv("IDS_API_TOKEN", raising=False)

    app = create_app()
    client = TestClient(app)

    token = issue_token(subject="alice", role="admin", ttl_seconds=300, secret="super-secret")

    with client.websocket_connect("/ws/alerts", subprotocols=[f"token.{token}"]) as ws:
        ws.send_text("ping")


def test_rate_limiter_uses_token_hash_not_prefix() -> None:
    limiter = RateLimiter(requests_per_minute=5, block_seconds=5)

    req1 = _request_with_headers([(b"authorization", b"Bearer token-aaaa-1111")])
    req2 = _request_with_headers([(b"authorization", b"Bearer token-aaaa-2222")])

    key1 = limiter._client_key(req1)
    key2 = limiter._client_key(req2)

    assert key1.startswith("token:")
    assert key2.startswith("token:")
    assert key1 != key2


def test_rate_limiter_prefers_forwarded_ip() -> None:
    limiter = RateLimiter(requests_per_minute=5, block_seconds=5)

    req = _request_with_headers(
        [(b"x-forwarded-for", b"203.0.113.77, 10.0.0.1")],
        client_host="127.0.0.1",
    )

    key = limiter._client_key(req)
    assert key == "ip:203.0.113.77"


def test_ml_detector_records_load_error(tmp_path: Path) -> None:
    model_path = tmp_path / "missing_model.pkl"
    scaler_path = tmp_path / "missing_scaler.pkl"

    detector = MLDetector(model_path=model_path, scaler_path=scaler_path)
    detector.load()

    assert detector.is_ready is False
    assert detector._load_error is not None
