"""
Alert Processing Module
=======================
Merges alerts from both detection engines (Snort signature + ML anomaly),
classifies severity, deduplicates, and persists to the database.

Responsibilities
----------------
* Receive ``DetectionResult`` from ML detector
* Receive ``SnortAlert`` from Snort manager
* Normalise into a unified ``Alert`` DB record
* Classify severity (low / medium / high / critical)
* De-duplicate within a configurable time window
* Persist to database
* Forward alerts to the notification system
"""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Any, Callable, Dict, List, Optional

from backend.database.models import Alert as AlertModel, init_db, session_scope
from backend.detection.ml_detector import DetectionResult
from backend.detection.snort_detector import SnortAlert

logger = logging.getLogger("ids.alerting")

# ---------------------------------------------------------------------------
# Input sanitization
# ---------------------------------------------------------------------------
_SAFE_LABEL_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\s]+$")
_MAX_LABEL_LENGTH = 128


def _sanitize_label(label: str) -> str:
    """
    Sanitize ML model output labels to prevent injection attacks.

    Labels from ML models could be poisoned if training data was compromised.
    This ensures only safe characters are used in alert descriptions and DB storage.
    """
    label = str(label).strip()[:_MAX_LABEL_LENGTH]
    if not _SAFE_LABEL_PATTERN.match(label):
        # Replace unsafe characters with underscores
        label = re.sub(r"[^a-zA-Z0-9_\-\s]", "_", label)
    return label


# ---------------------------------------------------------------------------
# Alert severity mapping
# ---------------------------------------------------------------------------
_ML_SEVERITY_MAP: Dict[str, str] = {
    "DDoS": "critical",
    "DoS Hulk": "critical",
    "DoS GoldenEye": "critical",
    "DoS slowloris": "high",
    "DoS Slowhttptest": "high",
    "FTP-Patator": "high",
    "SSH-Patator": "high",
    "Bot": "high",
    "Infiltration": "critical",
    "Web Attack": "high",
    "Heartbleed": "critical",
    "PortScan": "medium",
    "BENIGN": "low",
}


def classify_severity(
    attack_type: str, confidence: float = 0.0, priority: int = 0
) -> str:
    """Determine alert severity from attack type, confidence, and Snort priority."""
    # Snort priority takes precedence if available
    if priority:
        if priority <= 1:
            return "critical"
        if priority == 2:
            return "high"
        if priority == 3:
            return "medium"
        return "low"

    # ML-based severity
    base = _ML_SEVERITY_MAP.get(attack_type)
    if base is None:
        if confidence >= 0.95:
            base = "high"
        elif confidence >= 0.80:
            base = "medium"
        else:
            base = "low"
    # Upgrade severity if confidence is very high
    if confidence >= 0.95 and base == "medium":
        return "high"
    if confidence >= 0.99 and base == "high":
        return "critical"
    return base


def classify_alert_level_and_route(
    *,
    severity: str,
    confidence: float,
    is_uncertain: bool,
    detection_method: str,
) -> tuple[str, str]:
    """
    SOC-oriented alert control.

    Returns (level, route):
    - HIGH   -> immediate SOC queue
    - MEDIUM -> analyst queue
    - LOW    -> triage/monitoring
    """
    sev = severity.lower()
    if is_uncertain:
        return "LOW", "triage"
    if detection_method == "snort" and sev in {"critical", "high"}:
        return "HIGH", "soc_immediate"
    if confidence >= 0.95 and sev in {"critical", "high"}:
        return "HIGH", "soc_immediate"
    if confidence >= 0.75 or sev in {"high", "medium"}:
        return "MEDIUM", "soc_queue"
    return "LOW", "triage"


# ---------------------------------------------------------------------------
# Dedup cache
# ---------------------------------------------------------------------------
class _DedupCache:
    """LRU-style deduplication cache with expiry."""

    def __init__(self, max_size: int = 5_000, ttl: float = 30.0) -> None:
        self._cache: OrderedDict[str, float] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl

    def is_duplicate(self, key: str) -> bool:
        now = time.time()
        # Purge expired entries
        while self._cache:
            oldest_key, oldest_ts = next(iter(self._cache.items()))
            if now - oldest_ts > self._ttl:
                self._cache.pop(oldest_key)
            else:
                break

        if key in self._cache:
            return True

        self._cache[key] = now
        if len(self._cache) > self._max_size:
            self._cache.popitem(last=False)
        return False


# ---------------------------------------------------------------------------
# Alert Processor
# ---------------------------------------------------------------------------
class AlertProcessor:
    """
    Central alert processing engine.

    Usage::

        processor = AlertProcessor()
        processor.on_alert(my_notification_callback)

        # From ML detector
        processor.process_ml_result(result, src_ip, dst_ip)

        # From Snort
        processor.process_snort_alert(snort_alert)
    """

    def __init__(
        self,
        dedup_ttl: float = 30.0,
        store_benign: bool = False,
        async_persist: bool = True,
        persist_queue_size: int = 10_000,
    ) -> None:
        self._dedup = _DedupCache(ttl=dedup_ttl)
        self._callbacks: List[Callable[[Dict[str, Any]], None]] = []
        self._store_benign = store_benign
        self._stats = {
            "total_processed": 0,
            "attacks_detected": 0,
            "duplicates_skipped": 0,
            "db_writes": 0,
            "db_write_failures": 0,
        }
        self._async_persist = bool(async_persist)
        self._persist_queue: "Queue[Dict[str, Any]]" = Queue(maxsize=max(100, int(persist_queue_size)))
        self._persist_running = True
        self._persist_thread: Optional[threading.Thread] = None
        init_db()
        if self._async_persist:
            self._persist_thread = threading.Thread(target=self._persist_loop, daemon=True)
            self._persist_thread.start()

    # ---- callbacks --------------------------------------------------------
    def on_alert(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Register a callback invoked for every new non-duplicate alert."""
        self._callbacks.append(callback)

    def _notify(self, alert_dict: Dict[str, Any]) -> None:
        for cb in self._callbacks:
            try:
                cb(alert_dict)
            except Exception as exc:
                logger.error("Alert callback error: %s", exc)

    # ---- dedup key --------------------------------------------------------
    @staticmethod
    def _dedup_key(
        src_ip: str, dst_ip: str, attack_type: str, method: str
    ) -> str:
        raw = f"{src_ip}|{dst_ip}|{attack_type}|{method}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _validate_endpoint(source_ip: str, destination_ip: str, source_port: int, destination_port: int) -> None:
        ipaddress.ip_address(source_ip)
        ipaddress.ip_address(destination_ip)
        if not (0 <= source_port <= 65535):
            raise ValueError(f"Invalid source_port: {source_port}")
        if not (0 <= destination_port <= 65535):
            raise ValueError(f"Invalid destination_port: {destination_port}")

    # ---- ML alerts --------------------------------------------------------
    def process_ml_result(
        self,
        result: DetectionResult,
        source_ip: str = "0.0.0.0",
        destination_ip: str = "0.0.0.0",
        source_port: int = 0,
        destination_port: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Process an ML detection result into the alert pipeline."""
        self._stats["total_processed"] += 1

        try:
            self._validate_endpoint(source_ip, destination_ip, source_port, destination_port)
        except Exception as exc:
            logger.warning("Dropped ML alert with invalid endpoint fields: %s", exc)
            return None

        if not result.is_attack and not self._store_benign:
            return None

        self._stats["attacks_detected"] += 1

        # SECURITY: Sanitize label from ML model to prevent injection attacks
        safe_label = _sanitize_label(result.label)
        safe_model_name = _sanitize_label(result.model_name)

        severity = classify_severity(safe_label, result.confidence)

        key = self._dedup_key(source_ip, destination_ip, safe_label, "ml")
        if self._dedup.is_duplicate(key):
            self._stats["duplicates_skipped"] += 1
            return None

        alert_dict = {
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "source_ip": source_ip,
            "destination_ip": destination_ip,
            "source_port": source_port,
            "destination_port": destination_port,
            "attack_type": safe_label,
            "detection_method": "ml",
            "severity": severity,
            "confidence_score": result.confidence,
            "description": (
                f"ML model '{safe_model_name}' detected {safe_label} "
                f"with {result.confidence:.2%} confidence"
            ),
            "decision_state": "uncertain" if result.is_uncertain else "confirmed",
        }

        level, route = classify_alert_level_and_route(
            severity=severity,
            confidence=result.confidence,
            is_uncertain=result.is_uncertain,
            detection_method="ml",
        )
        alert_dict["alert_level"] = level
        alert_dict["route"] = route

        self._persist(alert_dict)
        self._notify(alert_dict)
        return alert_dict

    # ---- Snort alerts -----------------------------------------------------
    def process_snort_alert(self, alert: SnortAlert) -> Optional[Dict[str, Any]]:
        """Process a Snort alert into the pipeline with full input validation."""
        self._stats["total_processed"] += 1

        # Validate Snort alert endpoint data (defense against malformed Snort output)
        try:
            self._validate_endpoint(
                alert.source_ip,
                alert.destination_ip,
                alert.source_port,
                alert.destination_port,
            )
        except Exception as exc:
            logger.warning("Dropped Snort alert with invalid endpoint fields: %s", exc)
            return None

        self._stats["attacks_detected"] += 1

        # Sanitize string fields to prevent injection
        safe_sig_name = str(alert.signature_name)[:128]
        safe_sig_id = str(alert.signature_id)[:32]
        safe_classification = str(alert.classification)[:128]

        severity = classify_severity(safe_sig_name, priority=alert.priority)

        key = self._dedup_key(
            alert.source_ip, alert.destination_ip,
            safe_sig_name, "snort",
        )
        if self._dedup.is_duplicate(key):
            self._stats["duplicates_skipped"] += 1
            return None

        alert_dict = {
            "timestamp": alert.timestamp,
            "source_ip": alert.source_ip,
            "destination_ip": alert.destination_ip,
            "source_port": alert.source_port,
            "destination_port": alert.destination_port,
            "attack_type": safe_sig_name,
            "detection_method": "snort",
            "severity": severity,
            "confidence_score": 1.0,
            "description": (
                f"Snort signature [{safe_sig_id}] "
                f"{safe_classification} (priority {alert.priority})"
            ),
            "decision_state": "confirmed",
        }

        level, route = classify_alert_level_and_route(
            severity=severity,
            confidence=1.0,
            is_uncertain=False,
            detection_method="snort",
        )
        alert_dict["alert_level"] = level
        alert_dict["route"] = route

        self._persist(alert_dict)
        self._notify(alert_dict)
        return alert_dict

    # ---- persistence ------------------------------------------------------
    def _persist(self, alert_dict: Dict[str, Any]) -> None:
        """Write alert to the database (async queue by default)."""
        if self._async_persist:
            try:
                self._persist_queue.put_nowait(dict(alert_dict))
                return
            except Exception:
                logger.warning("Persist queue full, falling back to sync DB write")
        self._persist_sync(alert_dict)

    def _persist_sync(self, alert_dict: Dict[str, Any]) -> None:
        try:
            with session_scope() as session:
                record = AlertModel(
                    source_ip=alert_dict["source_ip"],
                    destination_ip=alert_dict["destination_ip"],
                    source_port=alert_dict.get("source_port", 0),
                    destination_port=alert_dict.get("destination_port", 0),
                    attack_type=alert_dict["attack_type"],
                    detection_method=alert_dict["detection_method"],
                    severity=alert_dict["severity"],
                    confidence_score=alert_dict.get("confidence_score", 0.0),
                    description=alert_dict.get("description", ""),
                    raw_data=json.dumps(alert_dict, default=str),
                )
                session.add(record)
            self._stats["db_writes"] += 1
        except Exception as exc:
            self._stats["db_write_failures"] += 1
            logger.error("Failed to persist alert: %s", exc)

    def _persist_loop(self) -> None:
        while self._persist_running or not self._persist_queue.empty():
            try:
                item = self._persist_queue.get(timeout=0.5)
            except Empty:
                continue
            try:
                self._persist_sync(item)
            finally:
                self._persist_queue.task_done()

    def shutdown(self, timeout: float = 2.0) -> None:
        self._persist_running = False
        if self._persist_thread and self._persist_thread.is_alive():
            self._persist_thread.join(timeout=timeout)

    # ---- stats ------------------------------------------------------------
    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def get_recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Query recent alerts from the database."""
        try:
            with session_scope() as session:
                rows = (
                    session.query(AlertModel)
                    .order_by(AlertModel.timestamp.desc())
                    .limit(limit)
                    .all()
                )
                output: List[Dict[str, Any]] = []
                for r in rows:
                    raw: Dict[str, Any] = {}
                    if r.raw_data:
                        try:
                            raw = json.loads(r.raw_data)
                        except Exception:
                            raw = {}

                    output.append(
                        {
                            "id": r.id,
                            "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                            "source_ip": r.source_ip,
                            "destination_ip": r.destination_ip,
                            "source_port": r.source_port,
                            "destination_port": r.destination_port,
                            "attack_type": r.attack_type,
                            "detection_method": r.detection_method,
                            "severity": r.severity,
                            "confidence_score": r.confidence_score,
                            "description": r.description,
                            "alert_level": raw.get("alert_level", "MEDIUM"),
                            "route": raw.get("route", "soc_queue"),
                            "decision_state": raw.get("decision_state", "confirmed"),
                        }
                    )
                return output
        except Exception as exc:
            logger.error("Failed to query alerts: %s", exc)
            return []
