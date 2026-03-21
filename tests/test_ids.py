"""
Unit & Integration Tests for the IoT IDS
=========================================
Run with::

    python -m pytest tests/ -v
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _reset_db_singletons():
    """Reset the global DB engine/session between tests to avoid state leaks."""
    yield
    import backend.database.models as dbmod
    if dbmod._engine is not None:
        dbmod._engine.dispose()
    dbmod._engine = None
    dbmod._SessionLocal = None


@pytest.fixture
def tmp_db(tmp_path):
    """Provide a temporary SQLite database config."""
    from backend.config.settings import SystemConfig, DatabaseConfig
    from backend.database.models import init_db

    cfg = SystemConfig()
    cfg.database = DatabaseConfig(sqlite_path=tmp_path / "test.db")
    init_db(cfg)
    return cfg


# ======================================================================
# Config
# ======================================================================
class TestConfig:
    def test_load_config_returns_system_config(self):
        from backend.config.settings import load_config, SystemConfig
        cfg = load_config()
        assert isinstance(cfg, SystemConfig)

    def test_config_defaults(self):
        from backend.config.settings import load_config
        cfg = load_config()
        assert cfg.capture.interface == "eth0"
        assert cfg.ml.confidence_threshold == 0.6
        assert cfg.database.db_type == "sqlite"
        assert cfg.api.port == 8000

    def test_database_url_sqlite(self):
        from backend.config.settings import DatabaseConfig
        db = DatabaseConfig(db_type="sqlite")
        assert db.connection_url.startswith("sqlite:///")

    def test_database_url_postgresql(self):
        from backend.config.settings import DatabaseConfig
        db = DatabaseConfig(db_type="postgresql", pg_user="test", pg_password="pw", pg_database="db")
        assert "postgresql://test:pw@" in db.connection_url

    def test_env_override_interface(self, monkeypatch):
        from backend.config.settings import load_config
        monkeypatch.setenv("IDS_INTERFACE", "wlan0")
        cfg = load_config()
        assert cfg.capture.interface == "wlan0"
        assert cfg.snort.interface == "wlan0"

    def test_env_override_debug(self, monkeypatch):
        from backend.config.settings import load_config
        monkeypatch.setenv("IDS_DEBUG", "1")
        cfg = load_config()
        assert cfg.api.debug is True
        assert cfg.log.log_level == "DEBUG"


# ======================================================================
# Traffic Capture
# ======================================================================
class TestTrafficCapture:
    def test_packet_data_to_dict(self):
        from backend.traffic_capture.capture import PacketData
        pkt = PacketData(
            timestamp=1000.0,
            source_ip="192.168.1.1",
            destination_ip="10.0.0.1",
            source_port=12345,
            destination_port=80,
            protocol="TCP",
            length=100,
            flags="0x0002",
        )
        d = pkt.to_dict()
        assert d["source_ip"] == "192.168.1.1"
        assert d["protocol"] == "TCP"
        assert d["length"] == 100
        assert "payload" not in d  # payload excluded from dict
        assert "raw" not in d

    def test_simulated_capture_yields_packets(self):
        from backend.traffic_capture.capture import SimulatedCapture
        cap = SimulatedCapture(packet_rate=100, attack_type="syn_flood", total_packets=5)
        cap.start()
        packets = list(cap.packets())
        cap.stop()
        assert len(packets) == 5
        assert packets[0].protocol == "TCP"
        assert packets[0].flags == "0x0002"  # SYN flag

    def test_simulated_capture_normal(self):
        from backend.traffic_capture.capture import SimulatedCapture
        cap = SimulatedCapture(packet_rate=100, attack_type="normal", total_packets=3)
        cap.start()
        packets = list(cap.packets())
        cap.stop()
        assert len(packets) == 3
        assert all(p.destination_port == 443 for p in packets)

    def test_simulated_capture_ssh_brute(self):
        from backend.traffic_capture.capture import SimulatedCapture
        cap = SimulatedCapture(packet_rate=100, attack_type="ssh_brute", total_packets=3)
        cap.start()
        packets = list(cap.packets())
        cap.stop()
        assert len(packets) == 3
        assert all(p.destination_port == 22 for p in packets)

    def test_simulated_capture_is_running_state(self):
        from backend.traffic_capture.capture import SimulatedCapture
        cap = SimulatedCapture(packet_rate=100, total_packets=1)
        assert not cap.is_running
        cap.start()
        assert cap.is_running
        list(cap.packets())  # consume
        assert not cap.is_running


# ======================================================================
# Feature Extraction
# ======================================================================
class TestFeatureExtraction:
    def test_flow_record_basic(self):
        from backend.feature_engineering.extractor import FlowRecord
        from backend.traffic_capture.capture import PacketData

        key = ("192.168.1.1", "10.0.0.1", 12345, 80, "TCP")
        flow = FlowRecord(key=key)

        pkt1 = PacketData(
            timestamp=1000.0, source_ip="192.168.1.1", destination_ip="10.0.0.1",
            source_port=12345, destination_port=80, protocol="TCP", length=100, flags="0x0002",
        )
        pkt2 = PacketData(
            timestamp=1001.0, source_ip="192.168.1.1", destination_ip="10.0.0.1",
            source_port=12345, destination_port=80, protocol="TCP", length=200, flags="0x0010",
        )

        flow.update(pkt1, is_forward=True)
        flow.update(pkt2, is_forward=True)

        features = flow.to_feature_dict()
        assert features["total_fwd_packets"] == 2.0
        assert features["flow_duration"] > 0
        assert features["syn_flag_count"] >= 1
        assert features["ack_flag_count"] >= 1

    def test_flow_record_bidirectional(self):
        from backend.feature_engineering.extractor import FlowRecord
        from backend.traffic_capture.capture import PacketData

        key = ("10.0.0.1", "10.0.0.2", 1234, 80, "TCP")
        flow = FlowRecord(key=key)

        fwd = PacketData(
            timestamp=100.0, source_ip="10.0.0.1", destination_ip="10.0.0.2",
            source_port=1234, destination_port=80, protocol="TCP", length=100, flags="0x0002",
        )
        bwd = PacketData(
            timestamp=100.5, source_ip="10.0.0.2", destination_ip="10.0.0.1",
            source_port=80, destination_port=1234, protocol="TCP", length=200, flags="0x0010",
        )

        flow.update(fwd, is_forward=True)
        flow.update(bwd, is_forward=False)

        features = flow.to_feature_dict()
        assert features["total_fwd_packets"] == 1.0
        assert features["total_bwd_packets"] == 1.0
        assert features["total_length_bwd_packets"] == 200.0

    def test_feature_extractor_process(self):
        from backend.feature_engineering.extractor import FeatureExtractor
        from backend.traffic_capture.capture import PacketData

        extractor = FeatureExtractor(flow_timeout=2.0, activity_timeout=0.5)

        # Send packets that should expire the flow due to activity timeout
        pkt1 = PacketData(
            timestamp=1000.0, source_ip="10.0.0.1", destination_ip="10.0.0.2",
            source_port=1234, destination_port=80, protocol="TCP", length=100, flags="0x0002",
        )
        result = extractor.process_packet(pkt1)
        assert result is None  # Flow not yet expired

        # Packet far in the future → triggers expiry
        pkt2 = PacketData(
            timestamp=1010.0, source_ip="10.0.0.3", destination_ip="10.0.0.4",
            source_port=5678, destination_port=443, protocol="TCP", length=200, flags="0x0010",
        )
        result = extractor.process_packet(pkt2)
        # The first flow should have expired
        assert result is not None
        assert "flow_duration" in result

    def test_drain_pending(self):
        """Verify that drain_pending returns extra expired flows."""
        from backend.feature_engineering.extractor import FeatureExtractor
        from backend.traffic_capture.capture import PacketData

        extractor = FeatureExtractor(flow_timeout=1.0, activity_timeout=0.3)

        # Create two separate flows
        pkt_a = PacketData(
            timestamp=100.0, source_ip="1.1.1.1", destination_ip="2.2.2.2",
            source_port=100, destination_port=80, protocol="TCP", length=50, flags="",
        )
        pkt_b = PacketData(
            timestamp=100.1, source_ip="3.3.3.3", destination_ip="4.4.4.4",
            source_port=200, destination_port=443, protocol="TCP", length=60, flags="",
        )
        extractor.process_packet(pkt_a)
        extractor.process_packet(pkt_b)

        # Trigger expiry of both by sending a packet far in the future
        pkt_c = PacketData(
            timestamp=200.0, source_ip="5.5.5.5", destination_ip="6.6.6.6",
            source_port=300, destination_port=8080, protocol="TCP", length=70, flags="",
        )
        result = extractor.process_packet(pkt_c)
        pending = extractor.drain_pending()

        # Should have at least one from process_packet + extras from drain_pending
        total = (1 if result else 0) + len(pending)
        assert total >= 2

    def test_flush_returns_all_flows(self):
        from backend.feature_engineering.extractor import FeatureExtractor
        from backend.traffic_capture.capture import PacketData

        extractor = FeatureExtractor(flow_timeout=120.0, activity_timeout=60.0)
        pkt = PacketData(
            timestamp=time.time(), source_ip="1.2.3.4", destination_ip="5.6.7.8",
            source_port=100, destination_port=200, protocol="UDP", length=50, flags="",
        )
        extractor.process_packet(pkt)
        flushed = extractor.flush()
        assert len(flushed) == 1
        assert "flow_bytes_per_s" in flushed[0]

    def test_feature_hash_deterministic(self):
        from backend.feature_engineering.extractor import FlowRecord
        from backend.traffic_capture.capture import PacketData

        key = ("10.0.0.1", "10.0.0.2", 100, 80, "TCP")
        flow = FlowRecord(key=key)
        pkt = PacketData(
            timestamp=100.0, source_ip="10.0.0.1", destination_ip="10.0.0.2",
            source_port=100, destination_port=80, protocol="TCP", length=100, flags="",
        )
        flow.update(pkt, is_forward=True)
        h1 = flow.feature_hash()
        h2 = flow.feature_hash()
        assert h1 == h2
        assert len(h1) == 16


# ======================================================================
# ML Detector
# ======================================================================
class TestMLDetector:
    def test_detector_not_loaded(self):
        from backend.detection.ml_detector import MLDetector
        det = MLDetector(
            model_path="/nonexistent/model.pkl",
            scaler_path="/nonexistent/scaler.pkl",
        )
        det.load()  # should not crash
        assert not det.is_ready
        result = det.predict({"a": 1.0})
        assert result is None

    def test_predict_batch_not_loaded(self):
        from backend.detection.ml_detector import MLDetector
        det = MLDetector(
            model_path="/nonexistent/model.pkl",
            scaler_path="/nonexistent/scaler.pkl",
        )
        results = det.predict_batch([{"a": 1.0}, {"b": 2.0}])
        assert len(results) == 2
        assert all(r is None for r in results)

    def test_detection_result_to_dict(self):
        from backend.detection.ml_detector import DetectionResult
        dr = DetectionResult(
            label="DDoS", confidence=0.95, model_name="rf_model",
            feature_hash="abc123", is_attack=True,
        )
        d = dr.to_dict()
        assert d["label"] == "DDoS"
        assert d["is_attack"] is True
        assert d["confidence"] == 0.95


# ======================================================================
# Snort Detection
# ======================================================================
class TestSnortDetection:
    def test_parse_snort_alert(self):
        from backend.detection.snort_detector import parse_snort_alert
        line = (
            "[**] [1:1000001:1] IDS: Possible SYN Flood [**] "
            "[Classification: Attempted Denial of Service] [Priority: 2] "
            "{TCP} 192.168.1.100:45678 -> 10.0.0.1:80"
        )
        alert = parse_snort_alert(line)
        assert alert is not None
        assert alert.signature_name == "IDS: Possible SYN Flood"
        assert alert.source_ip == "192.168.1.100"
        assert alert.destination_port == 80
        assert alert.severity == "high"

    def test_parse_snort_alert_icmp(self):
        """ICMP alerts have no ports."""
        from backend.detection.snort_detector import parse_snort_alert
        line = (
            "[**] [1:1000002:1] IDS: Possible Ping of Death [**] "
            "[Classification: Attempted Denial of Service] [Priority: 1] "
            "{ICMP} 192.168.1.50 -> 10.0.0.1"
        )
        alert = parse_snort_alert(line)
        assert alert is not None
        assert alert.source_port == 0
        assert alert.destination_port == 0
        assert alert.severity == "critical"

    def test_parse_invalid_line(self):
        from backend.detection.snort_detector import parse_snort_alert
        assert parse_snort_alert("not a valid alert") is None

    def test_simulated_snort(self):
        from backend.detection.snort_detector import SimulatedSnort
        snort = SimulatedSnort(alert_rate=100)
        snort.start()
        alerts = []
        for alert in snort.alerts():
            alerts.append(alert)
            if len(alerts) >= 3:
                snort.stop()
                break
        assert len(alerts) >= 3
        assert alerts[0].signature_id

    def test_snort_alert_to_dict(self):
        from backend.detection.snort_detector import SnortAlert
        alert = SnortAlert(
            timestamp="2026-03-06T00:00:00Z",
            signature_id="1:1000001:1",
            signature_name="Test",
            classification="Test Class",
            priority=2,
            source_ip="1.2.3.4", source_port=1234,
            destination_ip="5.6.7.8", destination_port=80,
            protocol="TCP",
        )
        d = alert.to_dict()
        assert d["severity"] == "high"
        assert d["protocol"] == "TCP"

    def test_generate_rules(self, tmp_path):
        from backend.detection.snort_detector import generate_default_rules
        rules_file = generate_default_rules(tmp_path / "rules")
        assert rules_file.exists()
        content = rules_file.read_text()
        assert "SYN Flood" in content
        assert "SSH Brute Force" in content
        assert content.count("sid:") == 6  # 6 rules


# ======================================================================
# Alert Processing
# ======================================================================
class TestAlertProcessing:
    def test_severity_classification(self):
        from backend.alerting.processor import classify_severity
        assert classify_severity("DDoS", confidence=0.9) == "critical"
        assert classify_severity("PortScan") == "medium"
        assert classify_severity("Unknown", priority=1) == "critical"
        assert classify_severity("Unknown", priority=3) == "medium"
        assert classify_severity("Unknown", priority=4) == "low"

    def test_severity_upgrade_on_high_confidence(self):
        from backend.alerting.processor import classify_severity
        assert classify_severity("PortScan", confidence=0.96) == "high"
        assert classify_severity("SSH-Patator", confidence=0.995) == "critical"

    def test_alert_processor_ml(self, tmp_db):
        from backend.alerting.processor import AlertProcessor
        from backend.detection.ml_detector import DetectionResult

        proc = AlertProcessor(dedup_ttl=1.0)
        received = []
        proc.on_alert(lambda a: received.append(a))

        result = DetectionResult(
            label="DDoS", confidence=0.95, model_name="rf_model",
            is_attack=True,
        )
        alert = proc.process_ml_result(
            result, source_ip="192.168.1.1", destination_ip="10.0.0.1",
        )
        assert alert is not None
        assert alert["attack_type"] == "DDoS"
        assert alert["detection_method"] == "ml"
        assert len(received) == 1

    def test_alert_processor_snort(self, tmp_db):
        from backend.alerting.processor import AlertProcessor
        from backend.detection.snort_detector import SnortAlert

        proc = AlertProcessor(dedup_ttl=1.0)
        snort_alert = SnortAlert(
            timestamp="2026-03-06T00:00:00Z",
            signature_id="1:1000001:1",
            signature_name="SYN Flood",
            classification="Attempted DoS",
            priority=2,
            source_ip="10.0.0.100", source_port=12345,
            destination_ip="10.0.0.1", destination_port=80,
            protocol="TCP",
        )
        alert = proc.process_snort_alert(snort_alert)
        assert alert is not None
        assert alert["detection_method"] == "snort"
        assert alert["confidence_score"] == 1.0

    def test_dedup(self, tmp_db):
        from backend.alerting.processor import AlertProcessor
        from backend.detection.ml_detector import DetectionResult

        proc = AlertProcessor(dedup_ttl=60.0)
        result = DetectionResult(
            label="DDoS", confidence=0.9, model_name="rf",
            is_attack=True,
        )
        a1 = proc.process_ml_result(result, "1.1.1.1", "2.2.2.2")
        a2 = proc.process_ml_result(result, "1.1.1.1", "2.2.2.2")
        assert a1 is not None
        assert a2 is None  # deduped
        assert proc.stats["duplicates_skipped"] == 1

    def test_benign_not_stored(self, tmp_db):
        from backend.alerting.processor import AlertProcessor
        from backend.detection.ml_detector import DetectionResult

        proc = AlertProcessor(dedup_ttl=1.0, store_benign=False)
        result = DetectionResult(
            label="BENIGN", confidence=0.99, model_name="rf",
            is_attack=False,
        )
        alert = proc.process_ml_result(result, "1.1.1.1", "2.2.2.2")
        assert alert is None


# ======================================================================
# Notification
# ======================================================================
class TestNotification:
    def test_cli_notifier(self, capsys):
        from backend.notification.notifier import CLINotifier
        n = CLINotifier()
        n.notify({
            "severity": "high",
            "attack_type": "SYN Flood",
            "detection_method": "snort",
            "source_ip": "1.2.3.4",
            "source_port": 12345,
            "destination_ip": "5.6.7.8",
            "destination_port": 80,
            "confidence_score": 1.0,
            "timestamp": "2026-03-06T00:00:00Z",
            "description": "test",
        })
        captured = capsys.readouterr()
        assert "SYN Flood" in captured.out
        assert "HIGH" in captured.out

    def test_dashboard_notifier_buffer(self):
        from backend.notification.notifier import DashboardNotifier
        dn = DashboardNotifier()
        dn.notify({"attack_type": "Test"})
        dn.notify({"attack_type": "Test2"})
        pending = dn.get_pending()
        assert len(pending) == 2
        assert len(dn.get_pending()) == 0  # drained

    def test_dashboard_notifier_max_buffer(self):
        from backend.notification.notifier import DashboardNotifier
        dn = DashboardNotifier()
        dn._max_buffer = 5
        for i in range(10):
            dn.notify({"id": i})
        buf = dn.buffer
        assert len(buf) == 5
        assert buf[0]["id"] == 5  # oldest entries dropped

    def test_notification_manager_dispatch(self, capsys):
        from backend.config.settings import NotificationConfig
        from backend.notification.notifier import NotificationManager

        cfg = NotificationConfig(enable_cli=True, enable_dashboard=True, enable_email=False)
        mgr = NotificationManager(cfg)
        mgr.dispatch({
            "severity": "low",
            "attack_type": "Test",
            "detection_method": "ml",
            "source_ip": "1.1.1.1", "source_port": 0,
            "destination_ip": "2.2.2.2", "destination_port": 0,
            "confidence_score": 0.5,
            "timestamp": "2026-03-06T00:00:00Z",
            "description": "integration test",
        })
        captured = capsys.readouterr()
        assert "Test" in captured.out
        first_pending = mgr.dashboard.get_pending()
        assert len(first_pending) == 1
        assert first_pending[0]["attack_type"] == "Test"
        # Re-dispatch and check dashboard
        mgr.dispatch({"severity": "low", "attack_type": "Test2", "detection_method": "ml",
                       "source_ip": "1.1.1.1", "source_port": 0, "destination_ip": "2.2.2.2",
                       "destination_port": 0, "confidence_score": 0.5,
                       "timestamp": "", "description": ""})
        assert len(mgr.dashboard.get_pending()) == 1


# ======================================================================
# Logging
# ======================================================================
class TestLogging:
    def test_json_formatter(self):
        import logging
        from backend.logging_system.logger import JSONFormatter

        fmt = JSONFormatter()
        record = logging.LogRecord(
            name="test", level=logging.WARNING,
            pathname="", lineno=0, msg="test message",
            args=None, exc_info=None,
        )
        output = fmt.format(record)
        parsed = json.loads(output)
        assert parsed["level"] == "WARNING"
        assert parsed["message"] == "test message"
        assert "timestamp" in parsed

    def test_json_formatter_with_extra(self):
        import logging
        from backend.logging_system.logger import JSONFormatter

        fmt = JSONFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO,
            pathname="", lineno=0, msg="attack",
            args=None, exc_info=None,
        )
        record.source_ip = "1.2.3.4"
        record.attack_type = "DDoS"
        output = fmt.format(record)
        parsed = json.loads(output)
        assert parsed["source_ip"] == "1.2.3.4"
        assert parsed["attack_type"] == "DDoS"

    def test_setup_logging(self, tmp_path):
        from backend.logging_system.logger import setup_logging
        from backend.config.settings import LogConfig

        cfg = LogConfig(log_file=tmp_path / "test.log", log_level="DEBUG")
        log = setup_logging(cfg)
        log.info("Integration test log entry")
        assert (tmp_path / "test.log").exists()
        content = (tmp_path / "test.log").read_text()
        assert "Integration test log entry" in content


# ======================================================================
# Database
# ======================================================================
class TestDatabase:
    def test_init_db(self, tmp_path):
        from backend.config.settings import SystemConfig, DatabaseConfig
        from backend.database.models import init_db

        cfg = SystemConfig()
        cfg.database = DatabaseConfig(sqlite_path=tmp_path / "test.db")
        init_db(cfg)
        assert (tmp_path / "test.db").exists()

    def test_session_scope_commit(self, tmp_db):
        from backend.database.models import session_scope, Alert as AlertModel

        with session_scope() as session:
            session.add(AlertModel(
                source_ip="1.1.1.1", destination_ip="2.2.2.2",
                attack_type="Test", detection_method="ml",
                severity="low",
            ))

        with session_scope() as session:
            count = session.query(AlertModel).count()
            assert count == 1

    def test_session_scope_rollback(self, tmp_db):
        from backend.database.models import session_scope, Alert as AlertModel

        try:
            with session_scope() as session:
                session.add(AlertModel(
                    source_ip="1.1.1.1", destination_ip="2.2.2.2",
                    attack_type="Test", detection_method="ml",
                    severity="low",
                ))
                raise ValueError("Trigger rollback")
        except ValueError:
            pass

        with session_scope() as session:
            count = session.query(AlertModel).count()
            assert count == 0  # rolled back


# ======================================================================
# Feature Selection
# ======================================================================
class TestFeatureSelection:
    def test_remove_low_variance(self):
        import pandas as pd
        from ml_pipeline.feature_selection import remove_low_variance

        df = pd.DataFrame({
            "a": [1, 1, 1, 1],     # zero variance → dropped
            "b": [1, 2, 3, 4],     # high variance → kept
            "label": ["A", "B", "A", "B"],
        })
        result = remove_low_variance(df, threshold=0.01, exclude_cols=["label"])
        assert "a" not in result.columns
        assert "b" in result.columns
        assert "label" in result.columns

    def test_remove_correlated(self):
        import pandas as pd
        from ml_pipeline.feature_selection import remove_correlated

        df = pd.DataFrame({
            "a": [1, 2, 3, 4, 5],
            "b": [2, 4, 6, 8, 10],  # perfectly correlated with a
            "c": [5, 3, 1, 4, 2],   # uncorrelated
        })
        result = remove_correlated(df, threshold=0.95)
        assert result.shape[1] == 2  # one of a/b dropped


# ======================================================================
# Integration
# ======================================================================
class TestIntegration:
    def test_full_pipeline_simulated(self):
        """End-to-end test: simulated capture → feature extraction → alert."""
        from backend.traffic_capture.capture import SimulatedCapture
        from backend.feature_engineering.extractor import FeatureExtractor

        cap = SimulatedCapture(packet_rate=200, attack_type="syn_flood", total_packets=50)
        extractor = FeatureExtractor(flow_timeout=1.0, activity_timeout=0.3)

        cap.start()
        features_emitted = 0
        for pkt in cap.packets():
            result = extractor.process_packet(pkt)
            if result is not None:
                features_emitted += 1
                assert "flow_duration" in result
                assert "syn_flag_count" in result
            # Also drain pending
            for feat in extractor.drain_pending():
                features_emitted += 1

        # Flush remaining
        remaining = extractor.flush()
        features_emitted += len(remaining)

        assert features_emitted >= 1
        assert extractor.stats["packets_processed"] == 50
