#!/usr/bin/env python3
"""
IoT Intrusion Detection System – Main Entry Point
===================================================
Orchestrates all sub-systems:

    Traffic Capture → Feature Extraction → Detection Engine
                                              ├── ML Anomaly
                                              └── Snort Signature
                                           ↓
                                      Alert Processor
                                           ↓
                                   Notification System

Usage::

    # Real-time monitoring (requires root / admin for raw capture)
    python main.py --interface eth0

    # Simulated mode (no root needed – for development)
    python main.py --simulate --attack syn_flood

    # With API server
    python main.py --simulate --api

    # Custom model path
    python main.py --simulate --model ml_pipeline/models/rf_model.pkl
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Resolve project root so imports work when run as a script
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config.settings import load_config, SystemConfig
from backend.logging_system.logger import setup_logging, get_logger
from backend.database.models import init_db
from backend.traffic_capture.capture import (
    PacketData,
    PySharkCapture,
    SimulatedCapture,
)
from backend.feature_engineering.extractor import FeatureExtractor
from backend.detection.ml_detector import MLDetector, DetectionResult
from backend.detection.two_stage_detector import TwoStageMLDetector, TwoStagePaths
from backend.detection.snort_detector import SnortManager, SimulatedSnort
from backend.alerting.processor import AlertProcessor
from backend.monitoring.drift_monitor import DriftMonitor
from backend.notification.notifier import NotificationManager

logger = get_logger("main")


# ---------------------------------------------------------------------------
# IDS Engine
# ---------------------------------------------------------------------------
class IDSEngine:
    """
    Central orchestrator that wires every module together and runs
    the main detection loop.
    """

    def __init__(self, config: SystemConfig, args: argparse.Namespace) -> None:
        self.config = config
        self.args = args
        self._running = False

        # Sub-systems (initialised in .setup())
        self.capture = None
        self.feature_extractor: FeatureExtractor | None = None
        self.ml_detector: Any = None
        self.snort: SnortManager | SimulatedSnort | None = None
        self.alert_processor: AlertProcessor | None = None
        self.notifier: NotificationManager | None = None
        self.drift_monitor: DriftMonitor | None = None
        self._api_thread: threading.Thread | None = None
        self._last_drift_check_ts: float = 0.0

    # ---- setup ------------------------------------------------------------
    def setup(self) -> None:
        """Initialise every sub-system."""
        logger.info("=" * 60)
        logger.info("  IoT Intrusion Detection System v1.0.0")
        logger.info("=" * 60)

        # Database
        logger.info("[1/6] Initialising database...")
        init_db(self.config)

        # Traffic capture
        logger.info("[2/6] Setting up traffic capture...")
        if self.args.simulate:
            attack = getattr(self.args, "attack", "normal") or "normal"
            rate = getattr(self.args, "rate", 10.0) or 10.0
            self.capture = SimulatedCapture(
                packet_rate=rate,
                attack_type=attack,
                total_packets=getattr(self.args, "count", 0) or 0,
            )
        else:
            iface = self.args.interface or self.config.capture.interface
            self.capture = PySharkCapture(
                interface=iface,
                bpf_filter=self.config.capture.bpf_filter,
            )

        # Feature extraction
        logger.info("[3/6] Setting up feature extractor...")
        self.feature_extractor = FeatureExtractor(
            flow_timeout=self.config.features.flow_timeout,
            activity_timeout=self.config.features.activity_timeout,
        )

        # ML detector
        logger.info("[4/6] Loading ML model...")
        model_path = Path(self.args.model) if self.args.model else self.config.ml.model_path
        scaler_path = (
            Path(self.args.scaler) if getattr(self.args, "scaler", None)
            else self.config.ml.scaler_path
        )
        le_path = self.config.ml.label_encoder_path
        if self.args.model:
            decision_policy_path = model_path.with_name("decision_policy.json")
            model_hash_path = model_path.with_suffix(model_path.suffix + ".sha256")
        else:
            decision_policy_path = self.config.ml.decision_policy_path
            model_hash_path = self.config.ml.model_hash_path

        if self.config.ml.enable_two_stage:
            two_stage_paths = TwoStagePaths(
                stage1_model=self.config.ml.stage1_model_path,
                stage1_scaler=self.config.ml.stage1_scaler_path,
                stage1_label_encoder=self.config.ml.stage1_label_encoder_path,
                stage1_policy=self.config.ml.stage1_decision_policy_path,
                stage1_hash=self.config.ml.stage1_model_hash_path,
                stage2_model=model_path,
                stage2_scaler=scaler_path,
                stage2_label_encoder=le_path,
                stage2_policy=decision_policy_path,
                stage2_hash=model_hash_path,
            )
            self.ml_detector = TwoStageMLDetector(
                paths=two_stage_paths,
                confidence_threshold=self.config.ml.confidence_threshold,
                enforce_model_integrity=self.config.ml.enforce_model_integrity,
                strict_feature_schema=self.config.ml.strict_feature_schema,
                stage1_attack_labels=set(self.config.ml.stage1_attack_labels),
            )
        else:
            self.ml_detector = MLDetector(
                model_path=model_path,
                scaler_path=scaler_path,
                label_encoder_path=le_path,
                decision_policy_path=decision_policy_path,
                model_hash_path=model_hash_path,
                enforce_model_integrity=self.config.ml.enforce_model_integrity,
                confidence_threshold=self.config.ml.confidence_threshold,
                strict_feature_schema=self.config.ml.strict_feature_schema,
            )
        self.ml_detector.load()

        if not self.ml_detector.is_ready:
            load_error = getattr(self.ml_detector, "_load_error", None)
            if load_error:
                logger.critical(
                    "ML detector unavailable (%s); running with signature detector only.",
                    load_error,
                )
            else:
                logger.warning("ML detector is not ready; running with signature detector only.")
            if getattr(self.args, "require_ml_detector", False):
                raise RuntimeError("ML detector is required but failed to load")

        # Snort / signature detection
        logger.info("[5/6] Setting up signature detection...")
        if self.args.simulate or not self.config.snort.enabled:
            self.snort = SimulatedSnort(alert_rate=0.3)
        else:
            self.snort = SnortManager(
                snort_binary=self.config.snort.snort_binary,
                config_path=self.config.snort.config_path,
                rules_dir=self.config.snort.rules_dir,
                alert_file=self.config.snort.alert_file,
                log_dir=self.config.snort.log_dir,
                interface=self.args.interface or self.config.snort.interface,
            )

        # Alert processor + notification
        logger.info("[6/6] Setting up alerting & notification...")
        self.alert_processor = AlertProcessor(dedup_ttl=30.0)
        self.notifier = NotificationManager(self.config.notification)
        self.drift_monitor = DriftMonitor()
        self.alert_processor.on_alert(self.notifier.dispatch)

        # Optional API
        if self.args.api:
            self._start_api()

        logger.info("Setup complete. System ready.")
        logger.info("=" * 60)

    # ---- API server -------------------------------------------------------
    def _start_api(self) -> None:
        """Start the FastAPI server in a background thread."""
        from backend.api.routes import create_app, set_components

        set_components(
            alert_processor=self.alert_processor,
            feature_extractor=self.feature_extractor,
            ml_detector=self.ml_detector,
            capture=self.capture,
            dashboard_notifier=(
                self.notifier.dashboard if self.notifier else None
            ),
            drift_monitor=self.drift_monitor,
        )

        app = create_app()

        def _run_uvicorn():
            import uvicorn
            ssl_kwargs = {}
            if self.config.api.ssl_certfile and self.config.api.ssl_keyfile:
                ssl_kwargs["ssl_certfile"] = self.config.api.ssl_certfile
                ssl_kwargs["ssl_keyfile"] = self.config.api.ssl_keyfile
            uvicorn.run(
                app,
                host=self.config.api.host,
                port=self.config.api.port,
                log_level="warning",
                **ssl_kwargs,
            )

        self._api_thread = threading.Thread(target=_run_uvicorn, daemon=True)
        self._api_thread.start()
        logger.info(
            "API server started at http://%s:%d",
            self.config.api.host, self.config.api.port,
        )

    # ---- main loop --------------------------------------------------------
    def run(self) -> None:
        """Start all sub-systems and enter the main detection loop."""
        self._running = True

        # Start capture
        self.capture.start()

        # Start Snort in a background thread
        snort_thread = None
        if self.snort:
            self.snort.start()
            snort_thread = threading.Thread(
                target=self._snort_loop, daemon=True
            )
            snort_thread.start()

        # Main packet processing loop
        logger.info("Entering main detection loop (Ctrl+C to stop)...")
        try:
            for pkt in self.capture.packets():
                if not self._running:
                    break
                self._process_packet(pkt)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def _process_packet(self, pkt: PacketData) -> None:
        """Process a single captured packet through the pipeline."""
        # Feature extraction
        features = self.feature_extractor.process_packet(pkt)

        # Collect all expired flows (primary + any queued extras)
        feature_list = []
        if features is not None:
            feature_list.append(features)
        feature_list.extend(self.feature_extractor.drain_pending())

        for feat in feature_list:
            # ML detection
            if self.ml_detector and self.ml_detector.is_ready:
                result = self.ml_detector.predict(feat)
                if result and self.drift_monitor:
                    self.drift_monitor.record_prediction(
                        label=result.label,
                        confidence=result.confidence,
                        is_unknown=result.is_uncertain,
                        is_attack=result.is_attack,
                    )

                    now = time.time()
                    if now - self._last_drift_check_ts >= 30.0:
                        self._last_drift_check_ts = now
                        metrics = self.drift_monitor.get_metrics()
                        alerts = metrics.get("drift_alerts", [])
                        if alerts and self.notifier:
                            drift_alert = {
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                                "source_ip": "0.0.0.0",
                                "destination_ip": "0.0.0.0",
                                "source_port": 0,
                                "destination_port": 0,
                                "attack_type": "MODEL_DRIFT",
                                "detection_method": "monitoring",
                                "severity": "medium",
                                "confidence_score": 1.0,
                                "description": "; ".join(alerts),
                                "alert_level": "MEDIUM",
                                "route": "soc_queue",
                                "decision_state": "monitoring",
                            }
                            self.notifier.dispatch(drift_alert)

                if result and result.is_attack:
                    self.alert_processor.process_ml_result(
                        result,
                        source_ip=pkt.source_ip,
                        destination_ip=pkt.destination_ip,
                        source_port=pkt.source_port,
                        destination_port=pkt.destination_port,
                    )

    def _snort_loop(self) -> None:
        """Consume Snort alerts in a background thread."""
        if self.snort is None:
            return
        for alert in self.snort.alerts():
            if not self._running:
                break
            self.alert_processor.process_snort_alert(alert)

    # ---- shutdown ---------------------------------------------------------
    def shutdown(self) -> None:
        """Gracefully stop all sub-systems."""
        logger.info("Shutting down IDS...")
        self._running = False

        if self.capture:
            self.capture.stop()
        if self.snort:
            self.snort.stop()

        # Flush remaining flows
        if self.feature_extractor:
            remaining = self.feature_extractor.flush()
            logger.info("Flushed %d remaining flows", len(remaining))

        if self.alert_processor:
            try:
                self.alert_processor.shutdown()
            except Exception as exc:
                logger.warning("Alert processor shutdown raised an exception: %s", exc)
            stats = self.alert_processor.stats
            logger.info("Alert stats: %s", stats)

        logger.info("IDS shutdown complete.")


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IoT Intrusion Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --interface eth0
  python main.py --simulate --attack syn_flood
  python main.py --simulate --api
  python main.py --simulate --attack ssh_brute --rate 20
        """,
    )

    # Capture
    parser.add_argument(
        "-i", "--interface", type=str, default=None,
        help="Network interface to capture on (default: from config)",
    )
    parser.add_argument(
        "--simulate", action="store_true",
        help="Use simulated traffic (no root required)",
    )
    parser.add_argument(
        "--attack", type=str, default="normal",
        choices=["normal", "syn_flood", "ping_flood", "ssh_brute"],
        help="Attack type for simulated traffic",
    )
    parser.add_argument(
        "--rate", type=float, default=10.0,
        help="Packets per second for simulated traffic",
    )
    parser.add_argument(
        "--count", type=int, default=0,
        help="Total packets to capture (0 = infinite)",
    )

    # ML
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained ML model (.pkl)",
    )
    parser.add_argument(
        "--scaler", type=str, default=None,
        help="Path to fitted scaler (.pkl)",
    )
    parser.add_argument(
        "--require-ml-detector", action="store_true",
        help="Fail startup if ML detector cannot be loaded",
    )

    # API
    parser.add_argument(
        "--api", action="store_true",
        help="Start the FastAPI REST server",
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="API server port",
    )

    # Misc
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug logging",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Config
    config = load_config()
    if args.debug:
        config.log.log_level = "DEBUG"
        config.api.debug = True
    if args.port != 8000:  # Only override if user explicitly set a different port
        config.api.port = args.port

    random.seed(config.ml.random_state)
    os.environ.setdefault("PYTHONHASHSEED", str(config.ml.random_state))
    try:
        import numpy as np

        np.random.seed(config.ml.random_state)
    except Exception as exc:
        logger.warning("Failed to set NumPy random seed: %s", exc)

    # Logging
    setup_logging(config.log)

    # Engine
    engine = IDSEngine(config, args)

    # Graceful shutdown on SIGINT / SIGTERM
    def _signal_handler(sig, frame):
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)

    engine.setup()
    engine.run()


if __name__ == "__main__":
    main()
