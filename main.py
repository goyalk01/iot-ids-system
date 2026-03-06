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
import signal
import sys
import threading
import time
from pathlib import Path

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
from backend.feature_engineering.extractor import FeatureExtractor, FeatureScaler
from backend.detection.ml_detector import MLDetector, DetectionResult
from backend.detection.snort_detector import SnortManager, SimulatedSnort
from backend.alerting.processor import AlertProcessor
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
        self.ml_detector: MLDetector | None = None
        self.snort: SnortManager | SimulatedSnort | None = None
        self.alert_processor: AlertProcessor | None = None
        self.notifier: NotificationManager | None = None
        self._api_thread: threading.Thread | None = None

    # ---- setup ------------------------------------------------------------
    def setup(self) -> None:
        """Initialise every sub-system."""
        logger.info("=" * 60)
        logger.info("  IoT Intrusion Detection System v1.0.0")
        logger.info("=" * 60)

        # Database
        logger.info("[1/6] Initialising database …")
        init_db(self.config)

        # Traffic capture
        logger.info("[2/6] Setting up traffic capture …")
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
        logger.info("[3/6] Setting up feature extractor …")
        self.feature_extractor = FeatureExtractor(
            flow_timeout=self.config.features.flow_timeout,
            activity_timeout=self.config.features.activity_timeout,
        )

        # ML detector
        logger.info("[4/6] Loading ML model …")
        model_path = Path(self.args.model) if self.args.model else self.config.ml.model_path
        scaler_path = (
            Path(self.args.scaler) if getattr(self.args, "scaler", None)
            else self.config.ml.scaler_path
        )
        le_path = self.config.ml.label_encoder_path

        self.ml_detector = MLDetector(
            model_path=model_path,
            scaler_path=scaler_path,
            label_encoder_path=le_path,
            confidence_threshold=self.config.ml.confidence_threshold,
        )
        self.ml_detector.load()

        # Snort / signature detection
        logger.info("[5/6] Setting up signature detection …")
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
        logger.info("[6/6] Setting up alerting & notification …")
        self.alert_processor = AlertProcessor(dedup_ttl=30.0)
        self.notifier = NotificationManager(self.config.notification)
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
        )

        app = create_app()

        def _run_uvicorn():
            import uvicorn
            uvicorn.run(
                app,
                host=self.config.api.host,
                port=self.config.api.port,
                log_level="warning",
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
        logger.info("Entering main detection loop (Ctrl+C to stop) …")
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
        logger.info("Shutting down IDS …")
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
    if args.port:
        config.api.port = args.port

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
