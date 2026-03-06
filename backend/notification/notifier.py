"""
Notification System
===================
Delivers IDS alerts through multiple channels:

* **CLI** – coloured terminal output (always-on)
* **Dashboard** – pushes to FastAPI WebSocket (if running)
* **Email** – SMTP alert delivery (optional)
"""

from __future__ import annotations

import json
import logging
import smtplib
import threading
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, List, Optional

from backend.config.settings import NotificationConfig

logger = logging.getLogger("ids.notification")


# ---------------------------------------------------------------------------
# ANSI colour helpers for CLI
# ---------------------------------------------------------------------------
class _Colour:
    RED = "\033[91m"
    YELLOW = "\033[93m"
    GREEN = "\033[92m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

_SEVERITY_COLOURS = {
    "critical": _Colour.RED + _Colour.BOLD,
    "high": _Colour.RED,
    "medium": _Colour.YELLOW,
    "low": _Colour.GREEN,
}


def _severity_colour(severity: str) -> str:
    return _SEVERITY_COLOURS.get(severity.lower(), _Colour.CYAN)


# ---------------------------------------------------------------------------
# CLI Notifier
# ---------------------------------------------------------------------------
class CLINotifier:
    """Print formatted alerts to the terminal."""

    def notify(self, alert: Dict[str, Any]) -> None:
        sev = alert.get("severity", "medium")
        colour = _severity_colour(sev)
        reset = _Colour.RESET

        print(
            f"\n{colour}{'=' * 60}{reset}\n"
            f"{colour}[!] ALERT  –  {alert.get('attack_type', 'UNKNOWN')}{reset}\n"
            f"    Severity    : {colour}{sev.upper()}{reset}\n"
            f"    Method      : {alert.get('detection_method', '?')}\n"
            f"    Source      : {alert.get('source_ip', '?')}:{alert.get('source_port', '?')}\n"
            f"    Destination : {alert.get('destination_ip', '?')}:{alert.get('destination_port', '?')}\n"
            f"    Confidence  : {alert.get('confidence_score', 0):.2%}\n"
            f"    Time        : {alert.get('timestamp', '')}\n"
            f"    Details     : {alert.get('description', '')}\n"
            f"{colour}{'=' * 60}{reset}"
        )


# ---------------------------------------------------------------------------
# Dashboard (WebSocket) Notifier
# ---------------------------------------------------------------------------
class DashboardNotifier:
    """Forward alerts to connected WebSocket clients via a shared list."""

    def __init__(self) -> None:
        # In-memory buffer that the FastAPI WS endpoint reads
        self._buffer: List[Dict[str, Any]] = []
        self._max_buffer = 500
        self._lock = threading.Lock()

    def notify(self, alert: Dict[str, Any]) -> None:
        with self._lock:
            self._buffer.append(alert)
            if len(self._buffer) > self._max_buffer:
                self._buffer = self._buffer[-self._max_buffer:]

    def get_pending(self) -> List[Dict[str, Any]]:
        """Drain and return buffered alerts."""
        with self._lock:
            pending = list(self._buffer)
            self._buffer.clear()
        return pending

    @property
    def buffer(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._buffer)


# ---------------------------------------------------------------------------
# Email Notifier
# ---------------------------------------------------------------------------
class EmailNotifier:
    """Send alerts via SMTP email."""

    def __init__(self, config: NotificationConfig) -> None:
        self.host = config.smtp_host
        self.port = config.smtp_port
        self.user = config.smtp_user
        self.password = config.smtp_password
        self.recipients = config.alert_recipients

    def notify(self, alert: Dict[str, Any]) -> None:
        if not self.host or not self.recipients:
            return
        try:
            subject = (
                f"[IDS ALERT] {alert.get('severity', 'MEDIUM').upper()} – "
                f"{alert.get('attack_type', 'Unknown')}"
            )
            body = json.dumps(alert, indent=2, default=str)

            msg = MIMEMultipart()
            msg["From"] = self.user
            msg["To"] = ", ".join(self.recipients)
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(self.host, self.port) as server:
                server.starttls()
                server.login(self.user, self.password)
                server.send_message(msg)

            logger.info("Email alert sent to %s", self.recipients)
        except Exception as exc:
            logger.error("Email notification failed: %s", exc)


# ---------------------------------------------------------------------------
# Notification Manager (facade)
# ---------------------------------------------------------------------------
class NotificationManager:
    """
    Orchestrates all notification channels.

    Register this instance as the callback on ``AlertProcessor``::

        notifier = NotificationManager(config)
        alert_processor.on_alert(notifier.dispatch)
    """

    def __init__(self, config: Optional[NotificationConfig] = None) -> None:
        if config is None:
            from backend.config.settings import load_config
            config = load_config().notification

        self.cli = CLINotifier() if config.enable_cli else None
        self.dashboard = DashboardNotifier() if config.enable_dashboard else None
        self.email = EmailNotifier(config) if config.enable_email else None

    def dispatch(self, alert: Dict[str, Any]) -> None:
        """Send an alert through all active channels."""
        if self.cli:
            self.cli.notify(alert)
        if self.dashboard:
            self.dashboard.notify(alert)
        if self.email:
            self.email.notify(alert)
