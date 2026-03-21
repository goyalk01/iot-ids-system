"""
Snort Signature-Based Detection Module
=======================================
Manages a Snort process and consumes its alert output to produce
structured alerts that are merged with ML detection results.

Responsibilities
----------------
* Start / stop Snort in IDS mode
* Monitor the Snort ``alert`` file for new entries
* Parse Snort alert lines into structured ``SnortAlert`` objects
* Provide custom rule-file generation for common IoT attacks

Supported attack signatures (shipped with the project):
    - SYN Flood
    - Ping of Death
    - SSH Brute Force
    - Port Scan
"""

from __future__ import annotations

import logging
import os
import random
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger("ids.detection.snort")

_IFACE_PATTERN = re.compile(r"^[a-zA-Z0-9_.:-]+$")


# ---------------------------------------------------------------------------
# Snort alert data
# ---------------------------------------------------------------------------
@dataclass
class SnortAlert:
    """Parsed representation of a single Snort alert."""

    timestamp: str
    signature_id: str
    signature_name: str
    classification: str
    priority: int
    source_ip: str
    source_port: int
    destination_ip: str
    destination_port: int
    protocol: str
    raw_line: str = ""

    @property
    def severity(self) -> str:
        if self.priority <= 1:
            return "critical"
        elif self.priority == 2:
            return "high"
        elif self.priority == 3:
            return "medium"
        return "low"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "signature_id": self.signature_id,
            "signature_name": self.signature_name,
            "classification": self.classification,
            "priority": self.priority,
            "source_ip": self.source_ip,
            "source_port": self.source_port,
            "destination_ip": self.destination_ip,
            "destination_port": self.destination_port,
            "protocol": self.protocol,
            "severity": self.severity,
        }


# ---------------------------------------------------------------------------
# Snort rule generator
# ---------------------------------------------------------------------------
def generate_default_rules(rules_dir: Path) -> Path:
    """
    Write a set of common IoT attack rules to ``rules_dir/local.rules``.

    Returns the path to the generated rules file.
    """
    rules_dir.mkdir(parents=True, exist_ok=True)
    rules_file = rules_dir / "local.rules"

    rules = [
        # SYN Flood detection
        'alert tcp any any -> $HOME_NET any ('
        'msg:"IDS: Possible SYN Flood"; '
        'flags:S; threshold:type both, track by_src, count 100, seconds 10; '
        'classtype:attempted-dos; sid:1000001; rev:1;)',

        # Ping of Death
        'alert icmp any any -> $HOME_NET any ('
        'msg:"IDS: Possible Ping of Death"; '
        'dsize:>1000; '
        'classtype:attempted-dos; sid:1000002; rev:1;)',

        # SSH Brute Force
        'alert tcp any any -> $HOME_NET 22 ('
        'msg:"IDS: SSH Brute Force Attempt"; '
        'flags:S; threshold:type both, track by_src, count 5, seconds 60; '
        'classtype:attempted-admin; sid:1000003; rev:1;)',

        # Port Scan detection
        'alert tcp any any -> $HOME_NET any ('
        'msg:"IDS: Possible Port Scan"; '
        'flags:S; threshold:type both, track by_src, count 20, seconds 5; '
        'classtype:attempted-recon; sid:1000004; rev:1;)',

        # Large ICMP packet (potential exfiltration)
        'alert icmp any any -> $HOME_NET any ('
        'msg:"IDS: Large ICMP Packet"; '
        'dsize:>500; '
        'classtype:misc-activity; sid:1000005; rev:1;)',

        # HTTP flood
        'alert tcp any any -> $HOME_NET 80 ('
        'msg:"IDS: HTTP Flood Attempt"; '
        'flags:S; threshold:type both, track by_src, count 200, seconds 10; '
        'classtype:attempted-dos; sid:1000006; rev:1;)',
    ]

    with open(rules_file, "w", encoding="utf-8") as f:
        f.write("# Auto-generated IDS Snort rules\n")
        f.write("# ================================\n\n")
        for rule in rules:
            f.write(rule + "\n\n")

    logger.info("Generated %d Snort rules -> %s", len(rules), rules_file)
    return rules_file


# ---------------------------------------------------------------------------
# Snort alert parser
# ---------------------------------------------------------------------------
_ALERT_PATTERN = re.compile(
    r"\[(\d+:\d+:\d+)\]\s+(.+?)\s+\[Classification:\s*(.+?)\]\s+"
    r"\[Priority:\s*(\d+)\]\s+\{(\w+)\}\s+"
    r"(\d+\.\d+\.\d+\.\d+):?(\d*)\s*->\s*(\d+\.\d+\.\d+\.\d+):?(\d*)"
)


def parse_snort_alert(line: str) -> Optional[SnortAlert]:
    """
    Parse a single Snort fast-alert line.

    Expected format (Snort 2.x / 3.x fast output)::

        [**] [1:1000001:1] IDS: Possible SYN Flood [**]
        [Classification: Attempted Denial of Service] [Priority: 2]
        {TCP} 192.168.1.100:45678 -> 10.0.0.1:80
    """
    m = _ALERT_PATTERN.search(line)
    if not m:
        return None

    # Snort fast format may leave a trailing "[**]" marker in signature text.
    signature_name = m.group(2).strip()
    if signature_name.endswith("[**]"):
        signature_name = signature_name[:-4].strip()

    return SnortAlert(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        signature_id=m.group(1),
        signature_name=signature_name,
        classification=m.group(3).strip(),
        priority=int(m.group(4)),
        protocol=m.group(5),
        source_ip=m.group(6),
        source_port=int(m.group(7)) if m.group(7) else 0,
        destination_ip=m.group(8),
        destination_port=int(m.group(9)) if m.group(9) else 0,
        raw_line=line.strip(),
    )


# ---------------------------------------------------------------------------
# Snort Manager
# ---------------------------------------------------------------------------
class SnortManager:
    """
    Lifecycle manager for the Snort process.

    Starts Snort in IDS mode, tails the alert file, and yields parsed alerts.
    """

    def __init__(
        self,
        snort_binary: str = "snort",
        config_path: Optional[Path] = None,
        rules_dir: Optional[Path] = None,
        alert_file: Optional[Path] = None,
        log_dir: Optional[Path] = None,
        interface: str = "eth0",
    ) -> None:
        self.snort_binary = snort_binary
        self.config_path = config_path
        self.rules_dir = rules_dir
        self.alert_file = alert_file
        self.log_dir = log_dir
        self.interface = interface

        self._process: Optional[subprocess.Popen] = None
        self._running = False
        self._alert_queue: Queue[SnortAlert] = Queue(maxsize=5_000)
        self._tail_thread: Optional[threading.Thread] = None

    # ---- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Start Snort and begin tailing the alert file."""
        if not _IFACE_PATTERN.fullmatch(self.interface):
            logger.error("Invalid interface name for Snort: %s", self.interface)
            self._running = False
            return

        # Generate default rules if none exist
        if self.rules_dir:
            rules_file = self.rules_dir / "local.rules"
            if not rules_file.exists():
                generate_default_rules(self.rules_dir)

        # Build Snort command
        cmd = [self.snort_binary, "-i", self.interface, "-A", "fast"]
        if self.config_path and self.config_path.exists():
            cmd.extend(["-c", str(self.config_path)])
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-l", str(self.log_dir)])

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._running = True
            logger.info("Snort started: %s", " ".join(cmd))
        except FileNotFoundError:
            logger.warning(
                "Snort binary not found at '%s'. Signature detection disabled. "
                "Install Snort or set the correct path in config.",
                self.snort_binary,
            )
            self._running = False
            return
        except Exception as exc:
            logger.error("Failed to start Snort: %s", exc)
            self._running = False
            return

        # Tail alert file
        if self.alert_file:
            self._tail_thread = threading.Thread(
                target=self._tail_alerts, daemon=True
            )
            self._tail_thread.start()

    def stop(self) -> None:
        """Stop the Snort process."""
        self._running = False
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
        logger.info("Snort stopped.")

    # ---- alert tailing ----------------------------------------------------
    def _tail_alerts(self) -> None:
        """Continuously read new lines from the Snort alert file."""
        assert self.alert_file is not None

        # Wait for file to appear
        while self._running and not self.alert_file.exists():
            time.sleep(1)

        try:
            with open(self.alert_file, "r", encoding="utf-8", errors="replace") as f:
                # Seek to end
                f.seek(0, 2)
                while self._running:
                    line = f.readline()
                    if not line:
                        time.sleep(0.2)
                        continue
                    alert = parse_snort_alert(line)
                    if alert:
                        try:
                            self._alert_queue.put_nowait(alert)
                        except Exception as exc:
                            logger.debug("Dropping Snort alert because queue is full: %s", exc)
        except Exception as exc:
            logger.error("Alert tailing error: %s", exc)

    def alerts(self, timeout: float = 1.0) -> Generator[SnortAlert, None, None]:
        """Yield Snort alerts from the queue."""
        while self._running or not self._alert_queue.empty():
            try:
                yield self._alert_queue.get(timeout=timeout)
            except Empty:
                continue

    @property
    def is_running(self) -> bool:
        return self._running


# ---------------------------------------------------------------------------
# Simulated Snort (for dev / testing without Snort installed)
# ---------------------------------------------------------------------------
class SimulatedSnort:
    """Generate fake Snort-like alerts for development environments."""

    _SAMPLE_SIGS = [
        ("1:1000001:1", "SYN Flood", "Attempted Denial of Service", 2),
        ("1:1000002:1", "Ping of Death", "Attempted Denial of Service", 1),
        ("1:1000003:1", "SSH Brute Force", "Attempted Admin", 2),
        ("1:1000004:1", "Port Scan", "Attempted Recon", 3),
    ]

    def __init__(self, alert_rate: float = 0.5) -> None:
        self.alert_rate = alert_rate
        self._running = False

    def start(self) -> None:
        self._running = True
        logger.info("Simulated Snort started (rate=%.1f alerts/s)", self.alert_rate)

    def stop(self) -> None:
        self._running = False
        logger.info("Simulated Snort stopped.")

    def alerts(self, timeout: float = 1.0) -> Generator[SnortAlert, None, None]:
        while self._running:
            sig = random.choice(self._SAMPLE_SIGS)
            yield SnortAlert(
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                signature_id=sig[0],
                signature_name=sig[1],
                classification=sig[2],
                priority=sig[3],
                source_ip=f"192.168.1.{random.randint(2, 254)}",
                source_port=random.randint(1024, 65535),
                destination_ip=f"10.0.0.{random.randint(1, 10)}",
                destination_port=random.choice([22, 80, 443, 8080]),
                protocol=random.choice(["TCP", "UDP", "ICMP"]),
            )
            time.sleep(1.0 / self.alert_rate)

    @property
    def is_running(self) -> bool:
        return self._running
