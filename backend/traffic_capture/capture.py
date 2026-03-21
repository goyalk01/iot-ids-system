"""
Traffic Capture Module
======================
Captures live network packets using PyShark (tshark) or ``tcpdump`` and
converts them into structured Python dictionaries that downstream modules
(feature extraction, detection engine) can consume.

Responsibilities
----------------
* Start / stop packet capture on a given interface
* Apply BPF filter expressions
* Yield structured packet dicts via an async generator (or synchronous queue)
* Optionally persist raw pcap files for replay / forensics
"""

from __future__ import annotations

import datetime
import logging
import random
import re
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Callable, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)

_IFACE_PATTERN = re.compile(r"^[a-zA-Z0-9_.:-]+$")


# ---------------------------------------------------------------------------
# Packet data structure
# ---------------------------------------------------------------------------
@dataclass
class PacketData:
    """Lightweight representation of a captured packet."""

    timestamp: float
    source_ip: str
    destination_ip: str
    source_port: int
    destination_port: int
    protocol: str
    length: int
    flags: str = ""
    payload: bytes = b""
    raw: Optional[Any] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "source_ip": self.source_ip,
            "destination_ip": self.destination_ip,
            "source_port": self.source_port,
            "destination_port": self.destination_port,
            "protocol": self.protocol,
            "length": self.length,
            "flags": self.flags,
        }


# ---------------------------------------------------------------------------
# PyShark-based capture
# ---------------------------------------------------------------------------
class PySharkCapture:
    """Capture packets with PyShark (wraps tshark)."""

    def __init__(
        self,
        interface: str = "eth0",
        bpf_filter: str = "",
        packet_count: int = 0,
        timeout: int = 0,
    ) -> None:
        self.interface = interface
        self.bpf_filter = bpf_filter
        self.packet_count = packet_count
        self.timeout = timeout
        self._capture = None
        self._running = False
        self._packet_queue: Queue[PacketData] = Queue(maxsize=10_000)

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _parse_packet(pkt) -> Optional[PacketData]:
        """Convert a PyShark packet into a PacketData instance."""
        try:
            ts = float(pkt.sniff_timestamp)
            protocol = pkt.highest_layer

            src_ip = dst_ip = "0.0.0.0"
            src_port = dst_port = 0

            if hasattr(pkt, "ip"):
                src_ip = pkt.ip.src
                dst_ip = pkt.ip.dst
            elif hasattr(pkt, "ipv6"):
                src_ip = pkt.ipv6.src
                dst_ip = pkt.ipv6.dst

            if hasattr(pkt, "tcp"):
                src_port = int(pkt.tcp.srcport)
                dst_port = int(pkt.tcp.dstport)
                flags = str(getattr(pkt.tcp, "flags", ""))
            elif hasattr(pkt, "udp"):
                src_port = int(pkt.udp.srcport)
                dst_port = int(pkt.udp.dstport)
                flags = ""
            else:
                flags = ""

            length = int(pkt.length)

            return PacketData(
                timestamp=ts,
                source_ip=src_ip,
                destination_ip=dst_ip,
                source_port=src_port,
                destination_port=dst_port,
                protocol=protocol,
                length=length,
                flags=flags,
                raw=pkt,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Packet parse error: %s", exc)
            return None

    # ---- public API -------------------------------------------------------
    def start(self) -> None:
        """Begin capturing packets in a background thread."""
        if not _IFACE_PATTERN.fullmatch(self.interface):
            raise ValueError(f"Invalid interface name: {self.interface}")
        try:
            import pyshark
        except ImportError:
            logger.error(
                "PyShark is not installed. Install it with: pip install pyshark"
            )
            raise

        capture_kwargs: Dict[str, Any] = {"interface": self.interface}
        if self.bpf_filter:
            capture_kwargs["bpf_filter"] = self.bpf_filter

        self._capture = pyshark.LiveCapture(**capture_kwargs)
        self._running = True

        def _capture_loop() -> None:
            try:
                for pkt in self._capture.sniff_continuously(
                    packet_count=self.packet_count or None
                ):
                    if not self._running:
                        break
                    parsed = self._parse_packet(pkt)
                    if parsed:
                        try:
                            self._packet_queue.put_nowait(parsed)
                        except Exception as exc:
                            logger.debug("Dropping captured packet because queue is full: %s", exc)
            except Exception as exc:
                logger.error("Capture loop error: %s", exc)
            finally:
                self._running = False

        thread = threading.Thread(target=_capture_loop, daemon=True)
        thread.start()
        logger.info(
            "PyShark capture started on interface=%s filter='%s'",
            self.interface,
            self.bpf_filter,
        )

    def stop(self) -> None:
        """Stop the capture."""
        self._running = False
        if self._capture:
            try:
                self._capture.close()
            except Exception as exc:
                logger.debug("Failed to close PyShark capture cleanly: %s", exc)
        logger.info("PyShark capture stopped.")

    def packets(self, timeout: float = 1.0) -> Generator[PacketData, None, None]:
        """Yield packets from the internal queue."""
        while self._running or not self._packet_queue.empty():
            try:
                yield self._packet_queue.get(timeout=timeout)
            except Empty:
                continue

    @property
    def is_running(self) -> bool:
        return self._running


# ---------------------------------------------------------------------------
# tcpdump-based capture (lightweight fallback)
# ---------------------------------------------------------------------------
class TcpdumpCapture:
    """Lightweight capture using ``tcpdump`` subprocess (no PyShark needed)."""

    def __init__(
        self,
        interface: str = "eth0",
        bpf_filter: str = "",
        pcap_output: Optional[Path] = None,
    ) -> None:
        self.interface = interface
        self.bpf_filter = bpf_filter
        self.pcap_output = pcap_output
        self._process: Optional[subprocess.Popen] = None
        self._running = False
        self._packet_queue: Queue[Dict[str, Any]] = Queue(maxsize=10_000)

    def start(self) -> None:
        """Start tcpdump as a subprocess."""
        if not _IFACE_PATTERN.fullmatch(self.interface):
            raise ValueError(f"Invalid interface name: {self.interface}")

        cmd = [
            "tcpdump",
            "-i", self.interface,
            "-l",  # line-buffered
            "-n",  # no DNS resolution
            "-tt",  # Unix timestamp
        ]
        if self.bpf_filter:
            cmd.extend(shlex.split(self.bpf_filter))
        if self.pcap_output:
            cmd.extend(["-w", str(self.pcap_output)])

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._running = True

        def _read_loop() -> None:
            assert self._process and self._process.stdout
            for line in self._process.stdout:
                if not self._running:
                    break
                parsed = self._parse_tcpdump_line(line.strip())
                if parsed:
                    try:
                        self._packet_queue.put_nowait(parsed)
                    except Exception as exc:
                        logger.debug("Dropping tcpdump packet because queue is full: %s", exc)
            self._running = False

        threading.Thread(target=_read_loop, daemon=True).start()
        logger.info("tcpdump capture started on %s", self.interface)

    def stop(self) -> None:
        self._running = False
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        logger.info("tcpdump capture stopped.")

    @staticmethod
    def _parse_tcpdump_line(line: str) -> Optional[Dict[str, Any]]:
        """Best-effort parse of a tcpdump text line."""
        try:
            parts = line.split()
            if len(parts) < 5:
                return None
            timestamp = float(parts[0])
            proto_hint = parts[1] if len(parts) > 1 else "UNKNOWN"
            return {
                "timestamp": timestamp,
                "raw_line": line,
                "protocol_hint": proto_hint,
            }
        except (ValueError, IndexError):
            return None

    def packets(self, timeout: float = 1.0) -> Generator[Dict[str, Any], None, None]:
        while self._running or not self._packet_queue.empty():
            try:
                yield self._packet_queue.get(timeout=timeout)
            except Empty:
                continue

    @property
    def is_running(self) -> bool:
        return self._running


# ---------------------------------------------------------------------------
# Simulated capture (for development / testing without live network)
# ---------------------------------------------------------------------------
class SimulatedCapture:
    """Generate synthetic packet data for development and testing."""

    _ATTACK_PROFILES = {
        "syn_flood": {
            "protocol": "TCP",
            "flags": "0x0002",  # SYN only
            "dst_port": 80,
            "length_range": (40, 60),
        },
        "ping_flood": {
            "protocol": "ICMP",
            "flags": "",
            "dst_port": 0,
            "length_range": (64, 1500),
        },
        "ssh_brute": {
            "protocol": "TCP",
            "flags": "0x0018",  # PSH+ACK
            "dst_port": 22,
            "length_range": (100, 300),
        },
        "normal": {
            "protocol": "TCP",
            "flags": "0x0018",
            "dst_port": 443,
            "length_range": (60, 1400),
        },
    }

    def __init__(
        self,
        packet_rate: float = 10.0,
        attack_type: str = "normal",
        total_packets: int = 0,
    ) -> None:
        self.packet_rate = packet_rate
        self.attack_type = attack_type
        self.total_packets = total_packets
        self._running = False

    def start(self) -> None:
        self._running = True
        logger.info(
            "Simulated capture started (rate=%.1f pps, type=%s)",
            self.packet_rate,
            self.attack_type,
        )

    def stop(self) -> None:
        self._running = False
        logger.info("Simulated capture stopped.")

    def packets(self, timeout: float = 1.0) -> Generator[PacketData, None, None]:
        profile = self._ATTACK_PROFILES.get(
            self.attack_type, self._ATTACK_PROFILES["normal"]
        )
        count = 0
        while self._running:
            if self.total_packets and count >= self.total_packets:
                break
            ts = time.time()
            pkt = PacketData(
                timestamp=ts,
                source_ip=f"192.168.1.{random.randint(2, 254)}",
                destination_ip=f"10.0.0.{random.randint(1, 10)}",
                source_port=random.randint(1024, 65535),
                destination_port=profile["dst_port"],
                protocol=profile["protocol"],
                length=random.randint(*profile["length_range"]),
                flags=profile["flags"],
            )
            yield pkt
            count += 1
            time.sleep(1.0 / self.packet_rate)
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running
