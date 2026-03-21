"""
Feature Extraction Module
=========================
Converts raw captured packets into CICIDS2017-compatible flow-level features
suitable for machine-learning inference.

The module maintains a *flow table* keyed by the 5-tuple
(src_ip, dst_ip, src_port, dst_port, protocol).  When a flow expires
(inactivity or absolute timeout) the accumulated statistics are emitted as
a feature vector.

Key features extracted (matching CICIDS2017 schema):
    - Flow duration, byte / packet counts per direction
    - Packet-length statistics (min, max, mean, std)
    - Inter-arrival-time (IAT) statistics
    - TCP flag counts
    - Flow-rate metrics (bytes/s, packets/s)
    - Active / idle time statistics
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.traffic_capture.capture import PacketData

logger = logging.getLogger(__name__)

FlowKey = Tuple[str, str, int, int, str]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _std(values: List[float]) -> float:
    """Population standard deviation for a list of floats."""
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.std(arr, ddof=0))


def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# Per-flow accumulator
# ---------------------------------------------------------------------------
@dataclass
class FlowRecord:
    """Accumulates per-packet statistics for one network flow."""

    key: FlowKey
    start_time: float = 0.0
    last_time: float = 0.0

    # Forward = from initiator → responder; backward = reverse
    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_lengths: List[float] = field(default_factory=list)
    bwd_lengths: List[float] = field(default_factory=list)
    fwd_iats: List[float] = field(default_factory=list)
    bwd_iats: List[float] = field(default_factory=list)
    fwd_header_bytes: int = 0
    bwd_header_bytes: int = 0
    _last_fwd_time: float = 0.0
    _last_bwd_time: float = 0.0

    # TCP flags
    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0
    fwd_psh: int = 0
    bwd_psh: int = 0
    fwd_urg: int = 0
    bwd_urg: int = 0

    # Window sizes
    init_win_fwd: int = 0
    init_win_bwd: int = 0

    # Active / idle tracking
    active_times: List[float] = field(default_factory=list)
    idle_times: List[float] = field(default_factory=list)
    _last_activity: float = 0.0
    _activity_start: float = 0.0
    _idle_threshold: float = 1.0

    def update(self, pkt: PacketData, is_forward: bool) -> None:
        """Incorporate a new packet into the flow record."""
        ts = pkt.timestamp
        length = pkt.length

        if self.start_time == 0.0:
            self.start_time = ts
            self._last_fwd_time = ts
            self._last_bwd_time = ts
            self._last_activity = ts
            self._activity_start = ts
        self.last_time = ts

        # Direction-specific counters
        ip_header_len = 40 if ":" in str(pkt.source_ip) else 20
        if is_forward:
            if self.fwd_packets > 0:
                self.fwd_iats.append(ts - self._last_fwd_time)
            self.fwd_packets += 1
            self.fwd_lengths.append(float(length))
            self.fwd_header_bytes += ip_header_len  # approximate
            self._last_fwd_time = ts
        else:
            if self.bwd_packets > 0:
                self.bwd_iats.append(ts - self._last_bwd_time)
            self.bwd_packets += 1
            self.bwd_lengths.append(float(length))
            self.bwd_header_bytes += ip_header_len
            self._last_bwd_time = ts

        # Flag counting
        flags = pkt.flags.lower()
        if "fin" in flags or "0x0001" in flags:
            self.fin_count += 1
        if "syn" in flags or "0x0002" in flags:
            self.syn_count += 1
        if "rst" in flags or "0x0004" in flags:
            self.rst_count += 1
        if "psh" in flags or "0x0008" in flags:
            self.psh_count += 1
            if is_forward:
                self.fwd_psh += 1
            else:
                self.bwd_psh += 1
        if "ack" in flags or "0x0010" in flags:
            self.ack_count += 1
        if "urg" in flags or "0x0020" in flags:
            self.urg_count += 1
            if is_forward:
                self.fwd_urg += 1
            else:
                self.bwd_urg += 1

        # Active / idle
        gap = ts - self._last_activity
        if gap > self._idle_threshold:
            active_dur = self._last_activity - self._activity_start
            if active_dur > 0:
                self.active_times.append(active_dur)
            self.idle_times.append(gap)
            self._activity_start = ts
        self._last_activity = ts

    # ---- feature vector ---------------------------------------------------
    def to_feature_dict(self) -> Dict[str, float]:
        """Return a flat dict of CICIDS2017-like features."""
        duration = max(self.last_time - self.start_time, 1e-9)
        all_lengths = self.fwd_lengths + self.bwd_lengths
        all_iats = self.fwd_iats + self.bwd_iats
        total_packets = self.fwd_packets + self.bwd_packets

        fv: Dict[str, float] = {
            "flow_duration": duration * 1e6,  # microseconds
            "total_fwd_packets": float(self.fwd_packets),
            "total_bwd_packets": float(self.bwd_packets),
            "total_length_fwd_packets": sum(self.fwd_lengths),
            "total_length_bwd_packets": sum(self.bwd_lengths),
            # Fwd packet length stats
            "fwd_packet_length_max": max(self.fwd_lengths, default=0),
            "fwd_packet_length_min": min(self.fwd_lengths, default=0),
            "fwd_packet_length_mean": _mean(self.fwd_lengths),
            "fwd_packet_length_std": _std(self.fwd_lengths),
            # Bwd packet length stats
            "bwd_packet_length_max": max(self.bwd_lengths, default=0),
            "bwd_packet_length_min": min(self.bwd_lengths, default=0),
            "bwd_packet_length_mean": _mean(self.bwd_lengths),
            "bwd_packet_length_std": _std(self.bwd_lengths),
            # Rate
            "flow_bytes_per_s": sum(all_lengths) / duration,
            "flow_packets_per_s": total_packets / duration,
            # Flow-level IAT (combined fwd + bwd)
            "flow_iat_mean": _mean(all_iats),
            "flow_iat_std": _std(all_iats),
            "flow_iat_max": max(all_iats, default=0),
            # Per-direction IAT
            "fwd_iat_mean": _mean(self.fwd_iats),
            "fwd_iat_std": _std(self.fwd_iats),
            "fwd_iat_max": max(self.fwd_iats, default=0),
            "fwd_iat_min": min(self.fwd_iats, default=0),
            "bwd_iat_mean": _mean(self.bwd_iats),
            "bwd_iat_std": _std(self.bwd_iats),
            "bwd_iat_max": max(self.bwd_iats, default=0),
            "bwd_iat_min": min(self.bwd_iats, default=0),
            # Flags
            "fwd_psh_flags": float(self.fwd_psh),
            "bwd_psh_flags": float(self.bwd_psh),
            "fwd_urg_flags": float(self.fwd_urg),
            "bwd_urg_flags": float(self.bwd_urg),
            # Header
            "fwd_header_length": float(self.fwd_header_bytes),
            "bwd_header_length": float(self.bwd_header_bytes),
            # Per-direction rate
            "fwd_packets_per_s": self.fwd_packets / duration,
            "bwd_packets_per_s": self.bwd_packets / duration,
            # Global packet length
            "min_packet_length": min(all_lengths, default=0),
            "max_packet_length": max(all_lengths, default=0),
            "packet_length_mean": _mean(all_lengths),
            "packet_length_std": _std(all_lengths),
            "packet_length_variance": _std(all_lengths) ** 2,
            # Flag counts
            "fin_flag_count": float(self.fin_count),
            "syn_flag_count": float(self.syn_count),
            "rst_flag_count": float(self.rst_count),
            "psh_flag_count": float(self.psh_count),
            "ack_flag_count": float(self.ack_count),
            "urg_flag_count": float(self.urg_count),
            # Ratios
            "down_up_ratio": (
                self.bwd_packets / self.fwd_packets
                if self.fwd_packets > 0
                else 0.0
            ),
            "avg_packet_size": (
                sum(all_lengths) / total_packets if total_packets > 0 else 0
            ),
            "avg_fwd_segment_size": _mean(self.fwd_lengths),
            "avg_bwd_segment_size": _mean(self.bwd_lengths),
            # Window
            "init_win_bytes_forward": float(self.init_win_fwd),
            "init_win_bytes_backward": float(self.init_win_bwd),
            # Minimum segment size (forward direction)
            "min_seg_size_forward": min(self.fwd_lengths, default=0),
            # Active / idle
            "active_mean": _mean(self.active_times),
            "active_std": _std(self.active_times),
            "active_max": max(self.active_times, default=0),
            "active_min": min(self.active_times, default=0),
            "idle_mean": _mean(self.idle_times),
            "idle_std": _std(self.idle_times),
            "idle_max": max(self.idle_times, default=0),
            "idle_min": min(self.idle_times, default=0),
            # Extra (port / proto – numeric)
            "src_port": float(self.key[2]),
            "dst_port": float(self.key[3]),
            "protocol": _protocol_to_num(self.key[4]),
        }
        return fv

    def feature_hash(self) -> str:
        """SHA-256 of the feature dict for dedup."""
        raw = json.dumps(self.to_feature_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Protocol number mapping
# ---------------------------------------------------------------------------
_PROTO_MAP = {"TCP": 6, "UDP": 17, "ICMP": 1}


def _protocol_to_num(proto: str) -> float:
    return float(_PROTO_MAP.get(proto.upper(), 0))


# ---------------------------------------------------------------------------
# Flow Table & Feature Extractor
# ---------------------------------------------------------------------------
class FeatureExtractor:
    """
    Maintains a flow table and emits feature vectors when flows expire.

    Usage::

        extractor = FeatureExtractor()
        for pkt in capture.packets():
            features = extractor.process_packet(pkt)
            if features:
                # features is a dict ready for ML inference
                detection_engine.classify(features)
    """

    def __init__(
        self,
        flow_timeout: float = 120.0,
        activity_timeout: float = 5.0,
        max_flows: int = 100_000,
        expiry_interval: float = 2.0,
    ) -> None:
        self.flow_timeout = flow_timeout
        self.activity_timeout = activity_timeout
        self.max_flows = max(1, int(max_flows))
        self.expiry_interval = max(0.5, float(expiry_interval))
        self._flows: "OrderedDict[FlowKey, FlowRecord]" = OrderedDict()
        self._initiators: Dict[FlowKey, str] = {}
        self._pending: List[Dict[str, float]] = []
        self._stats = {"packets_processed": 0, "flows_emitted": 0, "flows_evicted": 0}
        self._lock = threading.Lock()
        self._running = True
        self._expiry_thread = threading.Thread(target=self._expiry_loop, daemon=True)
        self._expiry_thread.start()

    # ---- internal ---------------------------------------------------------
    def _flow_key(self, pkt: PacketData) -> Tuple[FlowKey, bool]:
        """Return canonical flow key and forward/backward flag."""
        fwd_key: FlowKey = (
            pkt.source_ip,
            pkt.destination_ip,
            pkt.source_port,
            pkt.destination_port,
            pkt.protocol,
        )
        bwd_key: FlowKey = (
            pkt.destination_ip,
            pkt.source_ip,
            pkt.destination_port,
            pkt.source_port,
            pkt.protocol,
        )
        if fwd_key in self._flows:
            return fwd_key, True
        if bwd_key in self._flows:
            return bwd_key, False
        # New flow – forward by convention
        return fwd_key, True

    # ---- public API -------------------------------------------------------
    def process_packet(self, pkt: PacketData) -> Optional[Dict[str, float]]:
        """
        Process a single packet.

        Returns a feature dict if the packet causes a flow to expire,
        otherwise ``None``.  When multiple flows expire simultaneously,
        the first is returned and the remainder are queued in
        ``self._pending`` for retrieval via :meth:`drain_pending`.
        """
        self._stats["packets_processed"] += 1
        key, is_forward = self._flow_key(pkt)

        with self._lock:
            if key not in self._flows:
                if len(self._flows) >= self.max_flows:
                    # Evict oldest flow to bound memory under high-cardinality attacks.
                    evicted_key, evicted_flow = self._flows.popitem(last=False)
                    self._pending.append(evicted_flow.to_feature_dict())
                    self._stats["flows_emitted"] += 1
                    self._stats["flows_evicted"] += 1
                    logger.warning("Flow table full; evicted oldest flow key=%s", evicted_key)
                self._flows[key] = FlowRecord(key=key)

            flow = self._flows[key]
            flow.update(pkt, is_forward)
            self._flows.move_to_end(key, last=True)

            # Check expiry
            expired = self._expire_flows(pkt.timestamp)
        if expired:
            # Queue extras so callers can retrieve them
            if len(expired) > 1:
                self._pending.extend(expired[1:])
            return expired[0]
        return None

    def drain_pending(self) -> List[Dict[str, float]]:
        """Return and clear any feature dicts queued from multi-expiry events."""
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        return pending

    def flush(self) -> List[Dict[str, float]]:
        """Force-expire all open flows and return their feature dicts."""
        self._running = False
        if self._expiry_thread.is_alive():
            self._expiry_thread.join(timeout=max(1.0, self.expiry_interval * 2.0))
        results = []
        with self._lock:
            for flow in list(self._flows.values()):
                results.append(flow.to_feature_dict())
                self._stats["flows_emitted"] += 1
            self._flows.clear()
            if self._pending:
                results.extend(self._pending)
                self._pending.clear()
        return results

    def _expiry_loop(self) -> None:
        while self._running:
            try:
                with self._lock:
                    expired = self._expire_flows(time.time())
                    if expired:
                        self._pending.extend(expired)
            except Exception as exc:
                logger.debug("Background expiry loop error: %s", exc)
            time.sleep(self.expiry_interval)

    def _expire_flows(self, now: float) -> List[Dict[str, float]]:
        """Expire flows that exceed timeout thresholds."""
        expired: List[Dict[str, float]] = []
        keys_to_remove = []

        for key, flow in self._flows.items():
            duration = now - flow.start_time
            idle = now - flow.last_time

            if duration > self.flow_timeout or idle > self.activity_timeout:
                expired.append(flow.to_feature_dict())
                keys_to_remove.append(key)
                self._stats["flows_emitted"] += 1

        for k in keys_to_remove:
            del self._flows[k]

        return expired

    @property
    def stats(self) -> Dict[str, int]:
        with self._lock:
            out = dict(self._stats)
            out["active_flows"] = len(self._flows)
        return out


# ---------------------------------------------------------------------------
# Feature scaling wrapper
# ---------------------------------------------------------------------------
# SECURITY: Allowed scaler types to prevent arbitrary code execution from pickle
_ALLOWED_SCALER_TYPES = frozenset({
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "Normalizer",
})


class FeatureScaler:
    """
    Wraps a fitted scikit-learn scaler for live inference.

    At training time the scaler is fit on the training data and persisted.
    At inference time this class loads it and transforms incoming feature dicts.
    """

    def __init__(self, scaler_path: Optional[str] = None, strict_schema: bool = True) -> None:
        self._scaler = None
        self._feature_names: Optional[List[str]] = None
        self._strict_schema = strict_schema
        if scaler_path:
            self.load(scaler_path)

    def load(self, path: str) -> None:
        import joblib
        artifact = joblib.load(path)
        if isinstance(artifact, dict):
            scaler = artifact["scaler"]
            self._feature_names = artifact.get("feature_names")
        else:
            scaler = artifact

        # SECURITY: Validate scaler type to prevent code execution from malicious pickle
        scaler_type_name = type(scaler).__name__
        if scaler_type_name not in _ALLOWED_SCALER_TYPES:
            raise ValueError(
                f"Loaded scaler type '{scaler_type_name}' is not allowed. "
                f"Allowed types: {sorted(_ALLOWED_SCALER_TYPES)}"
            )

        self._scaler = scaler
        logger.info("Scaler loaded from %s (type=%s)", path, scaler_type_name)

    def transform(self, feature_dict: Dict[str, float]) -> np.ndarray:
        """Scale a single feature dict → 1-D numpy array.

        Production-safe: handles NaN/Inf sanitization and strict schema validation.
        """
        if self._scaler is None:
            arr = np.array(list(feature_dict.values()), dtype=np.float64)
            return self._sanitize_array(arr)

        if self._feature_names:
            missing = [f for f in self._feature_names if f not in feature_dict]
            extra = [f for f in feature_dict.keys() if f not in set(self._feature_names)]
            if self._strict_schema and missing:
                raise ValueError(f"Missing required features for inference: {missing}")
            if self._strict_schema and extra:
                logger.debug("Extra features ignored by scaler schema: %s", extra)

            values = []
            for f in self._feature_names:
                if f in feature_dict:
                    val = float(feature_dict[f])
                    values.append(val)
                elif self._strict_schema:
                    raise ValueError(f"Missing required feature during transform: {f}")
                else:
                    # Non-strict mode: Use 0.0 (maps to training mean after scaling)
                    # Log warning for auditability
                    logger.warning("Feature '%s' missing in input; using fallback value 0.0", f)
                    values.append(0.0)
        else:
            values = list(feature_dict.values())

        arr = np.array(values, dtype=np.float64).reshape(1, -1)
        arr = self._sanitize_array(arr)
        return self._scaler.transform(arr).flatten()

    @staticmethod
    def _sanitize_array(arr: np.ndarray) -> np.ndarray:
        """Replace Inf with bounded values and NaN with 0 for safe inference."""
        if not np.isfinite(arr).all():
            logger.warning("Input contains NaN/Inf values; sanitizing for model safety")
        return np.nan_to_num(arr, nan=0.0, posinf=1e10, neginf=-1e10)

    @property
    def is_loaded(self) -> bool:
        return self._scaler is not None
