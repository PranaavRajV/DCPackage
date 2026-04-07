"""
Fault Tolerance Pillar: failure_detector
Implements the φ-Accrual Failure Detector (Hayashibara et al. 2004).

Key idea: instead of a binary alive/dead, we output a continuous suspicion
level φ that rises the longer we go without a heartbeat.  The distribution
of inter-arrival times is modelled as exponential (memoryless heartbeats).

Thresholds
----------
φ > 8.0  → node is *suspected* dead (pause scheduling work to it)
φ > 16.0 → node is *declared* failed (trigger recovery)

Public API
----------
  detector = FailureDetector(node_id="worker-0")
  detector.start()          # begin sending heartbeats every 0.1 s
  detector.stop()           # stop heartbeat thread
  detector.phi("worker-1")  # suspicion level for another node
  detector.is_suspected("worker-1")
  detector.is_failed("worker-1")
  detector.report_heartbeat("worker-1")  # call from monitor on receipt
"""

import math
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional


# ---------------------------------------------------------------------------
# Shared monitor – one per cluster simulation
# ---------------------------------------------------------------------------

class _HeartbeatMonitor:
    """
    Central heartbeat store shared by all FailureDetector instances.
    Thread-safe sliding window of inter-arrival intervals per node.
    """
    WINDOW = 10          # keep last N inter-arrival samples

    def __init__(self):
        self._lock = threading.Lock()
        # node_id → deque of inter-arrival intervals (seconds)
        self._intervals: Dict[str, Deque[float]] = {}
        # node_id → timestamp of last received heartbeat
        self._last_hb: Dict[str, float] = {}

    def record(self, node_id: str) -> None:
        """Record an incoming heartbeat from node_id."""
        now = time.monotonic()
        with self._lock:
            if node_id in self._last_hb:
                interval = now - self._last_hb[node_id]
                if node_id not in self._intervals:
                    self._intervals[node_id] = deque(maxlen=self.WINDOW)
                self._intervals[node_id].append(interval)
            self._last_hb[node_id] = now

    def phi(self, node_id: str) -> float:
        """
        Compute φ for node_id at the current moment.

        Uses the exponential CDF:
            F(t) = 1 - exp(-t / mean_interval)
        So the probability the next heartbeat is *later* than t seconds
        after the last one is:
            P(late) = 1 - F(t) = exp(-t / mean_interval)

        φ = -log10(P(late))
          = t / (mean_interval * ln(10))
        """
        now = time.monotonic()
        with self._lock:
            if node_id not in self._last_hb:
                return 0.0                    # never heard from this node
            t = now - self._last_hb[node_id]  # time since last heartbeat

            intervals = self._intervals.get(node_id)
            if not intervals:
                # Only one heartbeat received – no distribution yet
                return 0.0

            mean = sum(intervals) / len(intervals)

        if mean <= 0:
            return 0.0

        # P(heartbeat arrives later than t) under Exp(1/mean)
        p_late = math.exp(-t / mean)
        if p_late < 1e-15:
            return 15.0                       # cap to avoid -log10(0)
        return -math.log10(p_late)

    def last_heartbeat(self, node_id: str) -> Optional[float]:
        with self._lock:
            return self._last_hb.get(node_id)


# One global monitor for the simulation
_MONITOR = _HeartbeatMonitor()


def reset_monitor() -> None:
    """Reset the global monitor – useful between test runs."""
    global _MONITOR
    _MONITOR = _HeartbeatMonitor()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class FailureDetector:
    """
    Per-node failure detector.

    Each node creates its own FailureDetector, calls .start() to begin
    emitting heartbeats, and calls .phi()/.is_failed() on *other* nodes
    to evaluate their health.
    """

    SUSPECTED_THRESHOLD = 8.0
    FAILED_THRESHOLD    = 16.0
    HEARTBEAT_INTERVAL  = 0.1   # seconds between heartbeats

    def __init__(self, node_id: str, monitor: Optional[_HeartbeatMonitor] = None):
        self.node_id = node_id
        self._monitor = monitor or _MONITOR
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Heartbeat emission
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Spawn background thread that sends heartbeats every 0.1 s."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
            name=f"hb-{self.node_id}"
        )
        self._thread.start()

    def stop(self) -> None:
        """Gracefully stop the heartbeat thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def _heartbeat_loop(self) -> None:
        while self._running:
            self._monitor.record(self.node_id)
            time.sleep(self.HEARTBEAT_INTERVAL)

    # ------------------------------------------------------------------
    # Manual heartbeat recording (used by monitor on receipt)
    # ------------------------------------------------------------------

    def heartbeat(self, node_id: Optional[str] = None) -> None:
        """
        Record a heartbeat.  If node_id is None, records for *this* node
        (simulates sending).  Otherwise records for the given node
        (simulates the monitor receiving from that node).
        """
        self._monitor.record(node_id if node_id is not None else self.node_id)

    # ------------------------------------------------------------------
    # Suspicion queries
    # ------------------------------------------------------------------

    def phi(self, node_id: str) -> float:
        """Return the current φ suspicion level for node_id."""
        return self._monitor.phi(node_id)

    def is_suspected(self, node_id: str) -> bool:
        """True when φ > 8.0 – we're unsure but cautious."""
        return self.phi(node_id) > self.SUSPECTED_THRESHOLD

    def is_failed(self, node_id: str) -> bool:
        """True when φ > 16.0 – high confidence the node is dead."""
        return self.phi(node_id) > self.FAILED_THRESHOLD

    def is_alive(self, node_id: str) -> bool:
        """Convenience inverse of is_suspected."""
        return not self.is_suspected(node_id)

    # Backwards-compat alias used by existing tests
    def report_heartbeat(self, rank: int) -> None:
        self._monitor.record(str(rank))
