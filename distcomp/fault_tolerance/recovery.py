"""
Fault Tolerance Pillar: recovery
Elastic recovery coordinator for distributed training.

Scenario
--------
A cluster of `world_size` workers runs a training loop.
At step `fail_step`, worker `fail_rank` is killed.
The coordinator detects the failure, triggers an emergency checkpoint,
spawns a replacement worker, and resumes training from the next step.

Timeline printed to stdout:
  [STEP  1] Workers: 0 1 2 3  loss=...
  ...
  [STEP  K] Worker 2 FAILED ← detected by φ-accrual detector
  [RECOVERY] Survivors checkpointing at step K ...
  [RECOVERY] Checkpoint saved → /tmp/.../ckpt_K.json
  [REJOIN  ] Worker 2 downloading checkpoint for step K ...
  [REJOIN  ] Worker 2 rejoined cluster (world_size=4 restored)
  [RESUME  ] Training resumes from step K+1
  [STEP K+1] Workers: 0 1 2 3  loss=...
  ...
  [DONE] Training complete. Final step: N

Public API
----------
  coord = RecoveryCoordinator(world_size=4, checkpoint_dir=Path("/tmp/ckpt"))
  coord.run(total_steps=8, fail_rank=2, fail_step=4)
"""

import pathlib
import tempfile
import threading
import time
from typing import Dict, List, Optional

from distcomp.fault_tolerance.checkpoint import CheckpointManager
from distcomp.fault_tolerance.failure_detector import FailureDetector, _HeartbeatMonitor


# ---------------------------------------------------------------------------
# Simulated training step
# ---------------------------------------------------------------------------

def _fake_loss(step: int, rank: int) -> float:
    """Toy loss that decreases over steps."""
    import math
    return round(1.0 / (1.0 + 0.3 * step) + 0.01 * rank, 4)


# ---------------------------------------------------------------------------
# Worker simulation
# ---------------------------------------------------------------------------

class _Worker:
    """Simulates one distributed training worker as a background thread."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        monitor: _HeartbeatMonitor,
        step_barrier: threading.Barrier,
        shared: dict,           # shared mutable state across workers
        lock: threading.Lock,
    ):
        self.rank = rank
        self.world_size = world_size
        self._monitor = monitor
        self._step_barrier = step_barrier
        self._shared = shared
        self._lock = lock

        self._alive = threading.Event()
        self._alive.set()
        self._detector = FailureDetector(f"worker-{rank}", monitor=monitor)
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._detector.start()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name=f"worker-{self.rank}",
        )
        self._thread.start()

    def kill(self) -> None:
        """Simulate a hard crash: stop heartbeats immediately."""
        self._alive.clear()
        self._detector.stop()

    def join(self, timeout: float = 5.0) -> None:
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        """Per-step loop: compute loss, report results, wait at barrier."""
        while self._alive.is_set():
            try:
                # Wait for coordinator to signal next step
                self._step_barrier.wait(timeout=4.0)
            except threading.BrokenBarrierError:
                return  # coordinator broke barrier on failure/reset

            if not self._alive.is_set():
                return

            # Simulate one forward+backward pass
            step = self._shared["current_step"]
            loss = _fake_loss(step, self.rank)

            with self._lock:
                self._shared["losses"][self.rank] = loss

            # Signal done
            try:
                self._step_barrier.wait(timeout=4.0)
            except threading.BrokenBarrierError:
                return


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------

class RecoveryCoordinator:
    """
    Orchestrates a multi-worker training run with elastic fault recovery.

    Parameters
    ----------
    world_size     : number of workers
    checkpoint_dir : where checkpoints are stored (auto-temp if None)
    """

    def __init__(
        self,
        world_size: int,
        checkpoint_dir: Optional[pathlib.Path] = None,
        detection_timeout: float = 5.0,
    ):
        self.world_size = world_size
        self.detection_timeout = detection_timeout
        self._ckpt_dir = pathlib.Path(
            checkpoint_dir or tempfile.mkdtemp(prefix="distcomp_ckpt_")
        )
        self._ckpt_mgr = CheckpointManager(self._ckpt_dir, keep=3)

    # ------------------------------------------------------------------
    # Logging helper
    # ------------------------------------------------------------------

    @staticmethod
    def _log(tag: str, msg: str) -> None:
        print(f"  [{tag:<9}] {msg}")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        total_steps: int = 8,
        fail_rank: int = 2,
        fail_step: int = 4,
    ) -> None:
        """
        Run training, injecting a failure at `fail_step` for `fail_rank`,
        then perform elastic recovery and resume.
        """
        print()
        print("=" * 62)
        print("  distcomp RecoveryCoordinator – Elastic Fault Tolerance Demo")
        print(f"  world_size={self.world_size}  total_steps={total_steps}")
        print(f"  Injecting failure: rank={fail_rank} at step={fail_step}")
        print("=" * 62)
        print()

        monitor = _HeartbeatMonitor()
        lock = threading.Lock()

        # ------------------------------------------------------------------
        # Phase 1: normal training steps 1 … fail_step-1
        # ------------------------------------------------------------------
        workers, step_barrier, shared = self._spawn_all(
            self.world_size, monitor, lock
        )

        for step in range(1, total_steps + 1):
            # --- inject failure ---
            if step == fail_step:
                self._inject_failure(workers, fail_rank, fail_step, step_barrier)

                # --- checkpoint survivors ---
                state = self._checkpoint_survivors(workers, fail_step, lock, shared)

                # --- wait for φ to rise (brief sleep simulates detection lag) ---
                self._detect_failure(monitor, fail_rank)

                # --- replace failed worker ---
                workers[fail_rank] = self._recover_worker(
                    fail_rank, self.world_size, monitor, step_barrier, shared, lock, step
                )

                self._log("RESUME  ", f"Training resumes from step {step + 1}")
                print()
                continue   # skip normal step processing for fail_step

            # --- normal step ---
            shared["current_step"] = step
            shared["losses"] = {}

            # release workers into the step
            try:
                step_barrier.wait(timeout=4.0)   # go
            except threading.BrokenBarrierError:
                break

            try:
                step_barrier.wait(timeout=4.0)   # done
            except threading.BrokenBarrierError:
                break

            avg_loss = (
                sum(shared["losses"].values()) / len(shared["losses"])
                if shared["losses"] else float("nan")
            )
            alive = sorted(shared["losses"].keys())
            self._log(
                f"STEP {step:>3}",
                f"Workers: {' '.join(str(r) for r in alive)}"
                f"  avg_loss={avg_loss:.4f}",
            )

        # Shut everything down
        for w in workers.values():
            w.kill()
            w.join()

        print()
        latest = self._ckpt_mgr.latest()
        self._log("DONE    ", f"Training complete. Latest checkpoint: step {latest}")
        print(f"\n  Checkpoint directory: {self._ckpt_dir}\n")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _spawn_all(
        self,
        world_size: int,
        monitor: _HeartbeatMonitor,
        lock: threading.Lock,
    ):
        """Create and start all worker threads plus a shared step barrier."""
        shared: dict = {"current_step": 0, "losses": {}}
        # barrier size = world_size + 1 (coordinator)
        step_barrier = threading.Barrier(world_size + 1)
        workers: Dict[int, _Worker] = {}

        for r in range(world_size):
            w = _Worker(r, world_size, monitor, step_barrier, shared, lock)
            w.start()
            workers[r] = w
        return workers, step_barrier, shared

    def _inject_failure(
        self,
        workers: Dict[int, "_Worker"],
        fail_rank: int,
        fail_step: int,
        step_barrier: threading.Barrier,
    ) -> None:
        """Kill a worker and reset the barrier for a smaller group."""
        self._log(f"STEP {fail_step:>3}", f"Worker {fail_rank} FAILED  ← crash injected")
        workers[fail_rank].kill()
        workers[fail_rank].join(timeout=1.0)

        # Rebuild barrier for surviving workers + coordinator
        survivors = self.world_size - 1
        step_barrier._parties = survivors + 1  # type: ignore[attr-defined]
        step_barrier.reset()

    def _checkpoint_survivors(
        self,
        workers: Dict[int, "_Worker"],
        step: int,
        lock: threading.Lock,
        shared: dict,
    ) -> dict:
        """Save an emergency checkpoint on behalf of surviving workers."""
        self._log("RECOVERY ", "Survivors checkpointing …")
        state = {
            "step": step,
            "world_size": self.world_size,
            "weights": [round(0.5 - 0.01 * step, 4)] * 8,   # toy weights
            "optimizer_step": step,
        }
        path = self._ckpt_mgr.save(step, state)
        self._log("RECOVERY ", f"Checkpoint saved → {path.name}")
        return state

    def _detect_failure(self, monitor: _HeartbeatMonitor, fail_rank: int) -> None:
        """Wait until φ rises above the failure threshold for fail_rank."""
        self._log("DETECT  ", f"Waiting for φ to rise for worker-{fail_rank} …")
        node_id = f"worker-{fail_rank}"
        deadline = time.monotonic() + self.detection_timeout
        while time.monotonic() < deadline:
            phi = monitor.phi(node_id)
            if phi > FailureDetector.FAILED_THRESHOLD:
                self._log(
                    "DETECT  ",
                    f"worker-{fail_rank} declared FAILED  φ={phi:.2f} > {FailureDetector.FAILED_THRESHOLD}",
                )
                return
            if phi > FailureDetector.SUSPECTED_THRESHOLD:
                self._log(
                    "DETECT  ",
                    f"worker-{fail_rank} SUSPECTED        φ={phi:.2f} > {FailureDetector.SUSPECTED_THRESHOLD}",
                )
            time.sleep(0.05)
        self._log("DETECT  ", f"Timeout – declaring worker-{fail_rank} FAILED by timeout")

    def _recover_worker(
        self,
        fail_rank: int,
        world_size: int,
        monitor: _HeartbeatMonitor,
        step_barrier: threading.Barrier,
        shared: dict,
        lock: threading.Lock,
        step: int,
    ) -> "_Worker":
        """Download checkpoint, restore state, run rendezvous, and rejoin."""
        self._log("REJOIN  ", f"Worker {fail_rank} downloading checkpoint (step={step}) …")
        # Simulate download + state restore
        try:
            restored = self._ckpt_mgr.load(step)
            self._log(
                "REJOIN  ",
                f"Worker {fail_rank} restored: weights[0]={restored['weights'][0]}"
                f"  opt_step={restored['optimizer_step']}",
            )
        except FileNotFoundError:
            self._log("REJOIN  ", f"Worker {fail_rank}: no checkpoint, starting from scratch")

        # Expand barrier back to full world_size + coordinator
        step_barrier._parties = world_size + 1  # type: ignore[attr-defined]
        step_barrier.reset()

        new_worker = _Worker(fail_rank, world_size, monitor, step_barrier, shared, lock)
        new_worker.start()
        self._log("REJOIN  ", f"Worker {fail_rank} rejoined cluster (world_size={world_size} restored)")
        return new_worker


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    coord = RecoveryCoordinator(world_size=4)
    coord.run(total_steps=8, fail_rank=2, fail_step=4)
