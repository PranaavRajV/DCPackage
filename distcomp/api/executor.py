from typing import Optional
"""
API Pillar: executor (Multi-Process / Decentralized Execution)

Run this in 4 separate terminal panes to see live consensus,
failure detection, and elastic recovery in action!

Terminal layout: 4 panes visible at once (tmux recommended)
Pane 1: RANK=0 WORLD_SIZE=4 python -m distcomp.api.executor
Pane 2: RANK=1 WORLD_SIZE=4 python -m distcomp.api.executor
Pane 3: RANK=2 WORLD_SIZE=4 python -m distcomp.api.executor (kill this one!)
Pane 4: RANK=3 WORLD_SIZE=4 python -m distcomp.api.executor

(To fully restart the cluster state from zero, run: rm -rf /tmp/distcomp_demo)
"""

import os
import sys
import time
import pathlib
import threading
from distcomp.fault_tolerance.failure_detector import FailureDetector, _HeartbeatMonitor
from distcomp.fault_tolerance.checkpoint import CheckpointManager

# A shared directory on the local filesystem acts as our simulated network/transport
SYNC_DIR = pathlib.Path("/tmp/distcomp_demo")


class FileBackedCoordinator:
    """
    Coordinates distributed independent terminal processes using file-system markers.
    It provides an OS-level Barrier and OS-level Heartbeating.
    """
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        self.sync_dir = SYNC_DIR
        self.sync_dir.mkdir(parents=True, exist_ok=True)
        
        # We need a dedicated checks folder inside sync_dir
        self.ckpt_mgr = CheckpointManager(self.sync_dir / "checkpoints", keep=3)
        self.monitor = _HeartbeatMonitor()
        self.detector = FailureDetector(f"rank-{rank}", monitor=self.monitor)
        
        self._alive = True
        self._hb_file = self.sync_dir / f"hb_{rank}.txt"
        
        # Start daemon threads for reading/writing heartbeats across OS processes
        self._threads = [
            threading.Thread(target=self._send_heartbeats, daemon=True),
            threading.Thread(target=self._read_heartbeats, daemon=True)
        ]
        for t in self._threads:
            t.start()

    # -------------------------------------------------------------------------
    # Network Layer Simulation (File-based)
    # -------------------------------------------------------------------------

    def _send_heartbeats(self):
        """Continuously write our current timestamp to our heartbeat file."""
        while self._alive:
            try:
                self._hb_file.write_text(str(time.time()))
            except OSError:
                pass
            time.sleep(0.1)

    def _read_heartbeats(self):
        """Continuously poll peer heartbeat files and feed the local FailureDetector."""
        last_val = {r: 0.0 for r in range(self.world_size)}
        while self._alive:
            for r in range(self.world_size):
                f = self.sync_dir / f"hb_{r}.txt"
                if f.exists():
                    try:
                        val = float(f.read_text())
                        if val > last_val[r]:
                            self.monitor.record(f"rank-{r}")
                            last_val[r] = val
                    except (ValueError, OSError):
                        pass
            time.sleep(0.05)

    def barrier(self, step: int, label: str, timeout: float = 1.0) -> bool:
        """
        Blocks until all `world_size` processes have written their marker file
        for the given (step, label). Returns True if all arrived, False on timeout.
        """
        # Announce our arrival
        marker = self.sync_dir / f"barrier_{label}_s{step}_r{self.rank}.txt"
        try:
            marker.write_text("ok")
        except OSError:
            pass
        
        # Wait for all peers
        start = time.time()
        while time.time() - start < timeout:
            count = len(list(self.sync_dir.glob(f"barrier_{label}_s{step}_r*.txt")))
            if count == self.world_size:
                return True
            time.sleep(0.1)
        return False

    def _find_failed_peer(self) -> Optional[int]:
        """Checks if any peer's φ has crossed the FAILED_THRESHOLD."""
        for r in range(self.world_size):
            if r != self.rank and self.detector.is_failed(f"rank-{r}"):
                return r
        return None

    # -------------------------------------------------------------------------
    # Execution & Fault Tolerance Orchestration
    # -------------------------------------------------------------------------

    def wait_for_cluster(self, step: int) -> bool:
        """Indefinite wait for barrier sync, returning False if a failure occurs."""
        print(f"⏳ Waiting at synchronization barrier for step {step}...")
        while True:
            if self._find_failed_peer() is not None:
                return False
            if self.barrier(step, "sync", timeout=1.0):
                return True

    def _handle_failure(self, failed_peer: int, current_step: int):
        """Called when a peer crashes. Triggers recovery protocol."""
        print(f"💥 FATAL: Lost contact with Rank {failed_peer} (φ > 16.0)!")
        print(f"    -> Breaking barrier to save cluster state.")
        
        # The lowest surviving rank takes checkpoint coordination duty
        survivors = [r for r in range(self.world_size) if r != failed_peer]
        if self.rank == min(survivors):
            if current_step > 1:
                print(f"💾 Negotiated emergency WAL checkpoint at step {current_step-1}")
                self.ckpt_mgr.save(current_step - 1, {"step": current_step - 1})
            else:
                print("💾 (No completed steps to checkpoint yet)")
        
        print()
        print(f"🛑 DISTRIBUTED PAUSE. Training halted.")
        print(f"    -> Look at pane {failed_peer + 1} (Rank {failed_peer}).")
        print(f"    -> Restart it by running: RANK={failed_peer} WORLD_SIZE={self.world_size} python -m distcomp.api.executor")
        print()
        
        # Block until the dead peer's terminal is restarted and it resumes heartbeating
        while self.detector.is_failed(f"rank-{failed_peer}"):
            time.sleep(0.5)
            
        print(f"🎉 Rank {failed_peer} is back online! Heartbeats restored.")
        time.sleep(1.0) # Grace period for filesytem sync

    def run(self, total_steps: int = 15):
        print("="*60)
        print(f"🚀 distcomp executor started [Rank: {self.rank} | World Size: {self.world_size}]")
        print("="*60)
        
        step = 1
        
        # 1. Recovery Check: Is this a respawned worker?
        latest = self.ckpt_mgr.latest()
        if latest is not None:
            step = latest + 1
            print(f"🔄 Checkpoint found! Restoring state and resuming at step {step}.")
            
        # 2. Main Training Loop
        while step <= total_steps:
            # Sync cluster (if someone is dead here, wait_for_cluster returns False)
            if not self.wait_for_cluster(step):
                failed_peer = self._find_failed_peer()
                if failed_peer is not None:
                    self._handle_failure(failed_peer, step)
                continue # Retry sync for this step
            
            print(f"✅ Cluster synchronized. ▶ [STEP {step:2d}/{total_steps}] Computing...")
            
            # Simulate 2.5 seconds of intense GPU/CPU work
            start_compute = time.time()
            failed_peer = None
            
            while time.time() - start_compute < 2.5:
                time.sleep(0.2)
                # Constantly monitor for peer crashes during the forward/backward pass
                failed_peer = self._find_failed_peer()
                if failed_peer is not None:
                    break
                    
            if failed_peer is not None:
                self._handle_failure(failed_peer, step)
                continue # Do not increment step. Retry!
                
            print(f"✅ Rank {self.rank} completed step {step}.")
            
            # Periodic Checkpoint
            if self.rank == 0 and step % 3 == 0:
                print(f"💾 Saving periodic checkpoint at step {step}...")
                self.ckpt_mgr.save(step, {"step": step})
                
            step += 1
            
        print("\n🎉 Training run complete!")
        self._alive = False


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--cleanup":
        print("🧹 Cleaning up old sync directory...")
        os.system("rm -rf /tmp/distcomp_demo")
        sys.exit(0)

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        print("Usage: RANK=<R> WORLD_SIZE=<N> python -m distcomp.api.executor")
        sys.exit(1)
        
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    coord = FileBackedCoordinator(rank, world_size)
    try:
        coord.run(total_steps=15)
    except KeyboardInterrupt:
        print(f"\n[!] Rank {rank} terminated by user.")
        coord._alive = False
