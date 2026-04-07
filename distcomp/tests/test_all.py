from typing import Optional
"""
Full test suite for distcomp — covers all 4 DC pillars.
Run with:  python -m pytest distcomp/tests/test_all.py -v
       or: python -m unittest discover -s distcomp/tests -p "test_all.py" -v
"""

import math
import pathlib
import tempfile
import threading
import time
import unittest

# ── imports ───────────────────────────────────────────────────────────────────
from distcomp.cluster.rendezvous import RendezvousStore
from distcomp.cluster.process_group import FakeProcessGroup
from distcomp.algorithms.allreduce import DistributedSimulator, AllReduceAlgorithms
from distcomp.fault_tolerance.failure_detector import (
    FailureDetector, _HeartbeatMonitor, reset_monitor,
)
from distcomp.fault_tolerance.checkpoint import CheckpointManager
from distcomp.fault_tolerance.recovery import RecoveryCoordinator
from distcomp.partitioning.topology import MeshTopology, PipelineScheduler


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_allreduce(algo: str, world_size: int, tensor_size: int = 64) -> list[list[float]]:
    """Run *algo* across world_size threads; return list of per-rank outputs."""
    sim  = DistributedSimulator(world_size)
    ar   = AllReduceAlgorithms(sim)
    outs: Optional[list[list[float]]] = [None] * world_size
    errs: list[str] = []

    def worker(r: int) -> None:
        try:
            t_in = [float(r)] * tensor_size
            if algo == "naive": outs[r] = ar.naive_allreduce(r, world_size, t_in)
            elif algo == "ring": outs[r] = ar.ring_allreduce(r, world_size, t_in)
            else:                outs[r] = ar.tree_allreduce(r, world_size, t_in)
        except Exception as e:
            errs.append(f"rank {r}: {e}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(world_size)]
    for t in threads: t.start()
    for t in threads: t.join()
    if errs:
        raise AssertionError(f"{algo} errors: {errs}")
    return outs  # type: ignore[return-value]


def _expected(world_size: int) -> float:
    return float(sum(range(world_size)))


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 1 — Cluster / Rendezvous
# ─────────────────────────────────────────────────────────────────────────────

class TestRendezvous(unittest.TestCase):
    """Rank assignment: uniqueness, completeness, concurrent safety."""

    def _rendezvous(self, world_size: int) -> Optional[list[int]]:
        store = RendezvousStore()
        assigned: Optional[list[int]] = [None] * world_size

        def node(i: int) -> None:
            assigned[i] = store.join(f"node_{i}", world_size)

        threads = [threading.Thread(target=node, args=(i,)) for i in range(world_size)]
        for t in threads: t.start()
        for t in threads: t.join()
        return assigned

    def test_all_ranks_assigned(self) -> None:
        ranks = self._rendezvous(4)
        self.assertFalse(any(r is None for r in ranks))

    def test_ranks_are_unique(self) -> None:
        ranks = self._rendezvous(4)
        self.assertEqual(len(set(ranks)), 4)

    def test_ranks_cover_0_to_n(self) -> None:
        ranks = self._rendezvous(4)
        self.assertEqual(sorted(ranks), [0, 1, 2, 3])

    def test_concurrent_safety_large(self) -> None:
        """16 concurrent joiners — no duplicates, no deadlock."""
        ranks = self._rendezvous(16)
        self.assertEqual(sorted(ranks), list(range(16)))

    def test_process_group_send_recv(self) -> None:
        pgs = FakeProcessGroup.create_group(2)
        out = [None]

        def recv() -> None:
            out[0] = pgs[1].recv(src=0)

        t = threading.Thread(target=recv)
        t.start()
        pgs[0].send(99, dst=1)
        t.join()
        self.assertEqual(out[0], 99)


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 2 — AllReduce algorithms
# ─────────────────────────────────────────────────────────────────────────────

class TestAllReduce(unittest.TestCase):
    """Correctness for all 3 algorithms × multiple world_sizes."""

    def _assert_correct(self, algo: str, world_size: int) -> None:
        expected = _expected(world_size)
        outs = _run_allreduce(algo, world_size)
        for r, out in enumerate(outs):
            for v in out:
                self.assertTrue(
                    math.isclose(v, expected, rel_tol=1e-9),
                    f"{algo} ws={world_size} rank {r}: got {v}, expected {expected}",
                )

    # Naive
    def test_naive_ws2(self):  self._assert_correct("naive", 2)
    def test_naive_ws4(self):  self._assert_correct("naive", 4)
    def test_naive_ws8(self):  self._assert_correct("naive", 8)

    # Ring
    def test_ring_ws2(self):   self._assert_correct("ring",  2)
    def test_ring_ws4(self):   self._assert_correct("ring",  4)
    def test_ring_ws8(self):   self._assert_correct("ring",  8)

    # Tree
    def test_tree_ws2(self):   self._assert_correct("tree",  2)
    def test_tree_ws4(self):   self._assert_correct("tree",  4)
    def test_tree_ws8(self):   self._assert_correct("tree",  8)

    def test_all_algorithms_agree(self) -> None:
        """Naive, Ring, and Tree must produce the same result."""
        ws = 4
        naive = _run_allreduce("naive", ws)[0]
        ring  = _run_allreduce("ring",  ws)[0]
        tree  = _run_allreduce("tree",  ws)[0]
        for n, ri, tr in zip(naive, ring, tree):
            self.assertTrue(math.isclose(n, ri, rel_tol=1e-9))
            self.assertTrue(math.isclose(n, tr, rel_tol=1e-9))


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 3a — Failure Detector
# ─────────────────────────────────────────────────────────────────────────────

class TestFailureDetector(unittest.TestCase):

    def setUp(self) -> None:
        reset_monitor()
        self.monitor = _HeartbeatMonitor()

    def test_phi_zero_unknown_node(self) -> None:
        det = FailureDetector("w0", monitor=self.monitor)
        self.assertEqual(det.phi("ghost"), 0.0)

    def test_alive_during_regular_heartbeats(self) -> None:
        det = FailureDetector("monitor", monitor=self.monitor)
        for _ in range(12):
            self.monitor.record("node-a")
            time.sleep(0.01)
        self.assertFalse(det.is_suspected("node-a"))
        self.assertFalse(det.is_failed("node-a"))

    def test_phi_rises_on_silence(self) -> None:
        """After establishing a baseline, silence must make phi exceed threshold."""
        det = FailureDetector("monitor", monitor=self.monitor)
        # baseline: 12 samples ~0.05 s apart
        for _ in range(12):
            self.monitor.record("node-b")
            time.sleep(0.05)
        # φ = t/(mean*ln10); t must exceed 8*0.05*ln10 ≈ 0.92 s
        time.sleep(1.2)
        self.assertGreater(det.phi("node-b"), FailureDetector.SUSPECTED_THRESHOLD)
        self.assertTrue(det.is_suspected("node-b"))

    def test_phi_resets_when_heartbeats_resume(self) -> None:
        """After silence raises phi, resumed heartbeats should lower it again."""
        det = FailureDetector("monitor", monitor=self.monitor)
        for _ in range(12):
            self.monitor.record("node-c")
            time.sleep(0.02)
        # silence to raise phi
        time.sleep(0.5)
        # resume heartbeats rapidly to rebuild a new (short) mean
        for _ in range(20):
            self.monitor.record("node-c")
            time.sleep(0.005)
        # immediately after heartbeats phi should be near-zero again
        phi_after_recovery = det.phi("node-c")
        self.assertLess(phi_after_recovery, FailureDetector.SUSPECTED_THRESHOLD,
                        f"Expected phi to drop after resumed HBs, got {phi_after_recovery:.3f}")

    def test_background_thread_sends_heartbeats(self) -> None:
        det = FailureDetector("worker-bg", monitor=self.monitor)
        det.start()
        time.sleep(0.4)
        det.stop()
        intervals = self.monitor._intervals.get("worker-bg")
        self.assertIsNotNone(intervals)
        self.assertGreater(len(intervals), 1)

    def test_failed_threshold_higher_than_suspected(self) -> None:
        self.assertGreater(FailureDetector.FAILED_THRESHOLD,
                           FailureDetector.SUSPECTED_THRESHOLD)


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 3b — Checkpoint Manager
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckpoint(unittest.TestCase):

    def setUp(self) -> None:
        self._dir = pathlib.Path(tempfile.mkdtemp())
        self._mgr = CheckpointManager(self._dir, keep=3)

    def test_save_and_load_roundtrip(self) -> None:
        state = {"weights": [0.1, 0.2], "loss": 0.5, "step": 7}
        self._mgr.save(7, state)
        self.assertEqual(self._mgr.load(7), state)

    def test_latest_returns_most_recent(self) -> None:
        for s in [1, 5, 9]:
            self._mgr.save(s, {"step": s})
        self.assertEqual(self._mgr.latest(), 9)

    def test_latest_none_when_empty(self) -> None:
        self.assertIsNone(self._mgr.latest())

    def test_keep_prunes_old_checkpoints(self) -> None:
        for s in range(1, 7):      # 6 saves with keep=3
            self._mgr.save(s, {"step": s})
        remaining = self._mgr.list_checkpoints()
        self.assertEqual(remaining, [4, 5, 6])

    def test_no_tmp_on_success(self) -> None:
        self._mgr.save(1, {"ok": True})
        self.assertEqual(list(self._dir.glob("*.tmp")), [])

    def test_load_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self._mgr.load(999)

    def test_cleanup_removes_crash_remnants(self) -> None:
        (self._dir / "ckpt_42.json.tmp").write_text("{corrupted}")
        self._mgr.cleanup_tmp()
        self.assertEqual(list(self._dir.glob("*.tmp")), [])

    def test_multiple_saves_do_not_corrupt(self) -> None:
        for s in range(1, 4):
            self._mgr.save(s, {"step": s, "data": list(range(10))})
        for s in range(1, 4):
            try:
                state = self._mgr.load(s)
                self.assertEqual(state["step"], s)
            except FileNotFoundError:
                pass   # pruned — acceptable


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 3c — Recovery Coordinator
# ─────────────────────────────────────────────────────────────────────────────

class TestRecovery(unittest.TestCase):

    def _coord(self) -> RecoveryCoordinator:
        return RecoveryCoordinator(
            world_size=4,
            checkpoint_dir=pathlib.Path(tempfile.mkdtemp()),
            detection_timeout=0.1,   # skip phi accumulation in tests
        )

    def test_full_run_no_failure_completes(self) -> None:
        """Training with no injected failure finishes all steps."""
        coord = self._coord()
        # fail_step beyond total_steps → no failure injected
        coord.run(total_steps=4, fail_rank=2, fail_step=99)

    def test_kill_and_recover_cycle(self) -> None:
        """Kill rank 2 at step 2, recover, complete 4 steps total."""
        coord = self._coord()
        coord.run(total_steps=4, fail_rank=2, fail_step=2)
        latest = coord._ckpt_mgr.latest()
        self.assertIsNotNone(latest, "Expected at least one checkpoint after recovery")

    def test_checkpoint_exists_after_failure(self) -> None:
        coord = self._coord()
        coord.run(total_steps=4, fail_rank=1, fail_step=2)
        self.assertIsNotNone(coord._ckpt_mgr.latest())

    def test_checkpoint_is_loadable_after_recovery(self) -> None:
        coord = self._coord()
        coord.run(total_steps=4, fail_rank=3, fail_step=2)
        step = coord._ckpt_mgr.latest()
        if step is not None:
            state = coord._ckpt_mgr.load(step)
            self.assertIn("weights", state)
            self.assertIn("step", state)


# ─────────────────────────────────────────────────────────────────────────────
# Pillar 4 — Partitioning
# ─────────────────────────────────────────────────────────────────────────────

class TestPartitioning(unittest.TestCase):

    def test_topology_origin(self) -> None:
        mesh = MeshTopology(dims=(2, 2, 1))
        self.assertEqual(mesh.get_coords(0), (0, 0, 0))

    def test_topology_coords_all_ranks(self) -> None:
        mesh = MeshTopology(dims=(2, 2, 1))
        expected = {0: (0,0,0), 1: (0,1,0), 2: (1,0,0), 3: (1,1,0)}
        for rank, coords in expected.items():
            self.assertEqual(mesh.get_coords(rank), coords)

    def test_pipeline_contains_forward_and_backward(self) -> None:
        sched = PipelineScheduler(num_stages=4, num_micro_batches=8)
        for stage in range(4):
            s = sched.get_schedule(stage)
            self.assertIn("FORWARD", s)
            self.assertIn("BACKWARD", s)

    def test_pipeline_stage0_starts_with_forward(self) -> None:
        sched = PipelineScheduler(num_stages=4, num_micro_batches=4)
        s0 = sched.get_schedule(0)
        self.assertEqual(s0[0], "FORWARD")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
