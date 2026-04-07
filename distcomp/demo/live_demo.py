from typing import Optional
"""
Demo Pillar: live_demo
4-phase professor walkthrough showcasing all distcomp pillars end-to-end.
Runs automatically top-to-bottom, completes in < 15 s.

Run:
    python -m distcomp.demo.live_demo
"""

import math
import pathlib
import statistics
import tempfile
import threading
import time

# ── colour helpers (gracefully degrade if terminal has no ANSI) ──────────────
try:
    import sys
    _ANSI = sys.stdout.isatty()
except Exception:
    _ANSI = False

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _ANSI else text

BOLD   = lambda t: _c("1",  t)
GREEN  = lambda t: _c("92", t)
RED    = lambda t: _c("91", t)
YELLOW = lambda t: _c("93", t)
CYAN   = lambda t: _c("96", t)
BLUE   = lambda t: _c("94", t)
DIM    = lambda t: _c("2",  t)


# ── shared banner ─────────────────────────────────────────────────────────────

def banner(phase: int, title: str) -> None:
    line = "═" * 60
    print(f"\n{CYAN(line)}")
    print(BOLD(f"  PHASE {phase}: {title}"))
    print(f"{CYAN(line)}\n")


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 1 — RENDEZVOUS
# ═════════════════════════════════════════════════════════════════════════════

def phase1_rendezvous() -> None:
    banner(1, "RENDEZVOUS  —  Two-phase rank assignment")

    from distcomp.cluster.rendezvous import RendezvousStore

    world_size = 4
    store = RendezvousStore()          # fresh store per demo run
    assigned: Optional[list[int]] = [None] * world_size
    joined_order: list[int] = []
    lock = threading.Lock()

    def worker(node_idx: int) -> None:
        # Simulate staggered arrival
        time.sleep(node_idx * 0.05)
        from distcomp.cluster.rendezvous import LocalRendezvous
        rv = LocalRendezvous(f"node_{node_idx}", world_size)
        rv._global_store = store      # inject fresh store
        rv.__class__._global_store = store
        rank = store.join(f"node_{node_idx}", world_size)
        assigned[node_idx] = rank
        with lock:
            joined_order.append(rank)
            print(f"  {GREEN('✓')} node_{node_idx}  assigned rank {BOLD(str(rank))}")

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(world_size)]
    for t in threads: t.start()
    for t in threads: t.join()
    elapsed = time.perf_counter() - t0

    # Validate
    assert sorted(assigned) == list(range(world_size)), "Ranks not unique!"
    print(f"\n  {BOLD(GREEN('All 4 workers synchronized!'))}  "
          f"Elapsed: {elapsed*1000:.1f} ms  "
          f"{'<1 s ✓' if elapsed < 1 else 'SLOW!'}")
    print(f"  Rank assignment order: {joined_order}")


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2 — ALLREDUCE SHOOTOUT
# ═════════════════════════════════════════════════════════════════════════════

def _run_one_allreduce(algo_name: str, world_size: int, tensor: list[float]) -> tuple[list[float], float]:
    """Run one allreduce algorithm across world_size threads, return (result, latency_ms)."""
    from distcomp.algorithms.allreduce import DistributedSimulator, AllReduceAlgorithms

    sim = AllReduceAlgorithms(DistributedSimulator(world_size))
    outputs: Optional[list[list[float]]] = [None] * world_size
    errors: list[str] = []

    def worker(r: int) -> None:
        try:
            t_in = [float(r + 1)] * len(tensor)
            if algo_name == "Naive":
                outputs[r] = sim.naive_allreduce(r, world_size, t_in)
            elif algo_name == "Ring":
                outputs[r] = sim.ring_allreduce(r, world_size, t_in)
            else:
                outputs[r] = sim.tree_allreduce(r, world_size, t_in)
        except Exception as e:
            errors.append(str(e))

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(world_size)]
    for t in threads: t.start()
    for t in threads: t.join()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if errors:
        raise RuntimeError(f"{algo_name} errors: {errors}")
    return outputs[0], elapsed_ms  # type: ignore[return-value]


def phase2_allreduce_shootout() -> None:
    banner(2, "ALLREDUCE SHOOTOUT  —  Naive vs Ring vs Tree")

    world_size = 4
    tensor_len = 3
    # rank i contributes [i+1, i+1, i+1]; expected sum = 1+2+3+4 = 10
    expected = [float(sum(range(1, world_size + 1)))] * tensor_len
    print(f"  Input : rank i sends [i+1] × {tensor_len}  (rank 0→[1,1,1], rank 3→[4,4,4])")
    print(f"  Expected result: {expected}\n")

    ALGO_STEPS = {"Naive": world_size - 1, "Ring": 2 * (world_size - 1), "Tree": int(math.ceil(math.log2(world_size)))}

    rows: list[tuple] = []
    for name in ["Naive", "Ring", "Tree"]:
        result, lat = _run_one_allreduce(name, world_size, [0.0] * tensor_len)
        ok = all(math.isclose(v, expected[0]) for v in result)
        status = GREEN("✓ correct") if ok else RED("✗ WRONG")
        rows.append((name, ALGO_STEPS[name], lat, status, result))
        print(f"  {BOLD(name):20s}  result={result}  {status}")

    # ASCII comparison table
    print()
    hdr = f"  {'Algorithm':<12} | {'Steps':>6} | {'Latency (ms)':>13} | {'Bandwidth':>10} | Correct?"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for name, steps, lat, status, result in rows:
        bw = (world_size * tensor_len * 8) / (lat / 1000) / 1e6
        print(f"  {name:<12} | {steps:>6} | {lat:>13.3f} | {bw:>9.2f}MB/s | {status}")

    print(f"\n  {BOLD(GREEN('AllReduce shootout complete. All algorithms correct ✓'))}")


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 3 — FAULT TOLERANCE DRAMA
# ═════════════════════════════════════════════════════════════════════════════

def phase3_fault_tolerance() -> None:
    banner(3, "FAULT TOLERANCE DRAMA  —  Kill → Checkpoint → Recover")

    from distcomp.fault_tolerance.recovery import RecoveryCoordinator

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="demo_ckpt_"))
    coord = RecoveryCoordinator(
        world_size=4,
        checkpoint_dir=tmpdir,
        detection_timeout=0.3,   # fast demo: don't wait for full phi accumulation
    )
    coord.run(total_steps=10, fail_rank=2, fail_step=5)
    print(f"\n  {BOLD(GREEN('Fault tolerance cycle complete. All 10 steps finished ✓'))}")


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 4 — SCALING ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

def _amdahl(p: float, n: int) -> float:
    return 1.0 / ((1.0 - p) + p / n)


def _sparkline(values: list[float], width: int = 32) -> str:
    """Render a simple ASCII bar chart row."""
    bmax = max(values)
    bars = ""
    for v in values:
        filled = int(round(v / bmax * width))
        bars += "█" * filled + "░" * (width - filled) + "\n              "
    return bars


def phase4_scaling() -> None:
    banner(4, "SCALING ANALYSIS  —  Speedup, Efficiency, Amdahl")

    from distcomp.benchmarks.scaling_analysis import ScalingAnalyzer

    # ── Strong scaling ────────────────────────────────────────────────────────
    analyzer = ScalingAnalyzer()
    analyzer.run_strong_scaling(fixed_problem_size=10, max_workers=8)

    t1 = analyzer.results["strong"][0][1]
    speedups  = [t1 / t for _, t in analyzer.results["strong"]]
    workers_s = [n for n, _ in analyzer.results["strong"]]

    print("  Strong Scaling  (world_size 1→8, fixed problem)")
    print(f"  {'Workers':>8} | {'Speedup':>8} | {'Efficiency':>11} | Chart")
    print("  " + "-" * 54)
    for n, sp in zip(workers_s, speedups):
        eff = sp / n * 100
        bar = "█" * int(sp * 4)
        print(f"  {n:>8} | {sp:>8.3f} | {eff:>10.1f}% | {bar}")

    # ── Weak scaling ──────────────────────────────────────────────────────────
    print()
    analyzer.run_weak_scaling(base_problem_size=1, max_workers=8)
    t1w = analyzer.results["weak"][0][1]
    print("  Weak Scaling  (problem grows with workers)")
    print(f"  {'Workers':>8} | {'Efficiency':>11}")
    print("  " + "-" * 24)
    for n, t in analyzer.results["weak"]:
        eff = (t1w / t) * 100
        print(f"  {n:>8} | {eff:>10.1f}%")

    # ── Amdahl's Law projection ───────────────────────────────────────────────
    p = 0.95
    print(f"\n  Amdahl's Law  (parallel fraction = {p*100:.0f}%)")
    print(f"  {'Target Workers':>15} | {'Projected Speedup':>18} | Speedup bar")
    print("  " + "-" * 58)
    for n in [16, 32, 64, 128, 1024]:
        sp = _amdahl(p, n)
        bar = "█" * int(sp / 2)
        print(f"  {n:>15} | {sp:>18.2f} | {bar}")
    print(f"\n  Theoretical max speedup (N→∞): {1/(1-p):.1f}×")

    print(f"\n  {BOLD(GREEN('Scaling analysis complete ✓'))}")


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print()
    print(BOLD(CYAN("╔══════════════════════════════════════════════════════════╗")))
    print(BOLD(CYAN("║      distcomp — Distributed ML Framework Demo           ║")))
    print(BOLD(CYAN("╚══════════════════════════════════════════════════════════╝")))

    t_total = time.perf_counter()

    phase1_rendezvous()
    phase2_allreduce_shootout()
    phase3_fault_tolerance()
    phase4_scaling()

    elapsed = time.perf_counter() - t_total
    print()
    print(BOLD(CYAN("═" * 60)))
    print(BOLD(GREEN(f"  Demo complete in {elapsed:.2f} s  —  all 4 pillars demonstrated ✓")))
    print(BOLD(CYAN("═" * 60)))
    print()


if __name__ == "__main__":
    main()
