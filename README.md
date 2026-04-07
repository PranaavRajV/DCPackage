# distcomp — Distributed ML Framework Extension

> Pure-Python simulation of the core distributed systems primitives that underpin industrial ML training frameworks (PyTorch DDP, Horovod, DeepSpeed). No GPUs, no MPI, no external dependencies — only Python 3.10+ stdlib.

---

## Architecture

```
distcomp/
├── cluster/                  ← Pillar 1: Cluster Management
│   ├── rendezvous.py         │  Two-phase rank assignment (join → barrier sync)
│   └── process_group.py      │  FakeProcessGroup: queue-backed send/recv/broadcast
│
├── algorithms/               ← Pillar 2: Collective Communication
│   └── allreduce.py          │  NaiveAllReduce · RingAllReduce · TreeAllReduce
│                             │  DistributedSimulator (Barrier + shared dict)
│
├── fault_tolerance/          ← Pillar 3: Fault Tolerance
│   ├── failure_detector.py   │  φ-Accrual detector (exponential CDF, sliding window)
│   ├── checkpoint.py         │  WAL atomic checkpointing (fsync → rename)
│   └── recovery.py           │  Elastic recovery: kill → checkpoint → rejoin → resume
│
├── partitioning/             ← Pillar 4: Parallelism & Partitioning
│   └── topology.py           │  3D mesh coords · data sharding · 1F1B pipeline sched
│
├── benchmarks/
│   └── scaling_analysis.py   │  Strong/weak scaling · Amdahl's Law · ASCII tables
│
├── demo/
│   └── live_demo.py          │  4-phase professor walkthrough (fully automated)
│
└── tests/
    └── test_all.py           │  28 tests covering all 4 pillars
```

```
Data flow during AllReduce (Ring, N=4):

  Rank 0 ──send chunk 0──▶ Rank 1 ──send chunk 1──▶ Rank 2
    ▲                                                    │
    └──send chunk 3── Rank 3 ◀──send chunk 2────────────┘

  Phase 1: Reduce-Scatter (accumulate partial sums)
  Phase 2: All-Gather    (share fully-reduced chunks)
```

```
Fault recovery timeline:

  [STEP 1-4] Normal training  →  all 4 workers alive
  [STEP 5  ] Worker 2 CRASH   →  φ-accrual detects silence
  [RECOVERY] Atomic checkpoint (fsync+rename) saved
  [REJOIN  ] Replacement worker downloads checkpoint, re-rendezvous
  [STEP 6-N] Full world_size=4 resumes from last consistent state
```

---

## Quick Start

```bash
# Run from the project root (DC/)
cd /Users/pranaavrajv/Desktop/DC

# Run the 4-phase demo
python -m distcomp.demo.live_demo

# Run the full test suite
python -m unittest discover -s distcomp/tests -p "test_all.py" -v

# AllReduce benchmark (world_size=4, tensor_size=1000)
python -m distcomp.algorithms.allreduce

# Scaling analysis report (ASCII tables + Amdahl projection)
python -m distcomp.benchmarks.scaling_analysis

# Recovery demo only
python -m distcomp.fault_tolerance.recovery
```

---

## DC Concepts by File

| File | DC Concept | Key Algorithm / Technique |
|------|-----------|--------------------------|
| `cluster/rendezvous.py` | Distributed coordination | Two-phase commit; Barrier synchronization |
| `cluster/process_group.py` | Message passing | In-memory queue-backed channels |
| `algorithms/allreduce.py` | Collective communication | Naive O(N), Ring O(2(N-1)/N·B), Tree O(log N) |
| `fault_tolerance/failure_detector.py` | Failure detection | φ-Accrual (exponential CDF, sliding window) |
| `fault_tolerance/checkpoint.py` | Durability | WAL: `write tmp → fsync → atomic rename` |
| `fault_tolerance/recovery.py` | Elasticity | Kill → checkpoint → rendezvous → rejoin |
| `partitioning/topology.py` | Parallelism | 3D mesh (DP × PP × MP), 1F1B pipeline |
| `benchmarks/scaling_analysis.py` | Performance modeling | Strong/weak scaling, Amdahl's Law |

---

## Test Coverage

```
Pillar              Tests   What's verified
──────────────────  ─────   ──────────────────────────────────────
Cluster             5       rank uniqueness, concurrent safety, send/recv
AllReduce           10      3 algos × 3 world_sizes, cross-algo agreement
Failure Detector    6       phi dynamics, silence detection, thread, reset
Checkpoint          8       roundtrip, pruning, atomic write, crash remnants
Recovery            4       full kill-recover cycle, checkpoint loadable
Partitioning        4       3D coords, pipeline schedule shape
──────────────────  ─────
TOTAL               28+
```

---

## Design Principles

- **Pure stdlib** — `threading`, `queue`, `json`, `pathlib`, `math`, `time`, `os`
- **Testable without hardware** — `FakeProcessGroup` and `DistributedSimulator` replace GPUs and MPI
- **Composable** — each pillar is independent; swap any component with a real implementation
- **Deterministic** — `threading.Barrier` ensures all simulated ranks step in lockstep
