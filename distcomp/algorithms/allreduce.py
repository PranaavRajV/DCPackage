"""
Algorithms Pillar: Collective Communication Implementation
Implements Naive, Ring-AllReduce, and Tree-AllReduce algorithms
using pure Python primitives, simulating distributed workers with threading.
"""

import threading
import time
import math
import statistics
from typing import List, Dict, Any

class DistributedSimulator:
    """
    Simulation harness using threading.Barrier and a shared dictionary for memory.
    Provides a centralized transport for the algorithms to use.
    """
    def __init__(self, world_size: int):
        self.world_size = world_size
        self.lock = threading.Lock()
        self.shared_mem: Dict[str, Any] = {}
        # Barrier synchronizes all simulated ranks
        self.barrier = threading.Barrier(world_size)

    def write(self, key: str, value: Any):
        with self.lock:
            self.shared_mem[key] = value

    def read(self, key: str) -> Any:
        with self.lock:
            return self.shared_mem.get(key)

    def wait(self):
        # All simulated processes must reach this point to continue
        try:
            self.barrier.wait(timeout=5.0)
        except threading.BrokenBarrierError:
            print("[SIM ERROR] Barrier timeout - possible deadlock!")
            raise

class AllReduceAlgorithms:
    def __init__(self, sim: DistributedSimulator):
        self.sim = sim

    def naive_allreduce(self, rank: int, world_size: int, tensor: List[float]) -> List[float]:
        """
        Naive AllReduce Implementation:
        - Each worker sends its tensor to rank 0.
        - Rank 0 sums all tensors and broadcasts the result back.
        - O(n) messages, O(n) latency bottleneck at Rank 0.
        """
        # Phase 1: Accumulate at Rank 0
        self.sim.write(f"naive_tensor_{rank}", tensor)
        self.sim.wait()

        if rank == 0:
            result = [0.0] * len(tensor)
            for i in range(world_size):
                worker_tensor = self.sim.read(f"naive_tensor_{i}")
                result = [a + b for a, b in zip(result, worker_tensor)]
            self.sim.write("naive_broadcast", result)
        
        # Phase 2: Everyone waits for Rank 0 to finish broadcast
        self.sim.wait()
        return self.sim.read("naive_broadcast")

    def ring_allreduce(self, rank: int, world_size: int, tensor: List[float]) -> List[float]:
        """
        Ring-AllReduce Implementation:
        - Phase 1: Reduce-Scatter (N-1 steps, SUM chunks).
        - Phase 2: All-Gather (N-1 steps, SHARE chunks).
        - Optimal for large arrays (Bandwidth bound).
        """
        N = world_size
        D = len(tensor)
        chunk_size = math.ceil(D / N)
        
        # Initial chunks
        chunks = [tensor[i * chunk_size : (i + 1) * chunk_size] for i in range(N)]
        # Ensure last chunk is properly sized
        if len(chunks[-1]) < chunk_size:
            chunks[-1] = chunks[-1] + [0.0] * (chunk_size - len(chunks[-1]))

        # Phase 1: Reduce-Scatter
        for step in range(N - 1):
            send_idx = (rank - step) % N
            recv_idx = (rank - step - 1) % N
            
            # Write to neighbor (rank + 1)
            self.sim.write(f"ring_rs_{rank}_{step}", chunks[send_idx])
            self.sim.wait()
            
            # Read from neighbor (rank - 1)
            src = (rank - 1 + N) % N
            recvd = self.sim.read(f"ring_rs_{src}_{step}")
            
            # Accumulate
            chunks[recv_idx] = [a + b for a, b in zip(chunks[recv_idx], recvd)]
            self.sim.wait()

        # Phase 2: All-Gather
        for step in range(N - 1):
            send_idx = (rank - step + 1) % N
            recv_idx = (rank - step) % N
            
            self.sim.write(f"ring_ag_{rank}_{step}", chunks[send_idx])
            self.sim.wait()
            
            src = (rank - 1 + N) % N
            chunks[recv_idx] = self.sim.read(f"ring_ag_{src}_{step}")
            self.sim.wait()

        # Concatenate and trim
        flat = [val for chunk in chunks for val in chunk]
        return flat[:D]

    def tree_allreduce(self, rank: int, world_size: int, tensor: List[float]) -> List[float]:
        """
        Tree-AllReduce Implementation:
        - Recursive Halving and Doubling.
        - O(log N) communication steps.
        - Optimal for small arrays (Latency bound).
        """
        res = list(tensor)
        steps = int(math.ceil(math.log2(world_size)))

        for i in range(steps):
            distance = 2**i
            partner = rank ^ distance
            
            if partner < world_size:
                # Exchange data with partner
                self.sim.write(f"tree_{rank}_{i}", res)
                self.sim.wait()
                
                neighbor_data = self.sim.read(f"tree_{partner}_{i}")
                res = [a + b for a, b in zip(res, neighbor_data)]
                self.sim.wait()
        
        return res

def benchmark_algorithms():
    world_size = 4
    tensor_size = 1000
    expected_val = float(sum(range(world_size)))

    print(f"--- AllReduce Benchmark (world_size={world_size}, tensor_size={tensor_size}) ---")
    
    results = {}
    for algo_name in ["Naive", "Ring", "Tree"]:
        sim = DistributedSimulator(world_size)
        algo = AllReduceAlgorithms(sim)
        
        durations = []
        errors = []

        def worker(r):
            try:
                t_in = [float(r)] * tensor_size
                start = time.perf_counter()
                
                if algo_name == "Naive":
                    t_out = algo.naive_allreduce(r, world_size, t_in)
                elif algo_name == "Ring":
                    t_out = algo.ring_allreduce(r, world_size, t_in)
                else:
                    t_out = algo.tree_allreduce(r, world_size, t_in)
                
                end = time.perf_counter()
                durations.append(end - start)
                
                # Check correctness
                if not all(math.isclose(v, expected_val) for v in t_out):
                    errors.append(f"Rank {r} failed verification")
            except Exception as e:
                errors.append(f"Rank {r} exception: {str(e)}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(world_size)]
        for t in threads: t.start()
        for t in threads: t.join()

        if errors:
            print(f"ALERT: {algo_name} errors: {errors}")
            continue

        avg_lat = statistics.mean(durations)
        # 8 bytes per float64
        total_data_gb = (world_size * tensor_size * 8) / 1e9
        avg_bw = total_data_gb / avg_lat # GB/s
        
        results[algo_name] = {"lat": avg_lat * 1000, "bw": avg_bw * 1000}

    print(f"{'Algorithm':<15} | {'Latency (ms)':<15} | {'Bandwidth (MB/s)':<15}")
    print("-" * 50)
    for name, stats in results.items():
        print(f"{name:<15} | {stats['lat']:15.4f} | {stats['bw']:15.4f}")

if __name__ == "__main__":
    benchmark_algorithms()
