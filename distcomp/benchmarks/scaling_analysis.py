"""
Benchmarks Pillar: scaling_analysis
Implements Strong and Weak scaling analysis with ASCII table reporting.
Estimates serial overheads and projects potential speedups via Amdahl's Law.
"""

import math
import time
import statistics
from typing import Dict, List, Tuple

class ScalingAnalyzer:
    def __init__(self):
        self.results: Dict[str, List[Tuple[int, float]]] = {"strong": [], "weak": []}

    def simulate_workload(self, num_workers: int, problem_size: int, serial_fraction: float = 0.05) -> float:
        """
        Simulates a hybrid workload with a serial and a parallel component.
        """
        # Fixed base workload constant
        base_work_units = 1000
        
        # Total work = base_work_units * problem_size factor
        total_work = base_work_units * problem_size
        
        serial_work = total_work * serial_fraction
        parallel_work = total_work * (1.0 - serial_fraction)
        
        # Simulated execution time in milliseconds
        # Serial portion runs on 1 worker, parallel splits among N
        # Plus a small overhead factor log(N) for communication
        comm_overhead = math.log2(num_workers + 1) * 0.1
        
        exec_time = serial_work + (parallel_work / num_workers) + comm_overhead
        return exec_time

    def run_strong_scaling(self, fixed_problem_size: int = 10, max_workers: int = 8):
        """
        Fixed problem size, increase number of workers.
        """
        self.results["strong"] = []
        for n in range(1, max_workers + 1):
            t = self.simulate_workload(n, fixed_problem_size)
            self.results["strong"].append((n, t))

    def run_weak_scaling(self, base_problem_size: int = 1, max_workers: int = 8):
        """
        Problem size grows proportionally to the number of workers.
        """
        self.results["weak"] = []
        for n in range(1, max_workers + 1):
            t = self.simulate_workload(n, base_problem_size * n)
            self.results["weak"].append((n, t))

    def print_report(self):
        print("=" * 60)
        print("         DISTRIBUTED SCALING PERFORMANCE REPORT")
        print("=" * 60)
        
        # Strong Scaling Table
        print("\n[ Pillar 1: Strong Scaling (Fixed Size) ]")
        print("-" * 60)
        print(f"{'Workers':<10} | {'Time (ms)':<12} | {'Speedup':<12} | {'Efficiency (%)':<15}")
        print("-" * 60)
        
        t1_strong = self.results["strong"][0][1]
        for n, t in self.results["strong"]:
            speedup = t1_strong / t
            efficiency = (speedup / n) * 100
            print(f"{n:<10} | {t:12.4f} | {speedup:12.4f} | {efficiency:15.2f}")

        # Weak Scaling Table
        print("\n[ Pillar 2: Weak Scaling (Scaled Size) ]")
        print("-" * 60)
        print(f"{'Workers':<10} | {'Problem Size':<15} | {'Time (ms)':<12} | {'Efficiency (%)':<15}")
        print("-" * 60)
        
        t1_weak = self.results["weak"][0][1]
        for n, t in self.results["weak"]:
            # Efficiency is T1 / Tn for weak scaling
            efficiency = (t1_weak / t) * 100
            print(f"{n:<10} | {n * 1:15} | {t:12.4f} | {efficiency:15.2f}")

        # Amdahl's Law Analysis
        print("\n[ Pillar 3: Amdahl's Law Projection ]")
        print("-" * 60)
        p = 0.95 # Assumed parallel fraction from simulation
        serial_fraction = 1 - p
        
        def amdahl(p, n): return 1 / ((1 - p) + (p / n))
        
        print(f"Parallelizable Fraction: {p*100}% | Serial Bottleneck: {serial_fraction*100}%")
        print("-" * 60)
        print(f"{'Target Workers':<15} | {'Theoretical Max Speedup':<25}")
        print("-" * 60)
        for n in [10, 100, 1000, 10000]:
            limit = amdahl(p, n)
            print(f"{n:<15} | {limit:25.4f}")
        
        print(f"\nTheoretical Absolute Limit (N → ∞): {1/serial_fraction:.2f}")

def run_analysis():
    analyzer = ScalingAnalyzer()
    analyzer.run_strong_scaling()
    analyzer.run_weak_scaling()
    analyzer.print_report()

if __name__ == "__main__":
    run_analysis()
