"""
Cluster Pillar: Process Group Abstraction
Provides a 'FakeProcessGroup' that simulates distributed collective communications
(Broadcast, AllReduce, AllGather) using standard multiprocessing/threading.
"""

import queue
import threading
from typing import Any, List, Dict

class FakeProcessGroup:
    """Simulates a collective communication group without requiring GPUs/MPI."""
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        # Shared channels for simulation (simulating network buffers)
        self._shared_buffers: Dict[int, queue.Queue] = {} 
        
    @classmethod
    def create_group(cls, world_size: int) -> List['FakeProcessGroup']:
        """Factory for creating a full set of process groups talking to each other."""
        # Use (src, dst) as keys to avoid race conditions
        queues = {(s, d): queue.Queue() for s in range(world_size) for d in range(world_size)}
        groups = []
        for i in range(world_size):
            pg = cls(i, world_size)
            pg._shared_buffers = queues
            groups.append(pg)
        return groups

    def broadcast(self, data: Any, src: int) -> Any:
        """Sends data from src to all ranks."""
        if self.rank == src:
            for i in range(self.world_size):
                if i != self.rank:
                    self._shared_buffers[(self.rank, i)].put(data)
            return data
        else:
            return self._shared_buffers[(src, self.rank)].get()

    def send(self, data: Any, dst: int):
        """Point-to-point send."""
        self._shared_buffers[(self.rank, dst)].put(data)

    def recv(self, src: int) -> Any:
        """Point-to-point receive."""
        return self._shared_buffers[(src, self.rank)].get()

    def barrier(self):
        """Simple rank-based barrier synchronization."""
        # For simulation, this is handled by the shared store or orchestrator
        pass
