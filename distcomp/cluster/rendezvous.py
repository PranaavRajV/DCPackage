"""
Cluster Pillar: Rendezvous Service
Implements a two-phase rank assignment for distributed nodes using an in-memory 
shared store for local simulation or a networked coordinator for full scaling.
"""

import threading
import time
from typing import Dict, List, Optional
from dataclasses import dataclass

@dataclass
class NodeInfo:
    node_id: str
    rank: int
    world_size: int

class RendezvousStore:
    """A thread-safe in-memory store representing the coordinator."""
    def __init__(self):
        self._lock = threading.Lock()
        self._nodes: Dict[str, int] = {}
        self._expected_size: int = 0
        self._barrier = threading.Condition(self._lock)

    def join(self, node_id: str, world_size: int) -> int:
        with self._lock:
            if self._expected_size == 0:
                self._expected_size = world_size
            
            if node_id not in self._nodes:
                rank = len(self._nodes)
                if rank >= self._expected_size:
                    raise RuntimeError("Cluster is already full.")
                self._nodes[node_id] = rank
            
            # Wait until all nodes have joined
            while len(self._nodes) < self._expected_size:
                self._barrier.wait()
            
            self._barrier.notify_all()
            return self._nodes[node_id]

class LocalRendezvous:
    """Client-side rendezvous interface."""
    _global_store = RendezvousStore()

    def __init__(self, node_id: str, world_size: int):
        self.node_id = node_id
        self.world_size = world_size
        self.rank: Optional[int] = None

    def assign_rank(self) -> int:
        """Two-phase assignment: 1. Register ID 2. Barrier synchronization."""
        self.rank = self._global_store.join(self.node_id, self.world_size)
        return self.rank
