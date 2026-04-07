"""
Partitioning Pillar: topology
Implements 3D mesh layouts, data sharding strategies, and the 1F1B
(One-Forward-One-Backward) pipeline schedule.
"""

from dataclasses import dataclass
from typing import List, Tuple, Any

@dataclass
class MeshTopology:
    dims: Tuple[int, int, int] # (Data Parallel, Pipeline Parallel, Model Parallel)
    
    def get_coords(self, rank: int) -> Tuple[int, int, int]:
        dp, pp, mp = self.dims
        r_mp = rank % mp
        r_pp = (rank // mp) % pp
        r_dp = rank // (mp * pp)
        return (r_dp, r_pp, r_mp)

class ShardingStrategy:
    def __init__(self, world_size: int):
        self.world_size = world_size

    def shard_data(self, dataset: List[Any]) -> List[List[Any]]:
        """Distributes data across ranks."""
        n = len(dataset)
        shard_size = n // self.world_size
        return [dataset[i*shard_size : (i+1)*shard_size] for i in range(self.world_size)]

class PipelineScheduler:
    """Implements 1F1B schedule for pipeline parallelism."""
    def __init__(self, num_stages: int, num_micro_batches: int):
        self.num_stages = num_stages
        self.num_micro_batches = num_micro_batches

    def get_schedule(self, stage_id: int) -> List[str]:
        """
        Returns a sequence of actions (F=Forward, B=Backward) for a stage.
        Simplified 1F1B pattern.
        """
        schedule = []
        # Warmup phase
        num_warmup = min(self.num_micro_batches, self.num_stages - stage_id - 1)
        for _ in range(num_warmup):
            schedule.append("FORWARD")
        
        # 1F1B phase
        remaining = self.num_micro_batches - num_warmup
        for _ in range(remaining):
            schedule.append("FORWARD")
            schedule.append("BACKWARD")
            
        # Cooldown phase
        for _ in range(num_warmup):
            schedule.append("BACKWARD")
            
        return schedule
