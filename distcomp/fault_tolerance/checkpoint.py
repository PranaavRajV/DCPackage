"""
Fault Tolerance Pillar: checkpoint
WAL-style (Write-Ahead Logging) atomic checkpointing for distributed training.

Algorithm
---------
1. Serialize state to JSON in a .tmp file.
2. fsync the file (durability) then atomically rename to the real path.
3. Because POSIX rename() is atomic, a reader always sees either the old
   complete file or the new complete file – never a partial write.
4. Keep only the last `keep` checkpoints; prune older ones automatically.
5. On load, detect and skip any .tmp files left by a previous crash.

Public API
----------
  mgr = CheckpointManager(checkpoint_dir=Path("/tmp/ckpt"), keep=3)
  mgr.save(step=10, state={"weights": [0.1, 0.2], "loss": 0.42})
  mgr.load(step=10)   → {"weights": [...], "loss": 0.42}
  mgr.latest()        → 10   (most recent completed step, or None)
"""

import json
import os
import pathlib
import re
from typing import Any, Dict, List, Optional


class CheckpointManager:
    """
    Atomic WAL-style checkpoint manager.

    Files on disk:
        <dir>/ckpt_<step>.json          – completed checkpoint
        <dir>/ckpt_<step>.json.tmp      – incomplete write (crash remnant)
    """

    _FNAME_RE = re.compile(r"^ckpt_(\d+)\.json$")

    def __init__(self, checkpoint_dir: pathlib.Path, keep: int = 3):
        self.checkpoint_dir = pathlib.Path(checkpoint_dir)
        self.keep = keep
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _path(self, step: int) -> pathlib.Path:
        return self.checkpoint_dir / f"ckpt_{step}.json"

    def _tmp_path(self, step: int) -> pathlib.Path:
        return self.checkpoint_dir / f"ckpt_{step}.json.tmp"

    def _completed_steps(self) -> List[int]:
        """Return sorted list of steps for which a complete checkpoint exists."""
        steps = []
        for p in self.checkpoint_dir.iterdir():
            m = self._FNAME_RE.match(p.name)
            if m:
                steps.append(int(m.group(1)))
        return sorted(steps)

    def _prune(self) -> None:
        """Delete oldest checkpoints, keeping only the last `self.keep`."""
        steps = self._completed_steps()
        to_delete = steps[: max(0, len(steps) - self.keep)]
        for step in to_delete:
            p = self._path(step)
            if p.exists():
                p.unlink()

    def _cleanup_tmp(self) -> None:
        """Remove any .tmp files left by a previous crash."""
        for p in self.checkpoint_dir.glob("*.tmp"):
            p.unlink()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, step: int, state: Dict[str, Any]) -> pathlib.Path:
        """
        Atomically write state to disk for the given training step.

        Steps:
          1. Serialize to JSON (lists, dicts, scalars – no raw tensors).
          2. Write to a .tmp file.
          3. Flush + fsync for durability.
          4. Atomic os.rename → .json.
          5. Prune old checkpoints.

        Returns the path of the written checkpoint.
        """
        tmp = self._tmp_path(step)
        final = self._path(step)

        payload = {"step": step, "state": state}
        data = json.dumps(payload, indent=2)

        # Write to temp file
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())   # durability: flush to disk

        # Atomic rename (POSIX guarantee)
        os.rename(tmp, final)

        # Housekeeping
        self._prune()
        return final

    def load(self, step: int) -> Dict[str, Any]:
        """
        Load and return the state dict for the given step.

        Raises FileNotFoundError if no checkpoint exists for that step.
        Raises ValueError if the checkpoint file is corrupt.
        """
        path = self._path(step)
        if not path.exists():
            # Check for a crash remnant
            tmp = self._tmp_path(step)
            if tmp.exists():
                raise ValueError(
                    f"Incomplete checkpoint found for step {step} ({tmp}). "
                    "The previous write crashed. Call cleanup_tmp() and recover."
                )
            raise FileNotFoundError(f"No checkpoint for step {step} in {self.checkpoint_dir}")

        with open(path, "r", encoding="utf-8") as f:
            try:
                payload = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"Corrupt checkpoint at {path}: {e}") from e

        return payload["state"]

    def latest(self) -> Optional[int]:
        """Return the most recent completed checkpoint step, or None."""
        steps = self._completed_steps()
        return steps[-1] if steps else None

    def list_checkpoints(self) -> List[int]:
        """Return all available checkpoint steps in ascending order."""
        return self._completed_steps()

    def cleanup_tmp(self) -> None:
        """Remove crash-remnant .tmp files (safe to call at startup)."""
        self._cleanup_tmp()

    def delete(self, step: int) -> None:
        """Manually delete a specific checkpoint."""
        p = self._path(step)
        if p.exists():
            p.unlink()
