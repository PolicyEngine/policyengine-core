"""Time each step of building a system, deriving a reform and loading parameters.

``record_step_timings`` returns a ``with`` block that records how long each
step takes while the block runs.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple


@dataclass(frozen=True)
class StepTiming:
    """One step a ``record_step_timings`` block recorded."""

    index: int
    name: str
    parent_index: Optional[int]
    wall_seconds: float
    cpu_seconds: float
    completed: bool
    counts: Optional[Dict[str, int]]


class StepTimings:
    """The steps a ``record_step_timings`` block recorded."""

    def __init__(self) -> None:
        self._entries: List[Optional[StepTiming]] = []
        self.wall_seconds: Optional[float] = None
        self.cpu_seconds: Optional[float] = None
        self.counting_wall_seconds: float = 0.0

    @property
    def steps(self) -> Tuple[StepTiming, ...]:
        return tuple(entry for entry in self._entries if entry is not None)

    @property
    def untimed_wall_seconds(self) -> Optional[float]:
        if self.wall_seconds is None:
            return None
        return self.wall_seconds - sum(
            step.wall_seconds for step in self.steps if step.parent_index is None
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "wall_seconds": self.wall_seconds,
            "cpu_seconds": self.cpu_seconds,
            "untimed_wall_seconds": self.untimed_wall_seconds,
            "counting_wall_seconds": self.counting_wall_seconds,
            "steps": [asdict(step) for step in self.steps],
        }


def _count_parameter_tree(root: Any) -> Optional[Dict[str, int]]:
    return None


@contextlib.contextmanager
def record_step_timings() -> Iterator[StepTimings]:
    timings = StepTimings()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    try:
        yield timings
    finally:
        timings.wall_seconds = time.perf_counter() - wall_start
        timings.cpu_seconds = time.process_time() - cpu_start
