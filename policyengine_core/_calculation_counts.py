"""Counters for caches and formulas, kept only while counting is on.

Not built yet: ``Simulation.count_calculations`` returns an empty report.
"""

from __future__ import annotations

from typing import Any, Dict, List


class CalculationCounts:
    """What a simulation calculated, and how its caches answered, while counted."""

    def __init__(self, peak_memory: bool = False):
        self._peak_memory = peak_memory

    def to_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        return {"formulas": [], "caches": []}
