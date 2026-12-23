"""Array helpers for formulas, empty object clones, and average and marginal rates."""

from .formulas import apply_thresholds, concat, switch
from .misc import empty_clone, stringify_array
from .rates import average_rate, marginal_rate

__all__ = [
    "apply_thresholds",
    "average_rate",
    "concat",
    "empty_clone",
    "marginal_rate",
    "stringify_array",
    "switch",
]
