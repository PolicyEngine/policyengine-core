"""Checks that a value is a number, or a date, that growth can use."""

import math
import sys
from typing import TypeGuard

from policyengine_core.periods import Instant, instant


def is_number(value: object) -> TypeGuard[float]:
    """Return whether ``value`` is a number that a float can hold, other than NaN.

    That is a float other than NaN, or an int other than a bool that a float can
    hold.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= sys.float_info.max
    return isinstance(value, float) and not math.isnan(value)


def is_real_number(value: object) -> TypeGuard[float]:
    """Whether ``value`` is a finite int or float other than a bool."""
    return is_number(value) and math.isfinite(value)


def instant_of(date: str) -> Instant:
    """Return the instant of a date written ``YYYY-MM-DD``."""
    found = instant(date)
    if found is None:
        message = f"{date!r} isn't a date"
        raise ValueError(message)
    return found
