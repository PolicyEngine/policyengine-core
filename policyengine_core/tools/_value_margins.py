"""Check that values are within a margin of their targets, for ``assert_near``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def _assert_within_margins(
    value: np.ndarray,
    target_value: np.ndarray,
    message: str,
    absolute_error_margin: float | None,
    relative_error_margin: float | None,
) -> None:
    """Raise `AssertionError` when `value` is outside a margin of `target_value`."""
    diff = abs(target_value - value)
    if absolute_error_margin is not None and not (diff <= absolute_error_margin).all():
        msg = (
            f"{message}{value} differs from {target_value} with an "
            f"absolute margin {diff} > {absolute_error_margin}"
        )
        raise AssertionError(msg)
    if (
        relative_error_margin is not None
        and not (diff <= abs(relative_error_margin * target_value)).all()
    ):
        msg = (
            f"{message}{value} differs from {target_value} with a relative "
            f"margin {diff} > {abs(relative_error_margin * target_value)}"
        )
        raise AssertionError(msg)
