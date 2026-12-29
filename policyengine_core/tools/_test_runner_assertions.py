"""Check a YAML test's calculated values against its expected values."""

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core.enums import EnumArray
from policyengine_core.tools import (
    assert_datetime_equals,
    assert_enum_equals,
    eval_expression,
)


def _assert_nonempty_result(value: np.ndarray, message: str) -> None:
    if not value.size:
        detail = f"{message}no actual values to compare"
        raise AssertionError(detail)


def assert_near(
    value: ArrayLike,
    target_value: ArrayLike,
    absolute_error_margin: float | None = None,
    message: str = "",
    relative_error_margin: float | None = None,
) -> None:
    """Assert that ``value`` is within the error margins of ``target_value``.

    With neither margin given, the absolute margin is 0.001. An empty
    ``value``, or a non-scalar ``target_value`` of another shape, raises
    ``AssertionError``. An ``EnumArray`` is compared by item name, datetime
    values must also be equal, and a string ``target_value`` is first
    evaluated with ``eval_expression``. Values are compared as float32 when
    ``value`` is float32, and as float64 otherwise. Values whose conversion to
    floating point raises ``ValueError`` are compared as arrays with ``!=``:
    one element must be equal, and two or more raise ``ValueError`` even when
    every element is equal.

    :param value: Value returned by the test
    :param target_value: Value that the test should return to pass
    :param absolute_error_margin: Absolute error margin authorized
    :param message: Error message to be displayed if the test fails
    :param relative_error_margin: Relative error margin authorized

    Limit : This function cannot be used to assert near periods.

    """
    if absolute_error_margin is None and relative_error_margin is None:
        absolute_error_margin = 1e-3
    if not isinstance(value, np.ndarray):
        value = np.array(value)
    _assert_nonempty_result(value, message)
    target_shape = np.shape(target_value)
    actual_shape = np.atleast_1d(value).shape
    if target_shape and target_shape != actual_shape:
        detail = f"{message}expected shape {target_shape}, got {actual_shape}"
        raise AssertionError(detail)
    if isinstance(value, EnumArray):
        return assert_enum_equals(value, target_value, message)
    if np.issubdtype(value.dtype, np.datetime64):
        target_value = np.array(target_value, dtype=value.dtype)
        assert_datetime_equals(value, target_value, message)
    if isinstance(target_value, str):
        target_value = eval_expression(target_value)

    try:
        # Choose comparison dtype:
        # - Default to float64 so we don't silently lose precision on
        #   values above ~16M (float32 only carries ~7 decimal digits).
        #   Under float32, ``25_000_001`` and ``25_000_000`` round to the
        #   same number and a test expecting one would pass on the other
        #   (bug H6).
        # - But if ``value`` is already float32 (because it came out of a
        #   float-typed Variable, which PolicyEngine stores as float32),
        #   promoting to float64 would surface the float32 rounding that's
        #   baked into storage — e.g. ``8.91`` stored as float32 compares
        #   unequal to the Python-literal ``8.91``. That rounding is not a
        #   regression; it's a property of the storage dtype. Compare at
        #   float32 in that case so we keep the H6 fix for real precision
        #   bugs (float64/int operands) without surfacing pre-existing
        #   float32 storage artefacts.
        _value_array = np.asarray(value)
        _compare_dtype = np.float32 if _value_array.dtype == np.float32 else np.float64
        target_value = np.array(target_value).astype(_compare_dtype)
        value = _value_array.astype(_compare_dtype)
    except ValueError as error:
        # Data type not translatable to floating point, assert complete equality
        if np.array(value) != np.array(target_value):
            msg = f"{message}{value} differs from {target_value}"
            raise AssertionError(msg) from error
        return None

    _assert_within_margins(
        value, target_value, message, absolute_error_margin, relative_error_margin
    )
    return None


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
