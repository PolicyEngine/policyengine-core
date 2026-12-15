"""Opt-in experiment for decimal arithmetic on monetary population reads.

Set POLICYENGINE_EXPERIMENTAL_PRECISION before importing Core. The default
float32 mode changes nothing. float64 widens floating variables. fraction
also evaluates common decimal expressions with integer numerators, then
performs one division. No rounding of stored amounts or comparisons.

This is deliberately bounded. It preserves short decimals through one
operation, not arbitrary fractions through an entire dependency graph.
"""

from __future__ import annotations

import os
from fractions import Fraction
from functools import lru_cache
from typing import TypeGuard, TypeVar, cast

import numpy as np

PRECISION = os.environ.get("POLICYENGINE_EXPERIMENTAL_PRECISION", "float32")
if PRECISION not in {"float32", "float64", "fraction"}:
    message = f"Unknown POLICYENGINE_EXPERIMENTAL_PRECISION: {PRECISION!r}"
    raise ValueError(message)

# Use float64 as the integer carrier for vector operations. Within these
# bounds integers are exact, signed zeros survive and no int64 can wrap.
# Keep a margin on source values to distinguish adjacent cent amounts.
_Operand = np.ndarray | int | float | np.float64
_Value = TypeVar("_Value")
_MAX_DENOMINATOR = 1_000_000
_SCALE = 100
_MAX_UNITS = 2**50
_MAX_INTEGER = 2**53
_OPERATIONS = (np.add, np.subtract, np.multiply, np.divide)


@lru_cache(maxsize=256)
def _rate(value: float) -> tuple[int, int] | None:
    """Keep the parameter's decimal spelling, e.g. 1.30 becomes 13/10."""
    ratio = Fraction(str(value))
    if ratio.denominator > _MAX_DENOMINATOR or abs(ratio.numerator) >= _MAX_INTEGER:
        return None
    return ratio.numerator, ratio.denominator


def _units(amount: _Operand) -> tuple[np.ndarray | np.float64, np.ndarray | np.bool_]:
    """Return numerator and mask. Reject rather than round sub-cent rows."""
    units = np.rint(amount * _SCALE)
    return units, (np.abs(units) < _MAX_UNITS) & (units / _SCALE == amount)


def _evaluate(
    op: np.ufunc, left: _Operand, right: _Operand, ordinary: np.ndarray
) -> np.ndarray:
    """Use exact integer arithmetic only on rows satisfying all bounds."""
    # Always evaluate the original operation first, preserving NumPy's
    # warnings, exceptions, signs and nonfinite results. Only speculative
    # intermediate operations may overflow or hit a zero divisor silently.
    with np.errstate(all="ignore"):
        if op is np.multiply and not isinstance(left, np.ndarray):
            left, right = right, left
        a, valid = _units(left)
        if op is np.multiply and not isinstance(right, np.ndarray):
            if not np.isfinite(right) or right == 0:
                return ordinary
            rate = _rate(float(right))
            if rate is None:
                return ordinary
            numerator = a * rate[0]
            denominator = _SCALE * rate[1]
        else:
            b, second_valid = _units(right)
            valid = valid & second_valid
            if op is np.divide:
                numerator, denominator = a, b
                valid = valid & (b != 0)
            else:
                numerator = op(a, b)
                denominator = _SCALE**2 if op is np.multiply else _SCALE
        valid = valid & (np.abs(numerator) < _MAX_INTEGER)
        return np.divide(numerator, denominator, out=ordinary, where=valid)


class FractionalArray(np.ndarray):
    """Temporary view of a monetary operand with vectorized arithmetic."""

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> object:
        args = tuple(_plain(x) for x in inputs)
        out = kwargs.get("out")
        if isinstance(out, tuple):
            kwargs["out"] = tuple(_plain(x) for x in out)
        if "where" in kwargs:
            kwargs["where"] = _plain(kwargs["where"])
        result = getattr(ufunc, method)(*args, **kwargs)
        if isinstance(out, tuple):
            if ufunc.nout == 1:
                return result if out[0] is None else out[0]
            return tuple(
                item if target is None else target
                for target, item in zip(out, result, strict=True)
            )
        if (
            method == "__call__"
            and ufunc in _OPERATIONS
            and not kwargs
            and isinstance(result, np.ndarray)
            and result.dtype == np.float64
            and _supported(args[0])
            and _supported(args[1])
        ):
            return _evaluate(ufunc, args[0], args[1], result).view(FractionalArray)
        return result


def _plain(value: object) -> object:
    return np.asarray(value) if isinstance(value, FractionalArray) else value


def _supported(value: object) -> TypeGuard[_Operand]:
    if isinstance(value, np.ndarray):
        return type(value) is np.ndarray and value.dtype == np.float64
    if isinstance(value, int):
        return abs(value) < _MAX_UNITS // _SCALE
    return isinstance(value, (float, np.float64))


def as_operand(value: _Value, unit: str | None) -> _Value:
    if (
        type(value) is np.ndarray
        and value.dtype == np.float64
        and isinstance(unit, str)
        and unit.startswith("currency-")
    ):
        return cast("_Value", value.view(FractionalArray))
    return value
