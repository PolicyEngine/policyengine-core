"""Opt-in experiment for decimal arithmetic on monetary population reads.

Set POLICYENGINE_EXPERIMENTAL_PRECISION before importing Core. The default
float32 mode changes nothing. float64 widens floating variables. fraction
also evaluates common decimal expressions with integer numerators, then
performs one division. No rounding of stored amounts or comparisons.

Monetary operands may include fractions of a cent so a cached monthly
share can participate in the next operation. Every supported value must
round-trip exactly. Other rows retain NumPy's result.
"""

from __future__ import annotations

import os
from fractions import Fraction
from functools import lru_cache
from math import lcm
from typing import TypeGuard, TypeVar, cast

import numpy as np

PRECISION = os.environ.get("POLICYENGINE_EXPERIMENTAL_PRECISION", "float32")
if PRECISION not in {"float32", "float64", "fraction"}:
    message = f"Unknown POLICYENGINE_EXPERIMENTAL_PRECISION: {PRECISION!r}"
    raise ValueError(message)

# Use float64 as the integer carrier for vector operations. Within these
# bounds integers are exact, signed zeros survive and no int64 can wrap.
# Keep a margin on source values to distinguish adjacent units.
_Operand = np.ndarray | int | float | np.float64
_Value = TypeVar("_Value")
_RATE_SCALE = 1_000_000
# One common denominator for cents and equal monthly shares of annual cents.
# This also represents whole and half cents, including negative amounts.
_SCALE = 100 * 12
# With existing monthly inputs, the remainder can be divided over any
# number of months from one to twelve. Their sums need a common denominator.
_PERIOD_SCALE = 100 * lcm(*range(1, 13))
_MAX_UNITS = 2**50
_MAX_INTEGER = 2**53
_OPERATIONS = (np.add, np.subtract, np.multiply, np.divide)


@lru_cache(maxsize=256)
def _rate(value: float) -> tuple[int, int] | None:
    """Keep the parameter's decimal spelling, e.g. 1.30 becomes 13/10."""
    ratio = Fraction(str(value))
    if ratio.denominator > _RATE_SCALE or abs(ratio.numerator) >= _MAX_INTEGER:
        return None
    return ratio.numerator, ratio.denominator


def _units(
    amount: _Operand, scale: int = _SCALE
) -> tuple[np.ndarray | np.float64, np.ndarray | np.bool_]:
    """Use an integer numerator only if it recovers the input exactly."""
    units = np.rint(amount * scale)
    return units, (np.abs(units) < _MAX_UNITS) & (units / scale == amount)


def _multiplicand(amount: _Operand) -> tuple[np.ndarray, int | np.ndarray, np.ndarray]:
    """Recover equal monthly shares without multiplying by a large scale.

    A cent amount split over n months reduces to a denominator of at most
    100 * n. Keep the common twelfth-of-a-cent path for ordinary amounts.
    Only reduce rows that need a different denominator.
    """
    units, valid = _units(amount)
    numerators, usable = np.asarray(units), np.asarray(valid)
    if np.all(usable):
        return numerators, _SCALE, usable

    shares, exact = _units(amount, _PERIOD_SCALE)
    extra = ~usable & exact
    if not np.any(extra):
        return numerators, _SCALE, usable

    integers = np.asarray(shares)[extra].astype(np.int64)
    factors = np.gcd(integers, _PERIOD_SCALE)
    denominators = np.full(numerators.shape, _SCALE, dtype=np.float64)
    numerators[extra] = integers // factors
    denominators[extra] = _PERIOD_SCALE // factors
    return numerators, denominators, usable | extra


def _array_product(
    amount: _Operand,
    rate: np.ndarray,
    ordinary: np.ndarray,
    *,
    both_views: bool,
) -> np.ndarray:
    """Try a small common scale first to keep large products in range.

    A rate derived from another currency read can carry the same view as
    the amount. Either operand can then be the higher precision rate.
    """
    candidates: list[tuple[_Operand, _Operand, int]] = [
        (amount, rate, _SCALE),
        (amount, rate, _RATE_SCALE),
    ]
    if both_views:
        candidates.append((rate, amount, _RATE_SCALE))
    for left, right, scale in candidates:
        a, left_scale, first = _multiplicand(left)
        if both_views and scale == _SCALE:
            b, right_scale, second = _multiplicand(right)
        else:
            b, second = _units(right, scale)
            right_scale = scale
        numerator = a * b
        valid = first & second & (np.abs(numerator) < _MAX_INTEGER)
        np.divide(numerator, left_scale * right_scale, out=ordinary, where=valid)
        if np.all(valid):
            break
    return ordinary


def _evaluate(
    op: np.ufunc,
    left: _Operand,
    right: _Operand,
    ordinary: np.ndarray,
    *,
    both_views: bool,
) -> np.ndarray:
    """Correct supported rows after NumPy evaluates the original operation."""
    # The ordinary operation has already emitted any warnings or exceptions.
    # Ignore only those from speculative numerators and denominators.
    with np.errstate(all="ignore"):
        if op is np.multiply:
            if isinstance(right, np.ndarray):
                return _array_product(left, right, ordinary, both_views=both_views)
            if not np.isfinite(right) or right == 0:
                return ordinary
            rate = _rate(float(right))
            if rate is None:
                return ordinary
            a, scale, valid = _multiplicand(left)
            numerator = a * rate[0]
            denominator = scale * rate[1]
        else:
            a, first = _units(left, _PERIOD_SCALE)
            b, second = _units(right, _PERIOD_SCALE)
            valid = first & second
            if op is np.divide:
                numerator, denominator = a, b
                valid = valid & (b != 0)
            else:
                numerator = op(a, b)
                denominator = _PERIOD_SCALE
        valid = valid & (np.abs(numerator) < _MAX_INTEGER)
        return np.divide(numerator, denominator, out=ordinary, where=valid)


class FractionalArray(np.ndarray):
    """Temporary view of a monetary operand with vectorized arithmetic."""

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> object:
        args = tuple(as_plain(x) for x in inputs)
        out = kwargs.get("out")
        if isinstance(out, tuple):
            kwargs["out"] = tuple(as_plain(x) for x in out)
        if "where" in kwargs:
            kwargs["where"] = as_plain(kwargs["where"])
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
            left, right = args[0], args[1]
            # Keep the currency operand first, including rate_array * money.
            if ufunc is np.multiply and not isinstance(inputs[0], FractionalArray):
                left, right = right, left
            return _evaluate(
                ufunc,
                left,
                right,
                result,
                both_views=isinstance(inputs[0], FractionalArray)
                and isinstance(inputs[1], FractionalArray),
            ).view(FractionalArray)
        return result


def as_plain(value: _Value) -> _Value:
    """Remove arithmetic dispatch before storing a value or calling NumPy."""
    return (
        cast("_Value", np.asarray(value))
        if isinstance(value, FractionalArray)
        else value
    )


def sum_by_group(ids: np.ndarray, amounts: np.ndarray, count: int) -> np.ndarray:
    """Accumulate currency units per group, falling back independently.

    Bounding the sum of absolute numerators covers every partial sum even
    when large positive and negative entries cancel. One unsupported member
    invalidates only its own group.
    """
    values = np.asarray(amounts)
    with np.errstate(all="ignore"):
        units, valid = _units(values, _PERIOD_SCALE)
        bounds = np.bincount(
            ids, weights=np.where(valid, np.abs(units), np.inf), minlength=count
        )
        safe = bounds < _MAX_INTEGER
        totals = np.bincount(ids, weights=np.where(valid, units, 0), minlength=count)
        totals = totals / _PERIOD_SCALE
    if not np.all(safe):
        ordinary = np.bincount(ids, weights=values, minlength=count)
        np.copyto(totals, ordinary, where=~safe)
    return totals.view(FractionalArray)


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
