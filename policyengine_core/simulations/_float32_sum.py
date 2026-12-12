from collections.abc import Iterator
from functools import reduce
from math import ldexp
from operator import add
from typing import TypeGuard, cast

import numpy as np
from numpy.typing import NDArray


_Float32Value = NDArray[np.float32] | np.float32
_Float64Value = NDArray[np.float64] | np.float64
_ExactCells = tuple[NDArray[np.object_], NDArray[np.bool_] | np.bool_]


def _float32_units(value: np.float32 | np.float64) -> int:
    # Finite float32 values and their exact partial sums are multiples of 2**-149.
    return int(ldexp(value, 149))


def _round_float32_units(units: int) -> float:
    # Round in integer space so a float64 midpoint cannot cause double rounding.
    magnitude = abs(units)
    shift = max(0, magnitude.bit_length() - 24)
    quantum = 1 << shift
    significand, remainder = divmod(magnitude, quantum)
    if 2 * remainder > quantum or (2 * remainder == quantum and significand % 2):
        significand += 1
    rounded = ldexp(significand, shift - 149)
    return -rounded if units < 0 else rounded


def _is_native_float32(term: object) -> TypeGuard[_Float32Value]:
    # MaskedArray is an ndarray subclass with NumPy's built-in mask behavior.
    return (
        type(term) in (np.ndarray, np.ma.MaskedArray, np.float32)
        and cast("np.ndarray | np.float32", term).dtype == np.float32
    )


def _track_exact_cells(
    previous: _Float64Value,
    term: _Float32Value,
    result: _Float64Value,
    tracked: _ExactCells | None,
) -> _ExactCells | None:
    before, value, data = np.asarray(previous), np.asarray(term), np.asarray(result)
    # For finite operands, FastTwoSum detects rounding by subtracting
    # the larger-magnitude operand and comparing with the smaller one.
    # An exact sum passes both comparisons, so test both orders.
    with np.errstate(invalid="ignore"):
        lost = (data - before != value) | (data - value != before)
    exact = None
    if tracked is not None:
        exact, active = tracked
        if exact.shape != data.shape:
            exact = np.broadcast_to(exact, data.shape).copy()
            tracked = exact, active
        lost |= active
    if not lost.any():
        return tracked
    lost &= np.isfinite(data) & ~np.ma.getmask(result)
    indices = np.flatnonzero(lost)
    if not indices.size:
        return None

    if exact is None:
        exact = np.full(data.shape, None, dtype=object)
    exact_cells = exact.flat
    before_cells = np.broadcast_to(before, data.shape).flat
    value_cells = np.broadcast_to(value, data.shape).flat
    for index in indices:
        subtotal = exact_cells[index]
        if subtotal is None:
            subtotal = _float32_units(before_cells[index])
        exact_cells[index] = subtotal + _float32_units(value_cells[index])
    return exact, lost


def sum_float32(terms: Iterator[object]) -> object:
    """Sum nonempty terms, rounding native float32 totals once.

    Other terms use the original addition order and may return custom objects.
    """
    first = next(terms)
    if not _is_native_float32(first):
        return reduce(add, terms, add(0, first))

    result = np.float64(0) + first
    # Keep the original prefix in case a later term uses custom arithmetic.
    # A speculative float32 overflow must not interrupt the widened sum.
    with np.errstate(over="ignore", invalid="ignore"):
        legacy = 0 + first
    tracked = None
    for term in terms:
        if not _is_native_float32(term):
            return reduce(add, terms, add(legacy, term))
        with np.errstate(over="ignore", invalid="ignore"):
            legacy = legacy + term
        previous, result = result, result + term
        tracked = _track_exact_cells(previous, term, result, tracked)

    if tracked is not None:
        exact, active = tracked
        data = np.asarray(result)
        exact_cells = exact.flat
        result_cells = data.flat
        for index in np.flatnonzero(active):
            result_cells[index] = _round_float32_units(exact_cells[index])
        if np.isscalar(result):
            result = data[()]
    return result.astype(np.float32)
