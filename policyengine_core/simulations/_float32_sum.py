from functools import reduce
from math import ldexp
from operator import add

import numpy as np


def _float32_units(value):
    # Finite float32 values and their exact partial sums are multiples of 2**-149.
    return int(ldexp(value, 149))


def _round_float32_units(units):
    # Round in integer space so a float64 midpoint cannot cause double rounding.
    magnitude = abs(units)
    shift = max(0, magnitude.bit_length() - 24)
    quantum = 1 << shift
    significand, remainder = divmod(magnitude, quantum)
    if 2 * remainder > quantum or (2 * remainder == quantum and significand % 2):
        significand += 1
    rounded = ldexp(significand, shift - 149)
    return -rounded if units < 0 else rounded


def _is_native_float32(term):
    return (
        type(term) in (np.ndarray, np.ma.MaskedArray, np.float32)
        and term.dtype == np.float32
    )


def sum_float32(terms):
    """Round native float32 totals once, or use the original addition order."""
    first = next(terms)
    if not _is_native_float32(first):
        return reduce(add, terms, 0 + first)

    result = np.float64(0) + first
    # Keep the original prefix in case a later term uses custom arithmetic.
    # A speculative float32 overflow must not interrupt the widened sum.
    with np.errstate(over="ignore", invalid="ignore"):
        legacy = 0 + first
    exact = None
    active = None
    for term in terms:
        if not _is_native_float32(term):
            return reduce(add, terms, legacy + term)
        with np.errstate(over="ignore", invalid="ignore"):
            legacy = legacy + term
        previous, result = result, result + term

        before, value, data = np.asarray(previous), np.asarray(term), np.asarray(result)
        # For finite operands, FastTwoSum detects rounding by subtracting
        # the larger-magnitude operand and comparing with the smaller one.
        # An exact sum passes both comparisons, so test both orders.
        with np.errstate(invalid="ignore"):
            lost = (data - before != value) | (data - value != before)
        if exact is not None:
            if exact.shape != data.shape:
                exact = np.broadcast_to(exact, data.shape).copy()
            lost |= active
        if not lost.any():
            continue
        lost &= np.isfinite(data) & ~np.ma.getmask(result)
        active = lost
        indices = np.flatnonzero(lost)
        if not indices.size:
            exact = None
            continue

        if exact is None:
            exact = np.full(data.shape, None, dtype=object)
        exact_cells = exact.flat
        before = np.broadcast_to(before, data.shape).flat
        value = np.broadcast_to(value, data.shape).flat
        for index in indices:
            subtotal = exact_cells[index]
            if subtotal is None:
                subtotal = _float32_units(before[index])
            exact_cells[index] = subtotal + _float32_units(value[index])

    if exact is not None:
        data = np.asarray(result)
        exact_cells = exact.flat
        result_cells = data.flat
        for index in np.flatnonzero(active):
            result_cells[index] = _round_float32_units(exact_cells[index])
        if np.isscalar(result):
            result = data[()]
    return result.astype(np.float32)
