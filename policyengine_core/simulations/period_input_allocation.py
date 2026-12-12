"""Allocate entity-form flow inputs in the units of their stored dtype."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

import numpy as np

_FLOAT_PAIR_WIDTH = 2


@dataclass(frozen=True)
class _FloatGrid:
    """Express binary floats as integers in units of the smallest subnormal."""

    dtype: np.dtype
    exponent: int
    precision: int
    limit: int

    def encode(self, value: np.floating) -> int:
        """Convert a finite stored float to exact ticks."""
        numerator, denominator = value.as_integer_ratio()
        return (numerator << -self.exponent) // denominator

    def spacing(self, magnitude: int) -> int:
        """Return the tick spacing at this magnitude."""
        return 1 << max(0, magnitude.bit_length() - self.precision)

    def decode(self, value: int) -> np.floating:
        """Convert representable ticks back to a stored float."""
        shift = self.spacing(abs(value)).bit_length() - 1
        return np.ldexp(self.dtype.type(value >> shift), self.exponent + shift)

    def neighbours(self, value: int) -> tuple[int, int]:
        """Return the nearest ticks on either side, within the storage bounds."""
        step = self.spacing(abs(value))
        low = (value // step) * step
        high = -((-value) // step) * step
        return max(-self.limit, low), min(self.limit, high)


def _float_grid(dtype: np.dtype) -> _FloatGrid:
    info = np.finfo(dtype)
    precision = int(info.nmant) + 1
    exponent = int(info.minexp) - (precision - 1)
    limit = ((1 << precision) - 1) << (int(info.maxexp) - 1 - int(info.minexp))
    return _FloatGrid(dtype, exponent, precision, limit)


@dataclass(frozen=True)
class _Change:
    """A span total: fixed difference plus the change in free offsets."""

    left: int
    right: int
    fixed: int
    width: int

    def amount(self, offsets: list[int]) -> int:
        """Return the span total for the proposed offsets."""
        return self.fixed + offsets[self.right] - offsets[self.left]


def _window_changes(
    windows: list[tuple[int, int]], totals: list[int]
) -> tuple[list[_Change], int] | None:
    boundaries = sorted({edge for window in windows for edge in window})
    positions = {boundary: index for index, boundary in enumerate(boundaries)}
    neighbours: list[list[tuple[int, int]]] = [[] for _ in boundaries]
    for (start, end), total in zip(windows, totals, strict=True):
        left, right = positions[start], positions[end]
        neighbours[left].append((right, total))
        neighbours[right].append((left, -total))

    # Each connected set of boundaries has one unknown offset. The traversal
    # computes all differences within that set and checks every supplied edge.
    components = [-1] * len(boundaries)
    cumulative = [0] * len(boundaries)
    count = 0
    for first, component in enumerate(components):
        if component != -1:
            continue
        components[first] = count
        pending = [first]
        while pending:
            left = pending.pop()
            for right, total in neighbours[left]:
                target = cumulative[left] + total
                if components[right] == -1:
                    components[right] = count
                    cumulative[right] = target
                    pending.append(right)
                elif cumulative[right] != target:
                    return None
        count += 1

    widths = [right - left for left, right in pairwise(boundaries)]
    changes = [
        _Change(
            components[i], components[i + 1], cumulative[i + 1] - cumulative[i], width
        )
        for i, width in enumerate(widths)
    ]
    return changes, count


def _balanced_offsets(changes: list[_Change], count: int) -> list[int]:
    if count == 1:
        return [0]
    # Least squares only proposes a balanced allocation. Everything that
    # determines feasibility below uses integer ticks.
    scale = 1 << max(0, max(abs(c.fixed).bit_length() for c in changes) - 50)
    steps = np.zeros((len(changes), count))
    targets = np.zeros(len(changes))
    for i, change in enumerate(changes):
        weight = 1 / np.sqrt(change.width)
        steps[i, change.left] -= weight
        steps[i, change.right] += weight
        targets[i] = -(change.fixed / scale) * weight
    try:
        offsets = np.linalg.lstsq(steps, targets, rcond=None)[0]
    except np.linalg.LinAlgError:
        return [0] * count
    return [round(Fraction(float(offset)) * scale) for offset in offsets]


def _uniform_float_offsets(
    changes: list[_Change], count: int, grid: _FloatGrid
) -> list[int] | None:
    # The spans visit the components in boundary order. Offsets cancel along
    # a closed walk, so divide the exact remainder before approximating in
    # binary64. Revisiting a component must assign it the same offset.
    free = [change for change in changes if change.left != change.right]
    if not free or free[0].left != free[-1].right:
        return None
    total = sum(change.fixed for change in free)
    width = sum(change.width for change in free)
    share, remainder = divmod(total, width)
    if remainder or abs(share) > grid.limit or share % grid.spacing(abs(share)):
        return None
    offsets = {free[0].left: 0}
    for change in free:
        target = offsets[change.left] + share * change.width - change.fixed
        if offsets.setdefault(change.right, target) != target:
            return None
    return [offsets[component] for component in range(count)]


def _bounded_offsets(
    changes: list[_Change], bounds: list[tuple[int, int]], offsets: list[int]
) -> list[int] | None:
    """Solve integer difference inequalities or detect a negative cycle."""
    offsets = offsets.copy()
    for _ in offsets:
        updated = False
        for change, (low, high) in zip(changes, bounds, strict=True):
            if low > high:
                return None
            amount = change.amount(offsets)
            if amount > high:
                offsets[change.right] -= amount - high
                updated = True
            elif amount < low:
                offsets[change.left] -= low - amount
                updated = True
        if not updated:
            return offsets
    return None


def _integer_amounts(
    changes: list[_Change], offsets: list[int], dtype: np.dtype
) -> list[int] | None:
    info = np.iinfo(dtype)
    minimum, maximum = int(info.min), int(info.max)
    bounds = [(minimum * c.width, maximum * c.width) for c in changes]
    feasible = _bounded_offsets(changes, bounds, offsets)
    if feasible is None:
        return None
    result = []
    for change in changes:
        share, remainder = divmod(change.amount(feasible), change.width)
        result.extend([share + 1] * remainder + [share] * (change.width - remainder))
    return result


def _split_float_span(total: int, width: int, grid: _FloatGrid) -> list[int] | None:
    if abs(total) > grid.limit * width:
        return None
    low, high = grid.neighbours(total // width)
    if low == high and low * width != total and low < grid.limit:
        # The mean lies strictly above an exactly representable floor.
        _, high = grid.neighbours(low + 1)
    if low == high:
        return [low] * width if low * width == total else None
    count, remainder = divmod(total - low * width, high - low)
    if remainder == 0 and 0 <= count <= width:
        return [high] * count + [low] * (width - count)
    # Large cancellation can require a residual with several separated
    # groups of significant bits. Try placing them in separate buckets.
    remaining = total
    parts = []
    for _ in range(width):
        if remaining == 0:
            return parts + [0] * (width - len(parts))
        clamped = min(max(remaining, -grid.limit), grid.limit)
        part = min(grid.neighbours(clamped), key=lambda value: abs(value - remaining))
        parts.append(part)
        remaining -= part
    if remaining == 0:
        return parts
    return _two_float_parts(total, grid) if width == _FLOAT_PAIR_WIDTH else None


def _float_bands(grid: _FloatGrid) -> list[tuple[int, int, int]]:
    mantissa = (1 << grid.precision) - 1
    first_normal = 1 << (grid.precision - 1)
    shifts = grid.limit.bit_length() - grid.precision
    positive = [
        (first_normal << shift, mantissa << shift, 1 << shift)
        for shift in range(1, shifts + 1)
    ]
    negative = [(-high, -low, step) for low, high, step in reversed(positive)]
    return [*negative, (-mantissa, mantissa, 1), *positive]


def _two_float_parts(total: int, grid: _FloatGrid) -> list[int] | None:
    """Intersect the binades for x with the reflected binades for total - x."""
    bands = _float_bands(grid)
    reflected = [(total - hi, total - lo, step) for lo, hi, step in reversed(bands)]
    i = j = 0
    while i < len(bands) and j < len(reflected):
        left, right, step = bands[i]
        other_left, other_right, other_step = reflected[j]
        # Each band is a multiple of a power of two. Their shared residue
        # exists precisely when the smaller spacing divides the total.
        if total % min(step, other_step) == 0:
            stride = max(step, other_step)
            residue = total % other_step if other_step > step else 0
            lower = max(left, other_left)
            amount = lower + (residue - lower) % stride
            if amount <= min(right, other_right):
                return [amount, total - amount]
        if right < other_right:
            i += 1
        else:
            j += 1
    return None


def _split_float_spans(
    changes: list[_Change], offsets: list[int], grid: _FloatGrid
) -> list[int] | None:
    result = []
    for change in changes:
        parts = _split_float_span(change.amount(offsets), change.width, grid)
        if parts is None:
            return None
        result.extend(parts)
    return result


def _crossing_float_amounts(
    windows: list[tuple[int, int]], totals: list[int]
) -> list[int] | None:
    # A pair of crossing windows has a private bucket at each end. When the
    # balanced proposal does not fit, put each total in its private bucket and
    # leave the intersection at zero. Both totals already fit the storage dtype.
    match windows:
        case [(left, overlap_end), (overlap_start, right)] if (
            left < overlap_start < overlap_end < right
        ):
            amounts = [0] * (right - left)
            amounts[0], amounts[-1] = totals
            return amounts
        case _:
            return None


def _elementary_changes(changes: list[_Change], count: int) -> list[_Change]:
    result = []
    for change in changes:
        left = change.left
        for right in range(count, count + change.width - 1):
            result.append(_Change(left, right, 0, 1))
            left = right
        count += change.width - 1
        result.append(_Change(left, change.right, change.fixed, 1))
    return result


def _off_grid_edge(
    changes: list[_Change], offsets: list[int], grid: _FloatGrid
) -> int | None:
    for index, change in enumerate(changes):
        amount = change.amount(offsets)
        low, high = grid.neighbours(amount)
        if low != high:
            return index
    return None


def _search_float_amounts(
    changes: list[_Change], count: int, grid: _FloatGrid
) -> list[int] | None:
    # Bounded difference constraints give exact integer feasibility at each
    # node. Bisect the domain of an off-grid edge instead of splitting at the
    # witness. A path through the search now halves that edge's tick range at
    # every refinement, even if successive witnesses are one float apart.
    edges = _elementary_changes(changes, count)
    size = count + sum(change.width - 1 for change in changes)
    bounds = [(-grid.limit, grid.limit)] * len(edges)
    start = [0] * size
    # Each stack entry changes one bound. A restore entry runs after both
    # children have been tried, so descendants need no copy of the bounds.
    pending = [(0, bounds[0], True)]
    while pending:
        index, interval, visit = pending.pop()
        bounds[index] = interval
        if not visit:
            continue
        offsets = _bounded_offsets(edges, bounds, start)
        if offsets is None:
            continue
        start = offsets
        index = _off_grid_edge(edges, offsets, grid)
        if index is None:
            return [edge.amount(offsets) for edge in edges]
        minimum, maximum = bounds[index]
        midpoint = (minimum + maximum) // 2
        low, _ = grid.neighbours(midpoint)
        _, high = grid.neighbours(midpoint + 1)
        children = [(minimum, low), (high, maximum)]
        # Try the interval nearest zero first; cancellation often leaves
        # one small term alongside several large ones.
        pending.append((index, (minimum, maximum), False))
        children.sort(key=lambda item: min(map(abs, item)), reverse=True)
        pending.extend((index, child, True) for child in children)
    return None


def _finite_amounts(
    windows: list[tuple[int, int]], totals: np.ndarray
) -> np.ndarray | None:
    integer = np.issubdtype(totals.dtype, np.integer)
    grid = None if integer else _float_grid(totals.dtype)
    exact = [int(value) if grid is None else grid.encode(value) for value in totals]
    graph = _window_changes(windows, exact)
    if graph is None:
        return None
    changes, count = graph
    offsets = None if grid is None else _uniform_float_offsets(changes, count, grid)
    if offsets is None:
        offsets = _balanced_offsets(changes, count)
    if grid is None:
        amounts = _integer_amounts(changes, offsets, totals.dtype)
        return None if amounts is None else np.array(amounts, dtype=totals.dtype)
    for change in changes:
        if (
            change.left == change.right
            and change.width <= _FLOAT_PAIR_WIDTH
            and _split_float_span(change.fixed, change.width, grid) is None
        ):
            return None
    amounts = _split_float_spans(changes, offsets, grid)
    if amounts is None and count > 1:
        amounts = _split_float_spans(changes, [0] * count, grid)
    if amounts is None:
        amounts = _crossing_float_amounts(windows, exact)
    if amounts is None:
        amounts = _search_float_amounts(changes, count, grid)
    if amounts is None:
        return None
    return np.array([grid.decode(value) for value in amounts], dtype=totals.dtype)


def _finite_runs(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return slices of sorted windows whose covered buckets are contiguous."""
    runs: list[tuple[int, int]] = []
    end = 0
    for i, (left, right) in enumerate(windows):
        if not runs or left > end:
            runs.append((i, i + 1))
        else:
            runs[-1] = (runs[-1][0], i + 1)
        end = max(end, right)
    return runs


def _nonfinite_amounts(
    windows: list[tuple[int, int]], totals: np.ndarray, size: int
) -> np.ndarray | None:
    # An infinity can only be stored where all covering declarations have
    # its sign. A finite declaration cannot coexist with it in a sum.
    result = np.zeros(size, dtype=totals.dtype)
    signs = [set() for _ in range(size)]
    for (left, right), total in zip(windows, totals, strict=True):
        sign = 0 if np.isfinite(total) else int(np.sign(total))
        for index in range(left, right):
            signs[index].add(sign)
    for index, covering in enumerate(signs):
        if covering == {1}:
            result[index] = np.inf
        elif covering == {-1}:
            result[index] = -np.inf

    finite = np.isfinite(totals)
    finite_windows = [
        window for window, keep in zip(windows, finite, strict=True) if keep
    ]
    finite_totals = totals[finite]
    for first, stop in _finite_runs(finite_windows):
        run = finite_windows[first:stop]
        values = _finite_amounts(run, finite_totals[first:stop])
        if values is None:
            return None
        result[run[0][0] : max(right for _, right in run)] = values
    return result


def _conserves(
    amounts: np.ndarray, windows: list[tuple[int, int]], totals: np.ndarray
) -> bool:
    integer = np.issubdtype(totals.dtype, np.integer)
    grid = None if integer else _float_grid(totals.dtype)
    # Validate the actual typed array that will be written, independently of
    # which allocation path proposed it.
    for (left, right), total in zip(windows, totals, strict=True):
        span = amounts[left:right]
        if grid is None:
            matches = sum(map(int, span)) == int(total)
        elif np.isfinite(total):
            matches = np.isfinite(span).all() and sum(
                map(grid.encode, span)
            ) == grid.encode(total)
        elif np.isposinf(total):
            matches = np.isposinf(span).any() and not np.isneginf(span).any()
        else:
            matches = np.isneginf(span).any() and not np.isposinf(span).any()
        if not matches:
            return False
    return True


def allocate_period_amounts(
    variable: str, windows: list[tuple[int, int]], totals: np.ndarray
) -> np.ndarray:
    """Allocate one entity's connected, sorted windows in storage precision."""
    start = windows[0][0]
    end = max(right for _, right in windows)
    windows = [(left - start, right - start) for left, right in windows]
    if np.isfinite(totals).all():
        amounts = _finite_amounts(windows, totals)
    else:
        amounts = _nonfinite_amounts(windows, totals, end - start)
    if amounts is not None:
        for (left, right), total in zip(windows, totals, strict=True):
            if right - left == 1:
                # The exact tick for either signed zero is zero; keep the
                # supplied scalar itself when we write that elementary input.
                amounts[left] = total
        if _conserves(amounts, windows, totals):
            return amounts
    message = (
        f"Inconsistent input: overlapping totals for variable {variable} "
        "cannot all be satisfied in its storage dtype."
    )
    raise ValueError(message)
