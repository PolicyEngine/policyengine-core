"""Counters for caches and formulas, kept only while counting is on.

``Simulation.count_calculations`` turns counting on for a simulation and its
branches (the current-law copy among them, unless the block is opened on a
branch), and yields a :class:`CalculationCounts`.
While no block is open, each counted place in a calculation reads one
attribute that is ``None`` (``Simulation._calculation_counts``, read with
``getattr`` and a default, for stand-ins that do not inherit it) or one
attribute that is ``0`` (``calculation_count_state.open_blocks`` here) and
does nothing else. No
array is kept: the counts hold numbers only.

Figures are kept per branch path: the branch names from the outermost
simulation down to the branch, so that branches of one name made from
different simulations (a reform simulation and its current-law copy, say)
are kept apart.

Times come from ``time.perf_counter_ns``. Each thread keeps a list of the
counted calculations and formula runs it is in, innermost last, so a
formula's own time can leave out the calculations it runs, and a lookup in a
parameter cache, which belongs to a tax-benefit system rather than to a
simulation, can be counted for the calculation that made it.
"""

from __future__ import annotations

import threading
import time
import tracemalloc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from policyengine_core.periods import helpers

if TYPE_CHECKING:
    from policyengine_core.periods import Period
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.variables import Variable

# A branch, as the branch names from the outermost simulation it was
# branched from down to its own.
BranchPath = tuple[str, ...]

COMPUTED_VALUES = "computed_values"
STORED_VALUES = "stored_values"
RETRY_RESULTS = "retry_results"
SYSTEM_PARAMETERS_AT_DATE = "system_parameters_at_date"
PARAMETER_NODE_AT_DATE = "parameter_node_at_date"


@dataclass
class _CalculationCountState:
    """The counting blocks open in this process.

    ``open_blocks`` is how many are open. The parameter caches check it before
    looking for the calculation a lookup belongs to. ``peak_memory_blocks`` is
    how many of them measure peak memory, and ``started_tracemalloc`` whether
    they started ``tracemalloc``, so the last of them to end stops it.
    """

    open_blocks: int = 0
    peak_memory_blocks: int = 0
    started_tracemalloc: bool = False


calculation_count_state = _CalculationCountState()

# Guards ``calculation_count_state`` and the starting and stopping of
# ``tracemalloc``.
_blocks_lock = threading.Lock()

# Per thread: ``stack``, the counted calculations and formula runs in
# progress, innermost last.
_in_progress = threading.local()


def _period_parsing_caches() -> dict[str, Any]:
    """Return the ``lru_cache`` functions of ``periods.helpers``, keyed by name."""
    return {
        "instant_from_string": helpers._instant_from_string,
        "parse_simple_period": helpers._parse_simple_period,
        "period_from_string": helpers._period_from_string,
    }


def _period_cache_figures() -> dict[str, tuple[int, int]]:
    """(hits, misses) of each period-parsing cache so far."""
    figures = {}
    for name, function in _period_parsing_caches().items():
        info = function.cache_info()
        figures[name] = (info.hits, info.misses)
    return figures


def _branch_path(simulation: Simulation) -> BranchPath:
    """Return the branch names from the outermost simulation down to ``simulation``.

    The path starts at the outermost simulation ``simulation`` was branched from
    (through ``parent_branch``) and ends with ``simulation``'s own branch name.
    """
    names = [simulation.branch_name]
    seen = {id(simulation)}
    parent = getattr(simulation, "parent_branch", None)
    while parent is not None and id(parent) not in seen:
        seen.add(id(parent))
        names.append(parent.branch_name)
        parent = getattr(parent, "parent_branch", None)
    names.reverse()
    return tuple(names)


def _stack() -> list[_InProgress]:
    stack = getattr(_in_progress, "stack", None)
    if stack is None:
        stack = _in_progress.stack = []
    return stack


def _remove(entry: _InProgress) -> list[_InProgress]:
    """Take ``entry``, and anything left above it, off this thread's stack."""
    stack = _stack()
    for index in range(len(stack) - 1, -1, -1):
        if stack[index] is entry:
            del stack[index:]
            break
    return stack


def count_parameter_cache(cache: str, *, hit: bool) -> None:
    """Count a parameter-cache lookup for this thread's innermost counted calculation.

    A lookup made outside any counted calculation is not counted.
    """
    stack = getattr(_in_progress, "stack", None)
    if stack:
        entry = stack[-1]
        entry.counts._add_cache_lookup(cache, entry.branch, hit=hit)


class _InProgress:
    """A counted calculation or formula run in progress in this thread."""

    __slots__ = (
        "branch",
        "counts",
        "memory_at_start",
        "nested_ns",
        "peak_before_start",
        "peak_seen",
        "started",
    )

    def __init__(self, counts: CalculationCounts, branch: BranchPath) -> None:
        self.counts = counts
        self.branch = branch
        # Time spent in counted calculations run from inside this one.
        self.nested_ns = 0
        # Set only for a formula run whose peak memory is measured.
        self.memory_at_start: int | None = None
        self.peak_before_start = 0
        self.peak_seen = 0
        self.started = time.perf_counter_ns()


class _Totals:
    """Figures for one variable, period and branch."""

    __slots__ = (
        "calculation_ns",
        "calculations",
        "formula_ns",
        "formula_runs",
        "peak_bytes",
    )

    def __init__(self) -> None:
        self.calculations = 0
        self.calculation_ns = 0
        self.formula_runs = 0
        self.formula_ns = 0
        self.peak_bytes: int | None = None

    def _copy(self) -> _Totals:
        copied = _Totals()
        for name in self.__slots__:
            setattr(copied, name, getattr(self, name))
        return copied


class CalculationCounts:
    """What a simulation calculated, and how its caches answered, while counted.

    Yielded by ``Simulation.count_calculations``, which describes the figures.
    Read them with :meth:`to_dict`, during the block or after it.
    """

    def __init__(self, *, peak_memory: bool = False) -> None:
        self._peak_memory = peak_memory
        self._lock = threading.Lock()
        self._totals: dict[tuple[str, Period | None, BranchPath], _Totals] = {}
        self._cache_lookups: dict[tuple[str, BranchPath], list[int]] = {}
        self._period_caches_at_start: dict[str, tuple[int, int]] = {}
        self._period_caches_at_end: dict[str, tuple[int, int]] | None = None
        self._finished = False

    # A pickled or copied report keeps its figures but counts nothing: the
    # copy of a simulation that held it is not the simulation being counted.
    def __getstate__(self) -> dict[str, Any]:
        # The figures are copied under the lock, so a copy (``copy.copy``
        # included) keeps the figures it had and shares nothing that the
        # block goes on adding to.
        with self._lock:
            state = self.__dict__.copy()
            state["_totals"] = {
                key: totals._copy() for key, totals in self._totals.items()
            }
            state["_cache_lookups"] = {
                key: list(figures) for key, figures in self._cache_lookups.items()
            }
        del state["_lock"]
        if state["_period_caches_at_end"] is None:
            # Copied during the block: the period caches' figures so far.
            state["_period_caches_at_end"] = _period_cache_figures()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
        if self._period_caches_at_end is None:
            self._period_caches_at_end = self._period_caches_at_start
        self._finished = True

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        """Return the figures so far, as lists of records of plain values.

        ``formulas`` has one record per variable, period and branch that
        was calculated or ran a formula: ``variable``, ``period`` (as
        written by ``str``), ``branch`` (the branch's name),
        ``parent_branches`` (the names of the simulations it was branched
        from, outermost first; empty for a simulation not branched from
        another), ``calculations``, ``calculation_seconds``,
        ``formula_runs``, ``formula_seconds`` and, when peak memory is
        counted, ``peak_bytes`` (the highest over the record's formula
        runs; ``None`` for a variable that ran no formula). ``caches`` has one record
        per cache and branch:
        ``cache``, ``branch``, ``parent_branches`` (both ``None`` for the
        period-parsing caches, which serve the whole process), ``hits`` and
        ``misses``.
        """
        with self._lock:
            formulas = []
            for (variable, period, branch), totals in self._totals.items():
                record = {
                    "variable": variable,
                    "period": None if period is None else str(period),
                    "branch": branch[-1],
                    "parent_branches": list(branch[:-1]),
                    "calculations": totals.calculations,
                    "calculation_seconds": totals.calculation_ns / 1e9,
                    "formula_runs": totals.formula_runs,
                    "formula_seconds": totals.formula_ns / 1e9,
                }
                if self._peak_memory:
                    record["peak_bytes"] = totals.peak_bytes
                formulas.append(record)
            caches = [
                {
                    "cache": cache,
                    "branch": branch[-1],
                    "parent_branches": list(branch[:-1]),
                    "hits": hits,
                    "misses": misses,
                }
                for (cache, branch), (hits, misses) in self._cache_lookups.items()
            ]
        caches.extend(self._period_cache_records())
        return {"formulas": formulas, "caches": caches}

    def _period_cache_records(self) -> list[dict[str, Any]]:
        at_start = self._period_caches_at_start
        at_end = self._period_caches_at_end
        if at_end is None:
            at_end = _period_cache_figures()
        records = []
        for name, (hits_at_start, misses_at_start) in at_start.items():
            hits, misses = at_end[name]
            # A cache cleared during the block reports what it counted since
            # it was cleared. One that, after clearing, passed its starting
            # figures can't be told from one never cleared, and is reported
            # as the difference, too low.
            if hits >= hits_at_start and misses >= misses_at_start:
                hits -= hits_at_start
                misses -= misses_at_start
            records.append(
                {
                    "cache": name,
                    "branch": None,
                    "parent_branches": None,
                    "hits": hits,
                    "misses": misses,
                }
            )
        return records

    # ----- Start and end of the block ----- #

    def _start(self) -> None:
        """Start counting.

        If this raises, ``calculation_count_state.open_blocks`` is left as it was.
        """
        state = calculation_count_state
        self._period_caches_at_start = _period_cache_figures()
        with _blocks_lock:
            if self._peak_memory:
                if state.peak_memory_blocks == 0 and not tracemalloc.is_tracing():
                    tracemalloc.start()
                    state.started_tracemalloc = True
                state.peak_memory_blocks += 1
            state.open_blocks += 1

    def _finish(self) -> None:
        state = calculation_count_state
        self._period_caches_at_end = _period_cache_figures()
        # Under the lock: a figure being added now is either in the report
        # read after the block, or not added at all.
        with self._lock:
            self._finished = True
        with _blocks_lock:
            state.open_blocks -= 1
            if self._peak_memory:
                state.peak_memory_blocks -= 1
                if state.peak_memory_blocks == 0 and state.started_tracemalloc:
                    tracemalloc.stop()
                    state.started_tracemalloc = False

    # ----- What the counted places in a calculation call ----- #

    def _is_finished_for(self, simulation: Simulation) -> bool:
        """Return whether the block has ended.

        A simulation still holding the counts then (one not reached at the end
        of the block, such as a branch of a read-only simulation) lets go of
        them.
        """
        if self._finished:
            if simulation.__dict__.get("_calculation_counts") is self:
                simulation.__dict__.pop("_calculation_counts", None)
            return True
        return False

    def _count_cache(self, simulation: Simulation, cache: str, *, hit: bool) -> None:
        if not self._is_finished_for(simulation):
            self._add_cache_lookup(cache, _branch_path(simulation), hit=hit)

    def _add_cache_lookup(self, cache: str, branch: BranchPath, *, hit: bool) -> None:
        if self._finished:
            return
        with self._lock:
            if self._finished:
                return
            figures = self._cache_lookups.get((cache, branch))
            if figures is None:
                figures = self._cache_lookups[(cache, branch)] = [0, 0]
            figures[0 if hit else 1] += 1

    def _totals_for(
        self, variable: str, period: Period | None, branch: BranchPath
    ) -> _Totals:
        """Return the totals for a variable, period and branch, adding them if missing.

        Called with ``_lock`` held.
        """
        key = (variable, period, branch)
        totals = self._totals.get(key)
        if totals is None:
            totals = self._totals[key] = _Totals()
        return totals

    def _start_calculation(self, simulation: Simulation) -> _InProgress | None:
        if self._is_finished_for(simulation):
            return None
        entry = _InProgress(self, _branch_path(simulation))
        _stack().append(entry)
        return entry

    def _end_calculation(
        self, entry: _InProgress, variable: str, period: Period | None
    ) -> None:
        elapsed = time.perf_counter_ns() - entry.started
        stack = _remove(entry)
        if stack:
            stack[-1].nested_ns += elapsed
        with self._lock:
            # Still running in another thread when the block ended.
            if self._finished:
                return
            totals = self._totals_for(variable, period, entry.branch)
            totals.calculations += 1
            totals.calculation_ns += elapsed

    def _start_formula(
        self, simulation: Simulation, variable: Variable, period: Period
    ) -> _InProgress | None:
        """Begin timing a formula run, or return ``None`` if nothing is timed.

        Nothing is timed when the block has ended, or when nothing runs: the
        variable has no formula for the period, and nothing to add or subtract
        (as for the tracer's ``record_formula_run``).
        """
        if self._is_finished_for(simulation):
            return None
        if (
            variable.get_formula(period) is None
            and not variable.adds
            and not variable.subtracts
        ):
            return None
        entry = _InProgress(self, _branch_path(simulation))
        if self._peak_memory and tracemalloc.is_tracing():
            memory_now, peak_so_far = tracemalloc.get_traced_memory()
            # ``reset_peak`` serves every formula run measured at once: the
            # peak reached before it is passed to the enclosing ones when
            # this run ends.
            entry.memory_at_start = memory_now
            entry.peak_before_start = peak_so_far
            tracemalloc.reset_peak()
        _stack().append(entry)
        entry.started = time.perf_counter_ns()
        return entry

    def _end_formula(
        self, entry: _InProgress, variable: str, period: Period | None
    ) -> None:
        elapsed = time.perf_counter_ns() - entry.started
        peak = None
        peak_bytes = None
        memory_at_start = entry.memory_at_start
        if memory_at_start is not None and tracemalloc.is_tracing():
            # The peak since the last reset, or one seen before a formula run
            # from inside this one reset it.
            peak = max(tracemalloc.get_traced_memory()[1], entry.peak_seen)
            peak_bytes = max(0, peak - memory_at_start)
        stack = _remove(entry)
        if stack:
            stack[-1].nested_ns += elapsed
            if peak is not None:
                for enclosing in reversed(stack):
                    if enclosing.memory_at_start is not None:
                        enclosing.peak_seen = max(
                            enclosing.peak_seen, entry.peak_before_start, peak
                        )
                        break
        with self._lock:
            if self._finished:
                return
            totals = self._totals_for(variable, period, entry.branch)
            totals.formula_runs += 1
            totals.formula_ns += max(0, elapsed - entry.nested_ns)
            if peak_bytes is not None and (
                totals.peak_bytes is None or peak_bytes > totals.peak_bytes
            ):
                totals.peak_bytes = peak_bytes
