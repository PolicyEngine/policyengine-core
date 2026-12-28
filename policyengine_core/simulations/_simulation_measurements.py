"""The part of ``Simulation`` that counts calculations and records their reads."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

from policyengine_core._calculation_counts import CalculationCounts
from policyengine_core.simulations._frames import (
    _count_dependency_recording,
    _simulation_and_branches,
)
from policyengine_core.simulations._simulation_stored_values import _StoredValues
from policyengine_core.tracers.dependency_recorder import (
    DependencyRecorder,
    _start_recording,
    _stop_recording,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.simulations.simulation import Simulation


class _Measurements(_StoredValues):
    """Count calculations, and record what each value was read from."""

    @contextmanager
    def count_calculations(
        self, peak_memory: bool = False
    ) -> Iterator[CalculationCounts]:
        """Count calculations, formula times and cache lookups during a ``with`` block.

        For example::

            with simulation.count_calculations() as counts:
                simulation.calculate("household_net_income", 2026)
            report = counts.to_dict()

        Counted are this simulation, its branches (those it holds when the
        block starts, and those :meth:`get_branch` makes during it, including
        the current-law copy, a branch named ``baseline``), each under its
        branch name and the names of the simulations it was branched from,
        so that branches of one name made from different simulations are
        kept apart. A simulation a country package assigns to ``baseline``
        is counted if it is also held in ``branches`` (as one made with
        :meth:`get_branch` is) when the block starts, or made by
        :meth:`get_branch` during the block. A copy made with :meth:`clone`
        and a pickled or deep-copied simulation are not counted; a shallow
        copy (``copy.copy``) shares the counter, as it shares the
        simulation's other attributes. A block opened on a branch does not
        count the current-law copy the branch reads, which is a branch of
        the simulation it was made from: open the block there to count it.
        A calculation or formula run still running in another thread when
        the block ends adds nothing once it has ended (cache lookups it made
        before then stay counted). Tracing need not be on, and no array is
        kept. Outside a block each counted place costs one check of an
        attribute.

        ``counts.to_dict()`` gives two lists of records, during the block or
        after it:

        - ``formulas``, one per variable, period and branch, with
          ``variable``, ``period``, ``branch`` (its name) and
          ``parent_branches`` (the names of the simulations it was branched
          from, outermost first, ``[]`` for one not branched from another):
          ``calculations`` (calls of :meth:`calculate` not answered by the
          cache of computed values; a calculation that :meth:`calculate`
          runs again after an input change counts once here, and each run
          of its formula counts in ``formula_runs``),
          ``calculation_seconds`` (their time from start to return,
          including the calculations they run and storing the result),
          ``formula_runs`` (runs of a formula, or of ``adds`` and
          ``subtracts``) and ``formula_seconds`` (the time inside those
          runs, without the counted calculations they run in the same
          thread). With
          ``peak_memory``, also ``peak_bytes``: the highest memory
          allocated during a run above what was allocated when it started,
          including the calculations it runs, measured with ``tracemalloc``,
          the highest over the record's runs.
        - ``caches``, one per cache and branch, with ``branch``,
          ``parent_branches``, ``hits`` and ``misses``: ``computed_values``
          (checked first by :meth:`calculate`), ``stored_values`` (the values a holder
          stores), ``retry_results`` (results a calculation that runs again
          may reuse), ``parameter_node_at_date`` and
          ``system_parameters_at_date`` (parameter values at a date, of a
          parameter node and of the whole tax-benefit system, counted for
          the innermost counted calculation running in the thread that reads
          them; the system's are its top node's, so reading them counts for
          both), and the period-parsing caches ``instant_from_string``,
          ``parse_simple_period`` and ``period_from_string``, which serve the
          whole process (``branch`` and ``parent_branches`` are ``None``;
          their figures are the change in ``functools.lru_cache``'s
          ``cache_info()`` during the block, from every thread, and can be
          too low if a cache is cleared during the block).

        Times come from ``time.perf_counter_ns``. Peak memory slows every
        allocation while it is counted, starts ``tracemalloc`` if it is not
        running (and stops it at the end), and calls
        ``tracemalloc.reset_peak``, so it changes the peak another reader
        of ``tracemalloc`` sees. Formula times and peak memory assume
        formulas run in one thread at a time: a calculation another thread
        runs meanwhile is not taken out of a formula's time, and its
        allocations count in a formula's peak.

        Args:
            peak_memory (bool, optional): Whether to count the peak memory
                of each formula run. Defaults to False.

        Yields:
            CalculationCounts: The figures, filled while the block runs.

        Raises:
            RuntimeError: This simulation, or one of its branches, is
                already counted by an open block.

        """
        counted = _simulation_and_branches(cast("Simulation", self))
        for simulation in counted:
            open_counts = simulation.__dict__.get("_calculation_counts")
            if open_counts is not None and not open_counts._finished:
                msg = (
                    "This simulation, or one of its branches, is already "
                    "counted by an open count_calculations block."
                )
                raise RuntimeError(msg)
        counts = CalculationCounts(peak_memory=peak_memory)
        counts._start()
        try:
            for simulation in counted:
                simulation.__dict__["_calculation_counts"] = counts
            yield counts
        finally:
            counts._finish()
            for simulation in (
                _simulation_and_branches(cast("Simulation", self)) + counted
            ):
                if simulation.__dict__.get("_calculation_counts") is counts:
                    simulation.__dict__.pop("_calculation_counts", None)

    @contextmanager
    def record_dependencies(self) -> Iterator[DependencyRecorder]:
        """Record what each value stored during a ``with`` block was calculated from.

        For example::

            with simulation.record_dependencies() as recorder:
                simulation.calculate("household_net_income", 2026)
            record = recorder.record()
            record.save("dependencies.json.gz")

        Recorded are this simulation and its branches: those it holds when
        the block starts, and those :meth:`get_branch` makes during it,
        including the current-law copy (a branch named ``baseline``). For
        each value they store, ``recorder.record()`` (a
        :class:`~policyengine_core.simulations.dependency_record.DependencyRecord`)
        has a key (the branch path of the simulation that stored it, the
        variable and the period) with the keys and parameter paths it was
        calculated from, the declared current-law calls its formula made,
        and the other facts listed on
        :class:`~policyengine_core.simulations.dependency_record.KeyRecord`.
        No array is kept. A read inside :func:`order_only_check` is recorded
        as deciding only the order of calculations.

        For the length of the block each recorded simulation is traced
        (``trace`` is true), and its tracer is a
        :class:`~policyengine_core.tracers.dependency_recorder.RecordingTracer`
        that passes parameter reads to the recorder. Simulations that share a
        tracer outside the block share one inside it, and a branch made
        during the block shares one with the simulation it was branched from
        exactly when it would outside the block, so cycle and spiral checks
        see what they see in an unrecorded run. A recording tracer keeps no
        trees of calculations: computation logs and the tools that read them
        do not work on a recorded simulation. Assigning ``trace`` during the
        block keeps the recording tracer. Afterwards each simulation has the
        ``trace`` and tracer it had when the block started; a branch made
        during the block has those of the simulation it was branched from,
        sharing its tracer where it shared during the block. A ``FullTracer``
        a simulation had is not told of the calculations made during the
        block. The recorder keeps no simulation alive.

        A branch whose name is also that of an ancestor it reads values from
        (``("default", "a", "b", "a")``) stores them under the same name, so
        its reads of the ancestor's values are filed under its own path.

        Calculations are assumed to run in one thread at a time, as for any
        tracer.

        Raises:
            RuntimeError: This simulation, or one of its branches, is already
                recorded by an open block.

        """
        recorded = _simulation_and_branches(cast("Simulation", self))
        for simulation in recorded:
            if simulation.__dict__.get("_dependency_recorder") is not None:
                msg = (
                    "This simulation, or one of its branches, is already "
                    "recorded by an open record_dependencies block."
                )
                raise RuntimeError(msg)
        # The recorder compares other simulations' with it, so it has to exist.
        self._current_law_source()
        recorder = DependencyRecorder()
        _start_recording(recorder)
        _count_dependency_recording(1)
        try:
            for simulation in recorded:
                recorder._note_recorded(
                    simulation, traced=bool(simulation.trace), tracer=simulation.tracer
                )
                simulation.__dict__["_dependency_recorder"] = recorder
                # The setter gives it the recording tracer standing in for
                # the tracer it had.
                simulation.trace = True
            yield recorder
        finally:
            _count_dependency_recording(-1)
            _stop_recording(recorder)
            # The tracer each recording tracer is replaced by: the first
            # simulation that had it decides, and the others share it.
            replaced_by = {}
            # In the order recording reached them: a branch made during the
            # block comes after the simulation it was branched from.
            for simulation, trace, tracer in recorder._recorded_simulations():
                if simulation.__dict__.get("_dependency_recorder") is not recorder:
                    continue
                during = simulation.__dict__.get("tracer")
                del simulation.__dict__["_dependency_recorder"]
                simulation.trace = trace
                if tracer is not None:
                    simulation.tracer = tracer
                elif id(during) in replaced_by:
                    simulation.tracer = replaced_by[id(during)][1]
                replaced_by.setdefault(id(during), (during, simulation.tracer))
            recorder._forget_simulations()
