"""What a calculation's frame records when it runs in a copied context or a division.

A formula runs again when something it read has changed since, and its result
isn't kept until a run reads nothing old. Its calculation's frame holds what
that needs (``policyengine_core.simulations._frames``). These tests check that
the frame holds the same when the formula calculates in its own simulation from
a worker thread, started with a copy of its context, as when it calculates
there directly; and when it reads a branch with ``calculate_divide`` over a
year as when it reads it with ``calculate``.
"""

from __future__ import annotations

import contextvars
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.simulations import SimulationBuilder
from tests.fixtures.branch_input_invalidation import (
    _one_person_system,
    _yearly_variable,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from policyengine_core.simulations import Simulation

YEAR_2020 = periods.period("2020")


def _in_a_thread(calculate: Callable[[], Any]) -> Any:
    """Return what ``calculate`` gives in a thread with a copy of this context."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(contextvars.copy_context().run, calculate).result()


def _directly(calculate: Callable[[], Any]) -> Any:
    return calculate()


CALLS = pytest.mark.parametrize(
    "call", [_directly, _in_a_thread], ids=["directly", "in a thread"]
)


def _with_a_branch(**formulas: Callable) -> Simulation:
    """Build a simulation of these variables, with a branch, ``worker``.

    It also has ``source``, an input of 1, and ``doubled``, twice that.
    """
    variables = {
        "source": None,
        "doubled": lambda person, period: person("source", period) * 2,
        **formulas,
    }
    simulation = SimulationBuilder().build_default_simulation(
        _one_person_system(
            *(_yearly_variable(name, formula) for name, formula in variables.items())
        )
    )
    simulation.set_input("source", YEAR_2020, np.array([1.0]))
    simulation.get_branch("worker")
    return simulation


def _set_source(simulation: Simulation, value: float) -> None:
    simulation.set_input("source", YEAR_2020, np.array([value]))


def _result(simulation: Simulation) -> tuple[list, list | None]:
    """Return what ``result`` gives, and what the simulation then holds for it."""
    calculated = np.asarray(simulation.calculate("result", YEAR_2020))
    stored = simulation.get_array("result", YEAR_2020)
    return calculated.tolist(), None if stored is None else np.asarray(stored).tolist()


@CALLS
def test_calculation_under_a_formula_that_runs_again_is_not_kept(call):
    """The formula changes the branch before and after ``reads_branch`` reads it.

    The first run is out of date from the first change on, so nothing that
    ``reads_branch`` read from the branch may be kept for the second run.
    """

    def reads_branch(person, period):
        return person.simulation.branches["worker"].calculate("source", period)

    def between(person, period):
        return call(lambda: person.simulation.calculate("reads_branch", period))

    def result(person, period):
        worker = person.simulation.branches["worker"]
        first_run = worker.calculate("source", period)[0] == 1
        if first_run:
            _set_source(worker, 2.0)
        value = person.simulation.calculate("between", period)
        if first_run:
            _set_source(worker, 3.0)
        return value

    simulation = _with_a_branch(
        reads_branch=reads_branch, between=between, result=result
    )

    assert _result(simulation) == ([3.0], [3.0])


@CALLS
def test_calculation_that_changes_what_its_formula_read_is_not_kept(call):
    """The formula reads the branch, and ``sets_source`` then changes it.

    So the formula runs again, and ``sets_source`` must run again with it,
    since the formula changes the branch once more after the first run.
    """
    runs = []

    def sets_source(person, period):
        worker = person.simulation.branches["worker"]
        _set_source(worker, 3.0)
        return worker.calculate("doubled", period)

    def result(person, period):
        runs.append(period)
        worker = person.simulation.branches["worker"]
        worker.calculate("source", period)
        call(lambda: person.simulation.calculate("sets_source", period))
        value = worker.calculate("doubled", period)
        if len(runs) == 1:
            _set_source(worker, 5.0)
        return value

    simulation = _with_a_branch(sets_source=sets_source, result=result)

    assert _result(simulation) == ([6.0], [6.0])


@CALLS
def test_formula_hears_what_a_calculation_it_waits_for_read(call):
    """The formula changes the branch that ``branch_doubled`` read, so it runs again.

    Only the number of runs is checked. ``branch_doubled`` itself was kept
    before the change, and a branch's input doesn't drop what its parent keeps,
    so the second run gets the same value.
    """
    runs = []

    def branch_doubled(person, period):
        return person.simulation.branches["worker"].calculate("doubled", period)

    def result(person, period):
        runs.append(period)
        value = call(lambda: person.simulation.calculate("branch_doubled", period))
        if len(runs) == 1:
            _set_source(person.simulation.branches["worker"], 3.0)
        return value

    simulation = _with_a_branch(branch_doubled=branch_doubled, result=result)

    simulation.calculate("result", YEAR_2020)

    assert len(runs) == 2


def test_ended_formula_gets_no_notes_while_its_worker_calculates():
    """The worker's calculation is still running when the formula has ended.

    The simulation then lists no open frame, so a read or a change that code
    elsewhere makes isn't noted for the formula. Such a note could hide an
    older one, and with it that what the worker calculates is out of date.
    """
    started, release = Event(), Event()
    pool = ThreadPoolExecutor(max_workers=1)
    workers = []

    def waits(person, period):
        started.set()
        release.wait(timeout=30)
        return person("source", period)

    def result(person, period):
        run = contextvars.copy_context().run
        workers.append(pool.submit(run, person.simulation.calculate, "waits", period))
        assert started.wait(timeout=30)
        return person("source", period)

    simulation = _with_a_branch(waits=waits, result=result)
    with pool:
        try:
            simulation.calculate("result", YEAR_2020)
            open_frames = set(simulation._open_frames or ())
        finally:
            release.set()

    assert not open_frames
    assert workers[0].result().tolist() == [1.0]


def test_contexts_can_be_copied_one_inside_the_other_many_times():
    """A worker's calculations each run in a context copied in the one before."""
    kept = []

    def step(person, period):
        kept.append(contextvars.copy_context())
        return person("source", YEAR_2020)

    def result(person, period):
        def calculate_steps():
            kept.append(contextvars.copy_context())
            for year in range(2021, 2021 + sys.getrecursionlimit()):
                step_period = periods.period(str(year))
                kept.pop().run(person.simulation.calculate, "step", step_period)

        _in_a_thread(calculate_steps)
        return person("source", period)

    simulation = _with_a_branch(step=step, result=result)

    assert _result(simulation) == ([1.0], [1.0])


@pytest.mark.parametrize("method", ["calculate", "calculate_divide"])
def test_reading_a_value_that_settled_in_another_simulation_runs_once(method):
    """The value's own formula sets an input, so its calculation runs twice.

    The second run settles it before the read returns, so the formula that
    reads it holds nothing old: it runs once, and its result is kept.
    """
    runs = []

    def settles(person, period):
        value = person("doubled", period)
        if person("source", period)[0] != 3:
            _set_source(person.simulation, 3.0)
        return value

    def result(person, period):
        runs.append(period)
        with person.simulation.temporary_branch("temporary") as branch:
            return getattr(branch, method)("settles", period)

    simulation = _with_a_branch(settles=settles, result=result)

    assert _result(simulation) == ([6.0], [6.0])
    assert len(runs) == 1
