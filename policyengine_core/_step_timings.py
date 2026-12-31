"""Time each step of building a system, deriving a reform and loading parameters.

``record_step_timings`` returns a ``with`` block. While the block runs, core
records how long each step below takes, wherever it is called from, so the
steps a country package's own constructor calls are recorded too:

- ``TaxBenefitSystem.__init__`` and its steps: loading variables from a
  directory, checking ``defined_for``, loading parameters, applying a reform,
  the parameter operations, adding abolition parameters and reading
  modelled-policy metadata;
- ``TaxBenefitSystem.add_variables``;
- each copy of a parameter tree (``ParameterNode.clone``), such as the ones
  a system makes to apply its reform;
- the parameter operations ``homogenize_parameter_structures``,
  ``propagate_parameter_metadata``, ``interpolate_parameters`` and
  ``uprate_parameters``;
- reform derivation: ``Reform.__init__`` and the reform's ``apply`` it calls,
  ``Reform.modify_parameters`` and its deep copy of the baseline parameters,
  ``TaxBenefitSystem.modify_parameters``, ``TaxBenefitSystem.apply_reform_set``
  and ``TaxBenefitSystem.clone``;
- the system a ``Simulation`` builds when it is given no system, and the
  current-law copy a reform simulation builds when it first needs one.

A step that produces a parameter tree also records the tree's size after the
step. Counting walks the whole tree, so it runs after the step's clocks stop,
and its time is left out of every step and block it ran inside. Steps run
while a tree is counted, such as a copy made when a country package's
``parameters`` attribute is read, are not recorded.

Outside a block, each timed step costs one context-variable read. A block
records the steps run in the thread that opened it, while it is open: steps
run in other threads, or after the block ends in a context copied inside it,
are not recorded.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, ParamSpec, Tuple, TypeVar

_Parameters = ParamSpec("_Parameters")
_Result = TypeVar("_Result")
# Given a step's positional arguments and its result, the parameter tree whose
# size the step records, or None.
_CountedTree = Callable[[tuple[Any, ...], Any], Any]


@dataclass(frozen=True)
class StepTiming:
    """One step a ``record_step_timings`` block recorded.

    Attributes:
        index: The step's position among the block's steps, which are numbered
            in the order they started.
        name: The qualified name of the function or method timed, such as
            ``TaxBenefitSystem.load_parameters`` or ``uprate_parameters``.
        parent_index: The ``index`` of the step this one ran inside, or None
            for a step that ran directly inside the block. Match it against
            other steps' ``index``: it is also the step's position in
            ``StepTimings.steps`` only when no step was still running when
            the block ended.
        wall_seconds: Elapsed seconds by the monotonic clock
            (``time.perf_counter``), less the time spent counting the
            parameter trees of steps inside this one.
        cpu_seconds: CPU seconds the whole process used during the step
            (``time.process_time``), less the same counting.
        completed: False when the step raised an exception.
        counts: For a step that produces a parameter tree, the tree's size
            after the step: ``parameter_nodes`` (every item that holds other
            items, the top of the tree included: nodes, scales and scale
            brackets), ``parameters`` and ``values`` (the parameters' dated
            values). None for other steps, for a step that raised, and for a
            tree that could not be counted. Because it is a dictionary, a
            ``StepTiming`` with counts cannot be hashed.

    """

    index: int
    name: str
    parent_index: int | None
    wall_seconds: float
    cpu_seconds: float
    completed: bool
    counts: dict[str, int] | None


class StepTimings:
    """The steps a ``record_step_timings`` block recorded.

    Read it after the block ends: ``wall_seconds``, ``cpu_seconds`` and
    ``untimed_wall_seconds`` are None until then, and a step still running
    is not listed.

    Attributes:
        wall_seconds: Elapsed seconds of the whole block by the monotonic
            clock, less the time spent counting parameter trees.
        cpu_seconds: CPU seconds the process used during the block, less the
            same counting.
        counting_wall_seconds: Elapsed seconds spent counting parameter trees,
            left out of every other figure.

    """

    def __init__(self) -> None:
        # Each step's place is taken when it starts and filled when it ends.
        self._entries: list[StepTiming | None] = []
        self.wall_seconds: float | None = None
        self.cpu_seconds: float | None = None
        self.counting_wall_seconds: float = 0.0

    @property
    def steps(self) -> tuple[StepTiming, ...]:
        """The steps that have ended, in the order they started."""
        return tuple(entry for entry in self._entries if entry is not None)

    @property
    def untimed_wall_seconds(self) -> float | None:
        """Elapsed seconds of the block spent outside every timed step.

        For a country package's constructor, this includes the package's own
        steps that core does not time.
        """
        if self.wall_seconds is None:
            return None
        return self.wall_seconds - sum(
            step.wall_seconds for step in self.steps if step.parent_index is None
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain values, ready to write as JSON."""
        return {
            "wall_seconds": self.wall_seconds,
            "cpu_seconds": self.cpu_seconds,
            "untimed_wall_seconds": self.untimed_wall_seconds,
            "counting_wall_seconds": self.counting_wall_seconds,
            "steps": [asdict(step) for step in self.steps],
        }


class _OpenStep:
    """A step that has started and not yet ended, in one block."""

    __slots__ = (
        "cpu_start",
        "excluded_cpu",
        "excluded_wall",
        "index",
        "name",
        "parent_index",
        "wall_start",
    )

    def __init__(self, index: int, name: str, parent_index: int | None) -> None:
        self.index = index
        self.name = name
        self.parent_index = parent_index
        self.wall_start = 0.0
        self.cpu_start = 0.0
        # Seconds spent counting trees inside this step, left out of its time.
        self.excluded_wall = 0.0
        self.excluded_cpu = 0.0


class _Recorder:
    """Records the steps of one ``record_step_timings`` block."""

    def __init__(self, timings: StepTimings) -> None:
        self.timings = timings
        # The block records only the steps of the thread that opened it, and
        # none after it closes, though contexts copied inside it still hold
        # this recorder.
        self.thread_id = threading.get_ident()
        self.closed = False
        self.open_steps: list[_OpenStep] = []
        self.excluded_wall = 0.0
        self.excluded_cpu = 0.0
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()

    def begin(self, name: str) -> _OpenStep | None:
        """Open a step, or return None for a step calling itself.

        A step that calls itself (``add_variables_from_directory`` for each
        subdirectory, ``apply_reform_set`` for each reform in a tuple) is
        recorded once, as the outermost call.
        """
        if self.open_steps and self.open_steps[-1].name == name:
            return None
        parent_index = self.open_steps[-1].index if self.open_steps else None
        step = _OpenStep(len(self.timings._entries), name, parent_index)
        self.timings._entries.append(None)
        self.open_steps.append(step)
        return step

    def end(
        self,
        step: _OpenStep,
        wall_end: float,
        cpu_end: float,
        *,
        completed: bool,
        counts: dict[str, int] | None,
    ) -> None:
        # One thread's steps end in the reverse order they began; remove()
        # keeps the record whole should one not.
        if self.open_steps and self.open_steps[-1] is step:
            self.open_steps.pop()
        else:
            self.open_steps.remove(step)
        self.timings._entries[step.index] = StepTiming(
            index=step.index,
            name=step.name,
            parent_index=step.parent_index,
            wall_seconds=wall_end - step.wall_start - step.excluded_wall,
            cpu_seconds=cpu_end - step.cpu_start - step.excluded_cpu,
            completed=completed,
            counts=counts,
        )

    def exclude(self, wall_seconds: float, cpu_seconds: float) -> None:
        """Leave counting time out of the open steps and the block."""
        for open_step in self.open_steps:
            open_step.excluded_wall += wall_seconds
            open_step.excluded_cpu += cpu_seconds
        self.excluded_wall += wall_seconds
        self.excluded_cpu += cpu_seconds
        self.timings.counting_wall_seconds += wall_seconds

    def finish(self) -> None:
        self.closed = True
        self.timings.wall_seconds = (
            time.perf_counter() - self.wall_start - self.excluded_wall
        )
        self.timings.cpu_seconds = (
            time.process_time() - self.cpu_start - self.excluded_cpu
        )


# The recorders of the blocks open in this context, outermost first.
_active_recorders: contextvars.ContextVar[tuple[_Recorder, ...]] = (
    contextvars.ContextVar("policyengine_core_step_recorders", default=())
)


def _count_parameter_tree(root: object) -> dict[str, int] | None:
    """Return the size of a parameter tree, or None for anything else.

    The size is a dictionary of the tree's numbers of parameter nodes (the root
    included), parameters and parameter values.
    """
    from policyengine_core.parameters import (  # noqa: PLC0415  # import cycle: the parameters package imports this module
        Parameter,
        ParameterNode,
    )

    if not isinstance(root, ParameterNode):
        return None
    nodes = 1
    parameters = 0
    values = 0
    for descendant in root.get_descendants():
        if isinstance(descendant, Parameter):
            parameters += 1
            # ``Parameter.values_list`` would copy the dated values a clone shares.
            is_own_list = type(descendant).values_list is Parameter.values_list
            values += len(
                vars(descendant)["values_list"]
                if is_own_list
                else descendant.values_list
            )
        else:
            nodes += 1
    return {"parameter_nodes": nodes, "parameters": parameters, "values": values}


def _returned_tree(_arguments: tuple[object, ...], result: object) -> object:
    """Return the tree a step returns: its result."""
    return result


def _system_tree(arguments: tuple[object, ...], _result: object) -> object:
    """Return the parameters of the system a method step ran on, after the step."""
    return getattr(arguments[0], "parameters", None)


def _open_steps(
    recorders: tuple[_Recorder, ...], name: str
) -> tuple[list[_Recorder], list[tuple[_Recorder, _OpenStep]]]:
    """Open a step in each open block of this thread, and start its clocks.

    Returns the blocks of this thread that are still open, and the steps
    opened, with the block of each.
    """
    thread_id = threading.get_ident()
    active_recorders = [
        recorder
        for recorder in recorders
        if recorder.thread_id == thread_id and not recorder.closed
    ]
    opened = []
    for recorder in active_recorders:
        step = recorder.begin(name)
        if step is not None:
            opened.append((recorder, step))
    if opened:
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        for _recorder, step in opened:
            step.wall_start = wall_start
            step.cpu_start = cpu_start
    return active_recorders, opened


def _end_steps(
    opened: list[tuple[_Recorder, _OpenStep]],
    wall_end: float,
    cpu_end: float,
    *,
    completed: bool,
    counts: dict[str, int] | None,
) -> None:
    """End the steps opened, innermost block first, each with its own counts."""
    for recorder, step in reversed(opened):
        recorder.end(
            step,
            wall_end,
            cpu_end,
            completed=completed,
            counts=None if counts is None else dict(counts),
        )


def _count_step_tree(
    counted_tree: _CountedTree, arguments: tuple[Any, ...], result: object
) -> dict[str, int] | None:
    """Count the parameter tree a step gives, or return None if that fails."""
    # Record nothing run while counting, so the time left out is exact.
    counting_token = _active_recorders.set(())
    try:
        counts = _count_parameter_tree(counted_tree(arguments, result))
    except Exception:  # noqa: BLE001  # any error while counting leaves the step's size unknown
        # The step itself completed; only its size is unknown.
        counts = None
    finally:
        _active_recorders.reset(counting_token)
    return counts


def _run_step(
    name: str,
    function: Callable[..., _Result],
    arguments: tuple[Any, ...],
    keyword_arguments: dict[str, Any],
    counted_tree: _CountedTree | None,
) -> _Result:
    recorders = _active_recorders.get()
    if not recorders:
        return function(*arguments, **keyword_arguments)
    active_recorders, opened = _open_steps(recorders, name)
    if not opened:
        return function(*arguments, **keyword_arguments)
    try:
        result = function(*arguments, **keyword_arguments)
    except BaseException:
        _end_steps(
            opened,
            time.perf_counter(),
            time.process_time(),
            completed=False,
            counts=None,
        )
        raise
    wall_end = time.perf_counter()
    cpu_end = time.process_time()
    counts = None
    try:
        if counted_tree is not None:
            counts = _count_step_tree(counted_tree, arguments, result)
    finally:
        # Also on an interrupt while counting: the step itself completed.
        counting_wall = time.perf_counter() - wall_end
        counting_cpu = time.process_time() - cpu_end
        _end_steps(opened, wall_end, cpu_end, completed=True, counts=counts)
        if counted_tree is not None:
            # Every active block ran the counting inside its open steps,
            # including a block that took this call for a call of the step it
            # has open.
            for recorder in active_recorders:
                recorder.exclude(counting_wall, counting_cpu)
    return result


def _timed_step(
    name: str | None = None,
    counted_tree: _CountedTree | None = None,
) -> Callable[[Callable[_Parameters, _Result]], Callable[_Parameters, _Result]]:
    """Time each call of the decorated function as a step.

    The step is named ``name``, or the function's qualified name. With
    ``counted_tree``, the step records the size of the parameter tree it
    gives for the call's positional arguments and result.
    """

    def decorate(
        function: Callable[_Parameters, _Result],
    ) -> Callable[_Parameters, _Result]:
        step_name = name or function.__qualname__

        @functools.wraps(function)
        def timed(
            *arguments: _Parameters.args, **keyword_arguments: _Parameters.kwargs
        ) -> _Result:
            return _run_step(
                step_name, function, arguments, keyword_arguments, counted_tree
            )

        return timed

    return decorate


def _call_step(
    name: str,
    function: Callable[[], Any],
    counted_tree: _CountedTree | None = None,
) -> Any:  # noqa: ANN401  # what function returns; Reform.modify_parameters copies parameters declared ParameterNode | None
    """Call ``function`` with no arguments, timed as a step named ``name``.

    For a call that is a step only where core makes it: a reform's own
    ``apply``, which a country package defines, the deep copy in
    ``Reform.modify_parameters``, and the system a ``Simulation`` builds when
    it is given none.
    """
    return _run_step(name, function, (), {}, counted_tree)


@contextlib.contextmanager
def record_step_timings() -> Iterator[StepTimings]:
    """Record how long each step of building systems and reforms takes.

    Use it as a ``with`` block around code that builds a tax-benefit system,
    derives a reform or builds a simulation with a reform::

        with record_step_timings() as timings:
            system = CountryTaxBenefitSystem()
        print(timings.to_dict())

    Blocks may be nested: each records the steps run inside it, in the
    thread that opened it.
    """
    timings = StepTimings()
    recorder = _Recorder(timings)
    token = _active_recorders.set((*_active_recorders.get(), recorder))
    try:
        yield timings
    finally:
        recorder.finish()
        try:
            _active_recorders.reset(token)
        except ValueError:
            # The block ended in a context other than the one that opened it,
            # such as an asynchronous generator closed by the event loop.
            _active_recorders.set(
                tuple(
                    active_recorder
                    for active_recorder in _active_recorders.get()
                    if active_recorder is not recorder
                )
            )
