"""Results of ``_step_timings._run_step`` for each way a step can run.

These tests call ``_run_step`` directly with small functions and record what
it returns, which steps each open block records (name, parent, completion and
tree size), the time it leaves out for counting trees, and the exceptions it
passes on, so that a change to how the function is organised can be checked
against today's results.
"""

import contextvars
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from policyengine_core import _step_timings, record_step_timings
from policyengine_core.parameters import ParameterNode

COUNTING_DELAY_SECONDS = 0.05
TREE_SIZE = {"parameter_nodes": 2, "parameters": 2, "values": 3}


def small_tree() -> ParameterNode:
    return ParameterNode(
        "root",
        data={
            "first": {"2020-01-01": 1, "2021-01-01": 2},
            "node": {"second": {"2020-01-01": 3}},
        },
    )


def run_step(
    name: str,
    function: Callable[[], Any],
    counted_tree: Callable[[tuple, Any], Any] | None = None,
) -> Any:
    return _step_timings._run_step(name, function, (), {}, counted_tree)


def records(timings: _step_timings.StepTimings) -> list[tuple]:
    return [
        (step.index, step.name, step.parent_index, step.completed, step.counts)
        for step in timings.steps
    ]


def returned_tree(arguments: tuple, result: object) -> object:
    return result


class StepFailedError(Exception):
    pass


class CountingInterrupted(BaseException):
    pass


def test_without_a_block_the_function_runs_with_its_arguments():
    calls = []

    def function(*arguments: object, **keyword_arguments: object) -> str:
        calls.append((arguments, keyword_arguments))
        return "result"

    result = _step_timings._run_step(
        "step", function, (1, 2), {"key": 3}, returned_tree
    )

    assert result == "result"
    assert calls == [((1, 2), {"key": 3})]


def test_a_step_in_a_block_is_recorded_with_its_result_passed_on():
    calls = []

    def function(*arguments: object, **keyword_arguments: object) -> str:
        calls.append((arguments, keyword_arguments))
        return "result"

    with record_step_timings() as timings:
        result = _step_timings._run_step("step", function, (1,), {"key": 2}, None)

    assert result == "result"
    assert calls == [((1,), {"key": 2})]
    assert records(timings) == [(0, "step", None, True, None)]
    assert timings.steps[0].wall_seconds >= 0
    assert timings.steps[0].cpu_seconds >= 0
    assert timings.counting_wall_seconds == 0.0


def test_nested_steps_record_their_parent_and_a_repeated_name_once():
    def inner() -> str:
        return "inner"

    def repeated() -> str:
        return run_step("outer", inner)

    def outer() -> str:
        return run_step("outer", repeated) + run_step("inner", inner)

    with record_step_timings() as timings:
        result = run_step("outer", outer)

    assert result == "innerinner"
    assert records(timings) == [
        (0, "outer", None, True, None),
        (1, "inner", 0, True, None),
    ]


def test_a_tree_step_records_the_tree_size_in_every_open_block():
    with (
        record_step_timings() as outer_timings,
        record_step_timings() as inner_timings,
    ):
        tree = run_step("tree", small_tree, returned_tree)

    assert isinstance(tree, ParameterNode)
    assert records(outer_timings) == [(0, "tree", None, True, TREE_SIZE)]
    assert records(inner_timings) == [(0, "tree", None, True, TREE_SIZE)]
    assert outer_timings.steps[0].counts is not inner_timings.steps[0].counts


def test_a_result_that_is_no_tree_records_no_size():
    with record_step_timings() as timings:
        result = run_step("step", lambda: 5, returned_tree)

    assert result == 5
    assert records(timings) == [(0, "step", None, True, None)]


def test_a_step_that_raises_is_recorded_as_not_completed():
    error = StepFailedError("failed")

    def function() -> None:
        raise error

    with (
        record_step_timings() as outer_timings,
        record_step_timings() as inner_timings,
        pytest.raises(StepFailedError) as raised,
    ):
        run_step("step", function, returned_tree)

    assert raised.value is error
    assert records(outer_timings) == [(0, "step", None, False, None)]
    assert records(inner_timings) == [(0, "step", None, False, None)]
    assert outer_timings.counting_wall_seconds == 0.0


def test_a_tree_that_cannot_be_counted_leaves_the_step_completed():
    def failing_tree(arguments: tuple, result: object) -> object:
        raise StepFailedError

    with record_step_timings() as timings:
        result = run_step("step", small_tree, failing_tree)

    assert isinstance(result, ParameterNode)
    assert records(timings) == [(0, "step", None, True, None)]


def test_an_interrupt_while_counting_ends_the_step_as_completed():
    def interrupted_tree(arguments: tuple, result: object) -> object:
        time.sleep(COUNTING_DELAY_SECONDS)
        raise CountingInterrupted

    with record_step_timings() as timings:
        with pytest.raises(CountingInterrupted):
            run_step("step", small_tree, interrupted_tree)
        after_interrupt = run_step("after", lambda: 1)

    assert after_interrupt == 1
    assert records(timings) == [
        (0, "step", None, True, None),
        (1, "after", None, True, None),
    ]
    assert timings.counting_wall_seconds >= COUNTING_DELAY_SECONDS


def test_counting_time_is_left_out_of_the_step_its_parent_and_the_block():
    def slow_tree(arguments: tuple, result: object) -> object:
        time.sleep(COUNTING_DELAY_SECONDS)
        return result

    def outer() -> object:
        return run_step("tree", small_tree, slow_tree)

    started = time.perf_counter()
    with record_step_timings() as timings:
        run_step("outer", outer)
    elapsed_seconds = time.perf_counter() - started

    assert records(timings) == [
        (0, "outer", None, True, None),
        (1, "tree", 0, True, TREE_SIZE),
    ]
    assert timings.counting_wall_seconds >= COUNTING_DELAY_SECONDS
    assert timings.steps[0].wall_seconds < COUNTING_DELAY_SECONDS
    assert timings.steps[1].wall_seconds < COUNTING_DELAY_SECONDS
    assert timings.wall_seconds is not None
    assert timings.wall_seconds <= elapsed_seconds - COUNTING_DELAY_SECONDS


def test_counting_is_left_out_of_a_block_that_took_the_call_for_its_open_step():
    def slow_tree(arguments: tuple, result: object) -> object:
        time.sleep(COUNTING_DELAY_SECONDS)
        return result

    inner_records = []

    def outer() -> object:
        with record_step_timings() as inner_timings:
            tree = run_step("tree", small_tree, slow_tree)
        inner_records.append(inner_timings)
        return tree

    with record_step_timings() as outer_timings:
        run_step("tree", outer)

    (inner_timings,) = inner_records
    assert records(outer_timings) == [(0, "tree", None, True, None)]
    assert records(inner_timings) == [(0, "tree", None, True, TREE_SIZE)]
    assert outer_timings.counting_wall_seconds >= COUNTING_DELAY_SECONDS
    assert inner_timings.counting_wall_seconds >= COUNTING_DELAY_SECONDS
    assert outer_timings.steps[0].wall_seconds < COUNTING_DELAY_SECONDS


def test_steps_run_while_counting_are_not_recorded():
    def tree_after_a_step(arguments: tuple, result: object) -> object:
        run_step("while-counting", lambda: None)
        return result

    with record_step_timings() as timings:
        run_step("tree", small_tree, tree_after_a_step)

    assert records(timings) == [(0, "tree", None, True, TREE_SIZE)]


def test_steps_after_the_block_or_in_another_thread_are_not_recorded():
    results = []

    def record_result() -> None:
        results.append(run_step("step", lambda: "ran", returned_tree))

    with record_step_timings() as timings:
        copied_context = contextvars.copy_context()
        thread = threading.Thread(target=copied_context.run, args=(record_result,))
        thread.start()
        thread.join()
    contextvars.copy_context().run(record_result)
    copied_context.run(record_result)

    assert results == ["ran", "ran", "ran"]
    assert timings.steps == ()
