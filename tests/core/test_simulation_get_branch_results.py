"""What ``Simulation.get_branch`` returns and changes, on each of its paths.

Written before the method was split into smaller methods: each test reaches
one path (the simulation itself, the current-law copy, a registered branch, a
new branch) and checks the branch returned, what it shares with the
simulation, and what the simulation, the open calculation frames, a
dependency recorder and a calculation counter are left with.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pytest

from policyengine_core.country_template import Simulation
from policyengine_core.simulations import _frames
from policyengine_core.simulations._frames import _calculation_frames
from policyengine_core.simulations._simulation_branches import _branch_clone
from policyengine_core.tracers.dependency_recorder import (
    DependencyRecorder,
    RecordingTracer,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

PERIOD = "2022-01"
REFORM: Any = {"taxes.income_tax_rate": {"2022-01-01": 0.42}}
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: 4000.0}},
        "b": {"salary": {PERIOD: 2500.0}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


def calculated(simulation: Any, variable: str, period: str) -> list[Any]:
    """Return the values ``simulation`` calculates for ``variable`` in ``period``."""
    return np.asarray(simulation.calculate(variable, period)).tolist()


def as_list(values: Any) -> list[Any]:
    """Return an array's values as a list of Python values."""
    return np.asarray(values).tolist()


class _Frame:
    """Stands in for an open calculation frame: what ``get_branch`` changes."""

    def __init__(self) -> None:
        self.registrations: set[tuple[Any, str, Any]] = set()
        self.attempt_cache: dict[str, int] = {"earlier attempt": 1}
        self.created_branches: dict[Any, tuple[Any, str]] = {}


class _UnobservedActivityProbe:
    """Registered as a restricted frame, it notes unobserved activity."""

    unobserved_activity = False


class _BranchCloneSpy(Simulation):
    """Notes the clone announcement ``get_branch`` makes while it clones."""

    announcements: list[tuple[Any, bool]]

    def clone(self, *args: Any, **kwargs: Any) -> Any:
        request = _branch_clone.get()
        self.announcements.append(
            (request.simulation if request else None, bool(request and request.pending))
        )
        return super().clone(*args, **kwargs)


def _simulation(reform: Any = None) -> Simulation:
    return Simulation(situation=SITUATION, reform=reform)


@pytest.fixture
def unobserved_activity_probe():
    probe = _UnobservedActivityProbe()
    _frames._restricted_frames.add(probe)
    try:
        yield probe
    finally:
        _frames._restricted_frames.discard(probe)


@contextmanager
def open_frames() -> Iterator[tuple[_Frame, _Frame]]:
    """Open two calculation frames, the inner one last."""
    frames = (_Frame(), _Frame())
    token = _calculation_frames.set(frames)
    try:
        yield frames
    finally:
        _calculation_frames.reset(token)


def test_get_branch_gives_the_simulation_for_its_own_name():
    simulation = _simulation()
    branch = simulation.get_branch("child")

    assert simulation.get_branch("default") is simulation
    assert branch.get_branch("child") is branch
    assert sorted(simulation.branches) == ["child"]


def test_get_branch_builds_and_gives_the_current_law_copy_for_baseline():
    simulation = _simulation(REFORM)
    record = simulation._current_law_source()

    copy = simulation.get_branch("baseline")

    assert record.simulation is copy
    assert simulation.branches["baseline"] is copy
    assert copy.parent_branch is simulation
    assert not copy.read_only
    assert copy.tax_benefit_system is simulation.default_tax_benefit_system_instance
    assert simulation.get_branch("baseline") is copy


def test_get_branch_makes_a_new_baseline_branch_once_the_copy_was_removed():
    simulation = _simulation(REFORM)
    copy = simulation.get_branch("baseline")
    del simulation.branches["baseline"]

    branch = simulation.get_branch("baseline")

    assert branch is not copy
    assert simulation.branches["baseline"] is branch
    assert branch.tax_benefit_system is simulation.tax_benefit_system
    assert simulation._current_law_source().simulation is copy


def test_get_branch_makes_a_new_baseline_branch_while_the_copy_is_built():
    simulation = _simulation(REFORM)
    record = simulation._current_law_source()
    record.building = True
    try:
        branch = simulation.get_branch("baseline")
    finally:
        record.building = False

    assert record.simulation is None
    assert simulation.branches["baseline"] is branch
    assert branch.tax_benefit_system is simulation.tax_benefit_system


def test_get_branch_makes_a_plain_baseline_branch_without_a_reform():
    simulation = _simulation()

    branch = simulation.get_branch("baseline")

    assert simulation.branches["baseline"] is branch
    assert branch.branch_name == "baseline"
    assert simulation._current_law_source().simulation is None


def test_a_branch_of_a_reform_simulation_gets_a_baseline_branch_of_its_own():
    simulation = _simulation(REFORM)
    child = simulation.get_branch("child")

    baseline = child.get_branch("baseline")

    assert child.branches["baseline"] is baseline
    assert baseline.parent_branch is child
    assert simulation._current_law_source().simulation is None


def test_get_branch_gives_a_registered_branch_and_records_its_lookup():
    simulation = _simulation()
    branch = simulation.get_branch("child")
    simulation.branches["alias"] = branch

    with open_frames() as frames:
        assert simulation.get_branch("alias") is branch

    assert frames[-1].registrations == {(simulation, "alias", branch)}
    assert frames[0].registrations == set()
    assert frames[-1].attempt_cache == {"earlier attempt": 1}
    assert frames[-1].created_branches == {}


def test_get_branch_records_no_lookup_outside_a_calculation():
    simulation = _simulation()
    branch = simulation.get_branch("child")

    assert simulation.get_branch("child") is branch
    assert _calculation_frames.get() == ()


def test_get_branch_refuses_a_new_name_with_a_colon():
    simulation = _simulation()

    with pytest.raises(
        ValueError,
        match=(
            r"^Branch name 'a:b' may not contain ':' "
            r"\(see policyengine-core#526\)\.$"
        ),
    ):
        simulation.get_branch("a:b")
    assert simulation.branches == {}


def test_a_new_branch_is_registered_and_shares_the_current_law_record(
    unobserved_activity_probe,
):
    simulation = _simulation(REFORM)
    record = simulation._current_law_source()
    unobserved_activity_probe.unobserved_activity = False

    branch = simulation.get_branch("child")

    assert simulation.branches == {"child": branch}
    assert branch is not simulation
    assert branch.branch_name == "child"
    assert branch.parent_branch is simulation
    assert branch.__dict__["_fixed_point_branch"] is True
    assert branch.__dict__["_current_law"] is record
    assert branch.__dict__["_supplied_current_law"] is None
    assert branch.tax_benefit_system is simulation.tax_benefit_system
    assert not branch.trace
    assert branch.tracer is not simulation.tracer
    assert "_dependency_recorder" not in branch.__dict__
    assert "_calculation_counts" not in branch.__dict__
    assert _branch_clone.get() is None
    # Outside a calculation, making a branch is activity no frame observed.
    assert unobserved_activity_probe.unobserved_activity
    assert calculated(branch, "salary", PERIOD) == [4000.0, 2500.0]


def test_a_new_branch_is_cloned_while_announced_as_a_branch():
    simulation = _BranchCloneSpy(situation=SITUATION)
    simulation.announcements = []

    simulation.get_branch("child")

    assert simulation.announcements == [(simulation, True)]
    assert _branch_clone.get() is None


def test_a_new_branch_can_have_its_own_system():
    simulation = _simulation()

    branch = simulation.get_branch("child", clone_system=True)

    assert branch.tax_benefit_system is not simulation.tax_benefit_system
    assert simulation.branches["child"] is branch


def test_a_read_only_simulation_does_not_keep_a_new_branch():
    simulation = _simulation()
    simulation.make_read_only()

    first = simulation.get_branch("child")
    second = simulation.get_branch("child")

    assert first is not second
    assert simulation.branches == {}
    assert first.parent_branch is simulation
    assert not first.read_only


def test_a_new_branch_made_in_a_calculation_is_noted_in_each_frame(
    unobserved_activity_probe,
):
    simulation = _simulation()
    unobserved_activity_probe.unobserved_activity = False

    with open_frames() as frames:
        branch = simulation.get_branch("child")

    for frame in frames:
        assert frame.attempt_cache == {}
        created = {
            child.simulation(): (parent.simulation(), name)
            for child, (parent, name) in frame.created_branches.items()
        }
        assert created == {branch: (simulation, "child")}
    assert not unobserved_activity_probe.unobserved_activity


def test_a_traced_simulations_branch_shares_its_tracer():
    simulation = _simulation()
    simulation.trace = True

    branch = simulation.get_branch("child")

    assert branch.trace
    assert branch.tracer is simulation.tracer


def test_a_new_branch_shares_the_calculation_counter():
    simulation = _simulation()

    with simulation.count_calculations() as counts:
        branch = simulation.get_branch("child")
        assert branch.__dict__["_calculation_counts"] is counts


@pytest.mark.parametrize("traced", [False, True], ids=["untraced", "traced"])
def test_a_recorded_simulations_branch_is_recorded_too(traced):
    simulation = _simulation()
    simulation.trace = traced

    with (
        patch.object(
            DependencyRecorder,
            "_branch_created",
            autospec=True,
            side_effect=DependencyRecorder._branch_created,
        ) as branch_created,
        simulation.record_dependencies() as recorder,
    ):
        branch = simulation.get_branch("child", clone_system=True)
        assert branch.__dict__["_dependency_recorder"] is recorder
        assert branch.trace
        assert isinstance(branch.tracer, RecordingTracer)
        # The recorder gives an untraced simulation's branch a tracer of its own.
        assert (branch.tracer is simulation.tracer) is traced

    branch_created.assert_called_once_with(
        recorder, simulation, branch, clone_system=True, current_law_copy=False
    )
    assert branch.trace is traced


def test_a_recorded_simulations_current_law_copy_is_recorded_as_one():
    simulation = _simulation(REFORM)

    with (
        patch.object(
            DependencyRecorder,
            "_branch_created",
            autospec=True,
            side_effect=DependencyRecorder._branch_created,
        ) as branch_created,
        simulation.record_dependencies() as recorder,
    ):
        copy = simulation.get_branch("baseline")

    branch_created.assert_called_once_with(
        recorder, simulation, copy, clone_system=False, current_law_copy=True
    )


def test_a_recorded_simulations_plain_baseline_branch_is_not_a_current_law_copy():
    simulation = _simulation()

    with (
        patch.object(
            DependencyRecorder,
            "_branch_created",
            autospec=True,
            side_effect=DependencyRecorder._branch_created,
        ) as branch_created,
        simulation.record_dependencies() as recorder,
    ):
        branch = simulation.get_branch("baseline")

    branch_created.assert_called_once_with(
        recorder, simulation, branch, clone_system=False, current_law_copy=False
    )
