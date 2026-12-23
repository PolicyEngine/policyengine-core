"""Step timings for building a system, deriving a reform and loading parameters.

``record_step_timings`` records, while its ``with`` block runs, how long each
step core runs to build a tax-benefit system, derive a reform system and load
and process parameters takes, wherever the step is called from. A step that
produces a parameter tree also records the tree's size after the step.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time

import pytest

from policyengine_core import (
    StepTiming,
    StepTimings,
    _step_timings,
    record_step_timings,
)
from policyengine_core.country_template import (
    COUNTRY_DIR,
    CountryTaxBenefitSystem,
    Simulation,
)
from policyengine_core.country_template.entities import Person
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    uprate_parameters,
)
from policyengine_core.periods import YEAR
from policyengine_core.reforms import Reform
from policyengine_core.variables import Variable

# The steps core's own constructor runs for a system with variable and
# parameter directories, in the order they run.
SYSTEM_BUILD_STEPS = [
    "TaxBenefitSystem.__init__",
    "TaxBenefitSystem.add_variables_from_directory",
    "TaxBenefitSystem._check_defined_for_variables",
    "TaxBenefitSystem.load_parameters",
    "ParameterNode.clone",
    "homogenize_parameter_structures",
    "propagate_parameter_metadata",
    "interpolate_parameters",
    "uprate_parameters",
    "propagate_parameter_metadata",
    "TaxBenefitSystem.add_abolition_parameters",
    "TaxBenefitSystem.add_modelled_policy_metadata",
]
# The steps of the build that produce a parameter tree, so record its size.
COUNTED_BUILD_STEPS = [
    "TaxBenefitSystem.load_parameters",
    "ParameterNode.clone",
    "homogenize_parameter_structures",
    "propagate_parameter_metadata",
    "interpolate_parameters",
    "uprate_parameters",
    "propagate_parameter_metadata",
    "TaxBenefitSystem.add_abolition_parameters",
]
INSTANT = "2022-01-01"
REFORMED_INCOME_TAX_RATE = 0.42
REFORM = {"taxes.income_tax_rate": {INSTANT: REFORMED_INCOME_TAX_RATE}}
SITUATION = {
    "persons": {"adult": {"salary": {"2022-01": 3000.0}}},
    "households": {"home": {"parents": ["adult"]}},
}
# Seconds each count of a parameter tree is slowed by, in the test that checks
# the time spent counting is left out.
COUNTING_DELAY_SECONDS = 0.05


def step_names(timings: StepTimings) -> list:
    return [step.name for step in timings.steps]


def names_with_parent_names(timings: StepTimings) -> list:
    steps = timings.steps
    return [
        (
            step.name,
            None if step.parent_index is None else steps[step.parent_index].name,
        )
        for step in steps
    ]


def only_step(timings: StepTimings, name: str) -> StepTiming:
    matching_steps = [step for step in timings.steps if step.name == name]
    assert len(matching_steps) == 1, (name, step_names(timings))
    return matching_steps[0]


def tree_size(root: ParameterNode) -> dict:
    """Nodes (the root included), parameters and dated values of a tree."""
    nodes = 1
    parameters = 0
    values = 0
    for descendant in root.get_descendants():
        if isinstance(descendant, Parameter):
            parameters += 1
            values += len(descendant.values_list)
        else:
            nodes += 1
    return {"parameter_nodes": nodes, "parameters": parameters, "values": values}


def raise_income_tax_rate(parameters: ParameterNode) -> ParameterNode:
    parameters.taxes.income_tax_rate.update(
        period=f"year:{INSTANT}:1", value=REFORMED_INCOME_TAX_RATE
    )
    return parameters


class modified_income_tax_rate(Reform):
    def apply(self):
        self.modify_parameters(raise_income_tax_rate)


class failing_reform(Reform):
    def apply(self):
        msg = "the reform could not be applied"
        raise ValueError(msg)


class pet_count(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    label = "Number of pets"


class PackageTaxBenefitSystem(CountryTaxBenefitSystem):
    """A country package whose constructor runs core steps after core's own."""

    def __init__(self):
        super().__init__()
        self.parameters = uprate_parameters(self.parameters.clone())
        self.add_variables(pet_count)


@pytest.fixture(scope="module")
def system() -> CountryTaxBenefitSystem:
    return CountryTaxBenefitSystem()


def test_system_build_records_each_step_in_the_order_it_ran():
    with record_step_timings() as timings:
        CountryTaxBenefitSystem()

    assert step_names(timings) == SYSTEM_BUILD_STEPS
    assert [step.index for step in timings.steps] == list(
        range(len(SYSTEM_BUILD_STEPS))
    )
    constructor_step = timings.steps[0]
    assert constructor_step.parent_index is None
    for step in timings.steps[1:]:
        assert step.parent_index == constructor_step.index


def test_steps_record_wall_and_cpu_seconds_that_fit_inside_the_block():
    with record_step_timings() as timings:
        CountryTaxBenefitSystem()

    constructor_step = only_step(timings, "TaxBenefitSystem.__init__")
    for step in timings.steps:
        assert step.completed
        assert step.wall_seconds >= 0
        assert step.cpu_seconds >= 0
    seconds_inside_constructor = sum(
        step.wall_seconds
        for step in timings.steps
        if step.parent_index == constructor_step.index
    )
    assert seconds_inside_constructor <= constructor_step.wall_seconds
    assert constructor_step.wall_seconds <= timings.wall_seconds
    assert timings.untimed_wall_seconds == pytest.approx(
        timings.wall_seconds - constructor_step.wall_seconds
    )


def test_parameter_steps_record_the_size_of_the_tree_they_produce():
    with record_step_timings() as timings:
        built_system = CountryTaxBenefitSystem()

    loaded_tree = ParameterNode("", directory_path=COUNTRY_DIR / "parameters")
    assert only_step(timings, "TaxBenefitSystem.load_parameters").counts == (
        tree_size(loaded_tree)
    )
    assert only_step(timings, "ParameterNode.clone").counts == tree_size(loaded_tree)
    assert only_step(timings, "TaxBenefitSystem.add_abolition_parameters").counts == (
        tree_size(built_system.parameters)
    )
    assert [step.name for step in timings.steps if step.counts is not None] == (
        COUNTED_BUILD_STEPS
    )


def test_a_step_that_calls_itself_is_recorded_once(system):
    cloned_system = system.clone()

    with record_step_timings() as timings:
        cloned_system.apply_reform_set((REFORM, (REFORM,)))

    assert names_with_parent_names(timings) == [
        ("TaxBenefitSystem.apply_reform_set", None)
    ]


def test_reform_derivation_records_the_copy_and_the_reform(system):
    with record_step_timings() as timings:
        reform_system = modified_income_tax_rate(system)

    assert names_with_parent_names(timings) == [
        ("Reform.__init__", None),
        ("TaxBenefitSystem.__init__", "Reform.__init__"),
        ("TaxBenefitSystem.add_modelled_policy_metadata", "TaxBenefitSystem.__init__"),
        ("ParameterNode.clone", "Reform.__init__"),
        ("Reform.apply", "Reform.__init__"),
        ("Reform.modify_parameters", "Reform.apply"),
        ("copy.deepcopy", "Reform.modify_parameters"),
    ]
    assert only_step(timings, "copy.deepcopy").counts == tree_size(system.parameters)
    assert only_step(timings, "Reform.modify_parameters").counts == tree_size(
        reform_system.parameters
    )


def test_system_clone_records_the_parameter_copy(system):
    with record_step_timings() as timings:
        system.clone()

    assert names_with_parent_names(timings) == [
        ("TaxBenefitSystem.clone", None),
        ("ParameterNode.clone", "TaxBenefitSystem.clone"),
    ]
    assert only_step(timings, "ParameterNode.clone").counts == tree_size(
        system.parameters
    )


def test_simulation_with_a_reform_records_the_system_it_builds():
    with record_step_timings() as timings:
        Simulation(situation=SITUATION, reform=REFORM)

    named_pairs = names_with_parent_names(timings)
    assert named_pairs[:1] == [("Simulation.default_tax_benefit_system", None)]
    assert ("TaxBenefitSystem.__init__", "Simulation.default_tax_benefit_system") in (
        named_pairs
    )
    assert (
        named_pairs.count(
            ("TaxBenefitSystem.apply_reform_set", "TaxBenefitSystem.__init__")
        )
        == 1
    )
    assert named_pairs.count(("TaxBenefitSystem.apply_reform_set", None)) == 1


def test_building_the_current_law_copy_is_recorded():
    simulation = Simulation(situation=SITUATION, reform=REFORM)

    with record_step_timings() as timings:
        simulation.current_law_simulation()

    copy_step = only_step(timings, "Simulation._build_current_law_simulation")
    assert copy_step.parent_index is None


def test_steps_run_after_the_block_are_not_recorded():
    with record_step_timings() as timings:
        CountryTaxBenefitSystem()
    recorded_steps = timings.steps

    CountryTaxBenefitSystem()

    assert step_names(timings) == SYSTEM_BUILD_STEPS
    assert timings.steps == recorded_steps


def test_nested_blocks_each_record_the_steps_run_inside_them():
    with record_step_timings() as outer_timings:
        built_system = CountryTaxBenefitSystem()
        with record_step_timings() as inner_timings:
            built_system.clone()

    assert names_with_parent_names(inner_timings) == [
        ("TaxBenefitSystem.clone", None),
        ("ParameterNode.clone", "TaxBenefitSystem.clone"),
    ]
    assert step_names(outer_timings) == [
        *SYSTEM_BUILD_STEPS,
        "TaxBenefitSystem.clone",
        "ParameterNode.clone",
    ]
    clone_step = outer_timings.steps[len(SYSTEM_BUILD_STEPS)]
    assert clone_step.parent_index is None
    assert outer_timings.steps[-1].parent_index == clone_step.index
    assert inner_timings.wall_seconds <= outer_timings.wall_seconds


def test_a_step_that_raises_is_recorded_as_not_completed(system):
    with (
        pytest.raises(ValueError, match="the reform could not be applied"),
        record_step_timings() as timings,
    ):
        failing_reform(system)

    assert not only_step(timings, "Reform.__init__").completed
    reform_step = only_step(timings, "Reform.apply")
    assert not reform_step.completed
    assert reform_step.counts is None
    assert only_step(timings, "ParameterNode.clone").completed
    assert timings.wall_seconds is not None


def test_to_dict_gives_json_ready_records():
    with record_step_timings() as timings:
        CountryTaxBenefitSystem()

    record = json.loads(json.dumps(timings.to_dict()))

    assert record["wall_seconds"] == timings.wall_seconds
    assert record["untimed_wall_seconds"] == timings.untimed_wall_seconds
    assert [step["name"] for step in record["steps"]] == SYSTEM_BUILD_STEPS
    loading_step = only_step(timings, "TaxBenefitSystem.load_parameters")
    assert record["steps"][loading_step.index] == {
        "index": loading_step.index,
        "name": "TaxBenefitSystem.load_parameters",
        "parent_index": 0,
        "wall_seconds": loading_step.wall_seconds,
        "cpu_seconds": loading_step.cpu_seconds,
        "completed": True,
        "counts": loading_step.counts,
    }


def test_time_spent_counting_trees_is_left_out_of_steps_and_the_block(monkeypatch):
    count_parameter_tree = _step_timings._count_parameter_tree

    def slow_count_parameter_tree(root):
        time.sleep(COUNTING_DELAY_SECONDS)
        return count_parameter_tree(root)

    monkeypatch.setattr(
        _step_timings, "_count_parameter_tree", slow_count_parameter_tree
    )
    started = time.perf_counter()
    with record_step_timings() as timings:
        CountryTaxBenefitSystem()
    elapsed_seconds = time.perf_counter() - started

    counting_delay = COUNTING_DELAY_SECONDS * len(COUNTED_BUILD_STEPS)
    assert [step.name for step in timings.steps if step.counts is not None] == (
        COUNTED_BUILD_STEPS
    )
    assert timings.counting_wall_seconds >= counting_delay
    assert timings.wall_seconds <= elapsed_seconds - counting_delay
    constructor_step = only_step(timings, "TaxBenefitSystem.__init__")
    assert constructor_step.wall_seconds <= timings.wall_seconds


def test_a_parameter_copy_made_anywhere_records_the_size_of_the_copy():
    tree = ParameterNode(
        "root",
        data={
            "rate": {"values": {"2020-01-01": 0.1, "2021-01-01": 0.2}},
            "thresholds": {"lower": {"values": {"2020-01-01": 100}}},
            "tax_scale": {
                "brackets": [
                    {
                        "threshold": {"values": {"2020-01-01": 0}},
                        "rate": {"values": {"2020-01-01": 0.1}},
                    },
                    {
                        "threshold": {"values": {"2020-01-01": 1000}},
                        "rate": {"values": {"2020-01-01": 0.2, "2021-01-01": 0.25}},
                    },
                ]
            },
        },
    )

    with record_step_timings() as timings:
        tree.clone()

    assert names_with_parent_names(timings) == [("ParameterNode.clone", None)]
    # Nodes: the root, "thresholds", the scale and its two brackets.
    assert timings.steps[0].counts == {
        "parameter_nodes": 5,
        "parameters": 6,
        "values": 8,
    }


def test_core_steps_a_package_constructor_runs_itself_are_recorded():
    with record_step_timings() as timings:
        PackageTaxBenefitSystem()

    assert step_names(timings)[: len(SYSTEM_BUILD_STEPS)] == SYSTEM_BUILD_STEPS
    assert names_with_parent_names(timings)[len(SYSTEM_BUILD_STEPS) :] == [
        ("ParameterNode.clone", None),
        ("uprate_parameters", None),
        ("TaxBenefitSystem.add_variables", None),
    ]


def test_steps_run_in_another_thread_during_the_block_are_not_recorded(system):
    with record_step_timings() as timings:
        thread = threading.Thread(
            target=contextvars.copy_context().run, args=(system.clone,)
        )
        thread.start()
        thread.join()

    assert timings.steps == ()


def test_steps_run_after_the_block_in_a_context_copied_inside_it_are_not_recorded(
    system,
):
    with record_step_timings() as timings:
        copied_context = contextvars.copy_context()

    copied_context.run(system.clone)

    assert timings.steps == ()
    assert timings.untimed_wall_seconds == timings.wall_seconds


def test_counting_inside_a_block_opened_within_a_step_is_left_out_of_that_step(
    system, monkeypatch
):
    counting_delay_seconds = 0.2
    count_parameter_tree = _step_timings._count_parameter_tree

    def slow_count_parameter_tree(root):
        time.sleep(counting_delay_seconds)
        return count_parameter_tree(root)

    inner_records = []

    class reform_timed_in_its_own_block(Reform):
        # apply_reform_set calls a reform class's apply with the system.
        def apply(reformed_system):
            with record_step_timings() as inner_timings:
                reformed_system.apply_reform_set(REFORM)
            inner_records.append(inner_timings)

    cloned_system = system.clone()
    monkeypatch.setattr(
        _step_timings, "_count_parameter_tree", slow_count_parameter_tree
    )
    with record_step_timings() as outer_timings:
        cloned_system.apply_reform_set(reform_timed_in_its_own_block)

    (inner_timings,) = inner_records
    # The outer block takes the inner call for a call of the step it has open.
    assert step_names(inner_timings) == ["TaxBenefitSystem.apply_reform_set"]
    assert names_with_parent_names(outer_timings) == [
        ("TaxBenefitSystem.apply_reform_set", None)
    ]
    outer_reform_step = only_step(outer_timings, "TaxBenefitSystem.apply_reform_set")
    assert outer_reform_step.wall_seconds < counting_delay_seconds
    # The outer block's count of its own step, and the inner block's count.
    assert outer_timings.counting_wall_seconds >= 2 * counting_delay_seconds


def test_a_tree_that_cannot_be_counted_leaves_the_step_completed(system, monkeypatch):
    def failing_count_parameter_tree(root):
        msg = "the tree could not be counted"
        raise RecursionError(msg)

    monkeypatch.setattr(
        _step_timings, "_count_parameter_tree", failing_count_parameter_tree
    )
    with record_step_timings() as timings:
        cloned_system = system.clone()

    assert isinstance(cloned_system.parameters, ParameterNode)
    assert names_with_parent_names(timings) == [
        ("TaxBenefitSystem.clone", None),
        ("ParameterNode.clone", "TaxBenefitSystem.clone"),
    ]
    for step in timings.steps:
        assert step.completed
        assert step.counts is None


def test_a_block_that_ends_in_another_context_still_records_its_totals():
    block = record_step_timings()
    timings = contextvars.copy_context().run(block.__enter__)

    contextvars.copy_context().run(block.__exit__, None, None, None)

    assert timings.wall_seconds is not None
    assert timings.cpu_seconds is not None


def test_steps_run_while_counting_a_tree_are_not_recorded(system, monkeypatch):
    count_parameter_tree = _step_timings._count_parameter_tree

    def count_parameter_tree_after_copying_it(root):
        # Like a country package's ``parameters`` property that copies the
        # tree when it is read.
        root.clone()
        return count_parameter_tree(root)

    cloned_system = system.clone()
    monkeypatch.setattr(
        _step_timings, "_count_parameter_tree", count_parameter_tree_after_copying_it
    )
    with record_step_timings() as timings:
        cloned_system.apply_reform_set(REFORM)

    assert names_with_parent_names(timings) == [
        ("TaxBenefitSystem.apply_reform_set", None)
    ]
    assert timings.steps[0].wall_seconds >= 0
    assert timings.steps[0].cpu_seconds >= 0
    assert timings.wall_seconds >= 0


class CountingInterrupted(BaseException):
    """Stands for an interrupt, such as KeyboardInterrupt, during counting."""


def test_an_interrupt_while_counting_still_ends_the_counted_step(system, monkeypatch):
    count_parameter_tree = _step_timings._count_parameter_tree
    counted_roots = []

    def count_parameter_tree_interrupted_once(root):
        counted_roots.append(root)
        if len(counted_roots) == 1:
            raise CountingInterrupted
        return count_parameter_tree(root)

    monkeypatch.setattr(
        _step_timings, "_count_parameter_tree", count_parameter_tree_interrupted_once
    )
    with record_step_timings() as timings:
        with pytest.raises(CountingInterrupted):
            system.clone()
        system.clone()

    assert step_names(timings) == [
        "TaxBenefitSystem.clone",
        "ParameterNode.clone",
        "TaxBenefitSystem.clone",
        "ParameterNode.clone",
    ]
    assert names_with_parent_names(timings) == [
        ("TaxBenefitSystem.clone", None),
        ("ParameterNode.clone", "TaxBenefitSystem.clone"),
        ("TaxBenefitSystem.clone", None),
        ("ParameterNode.clone", "TaxBenefitSystem.clone"),
    ]
    interrupted_system_copy, interrupted_tree_copy = timings.steps[:2]
    assert not interrupted_system_copy.completed
    # The copy itself returned; only its count was interrupted.
    assert interrupted_tree_copy.completed
    assert interrupted_tree_copy.counts is None
    assert timings.steps[3].counts is not None
