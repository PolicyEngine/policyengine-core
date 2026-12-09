"""Step timings for building a system, deriving a reform and loading parameters.

``record_step_timings`` records, while its ``with`` block runs, how long each
step core runs to build a tax-benefit system, derive a reform system and load
and process parameters takes, wherever the step is called from. A step that
produces a parameter tree also records the tree's size after the step.
"""

from __future__ import annotations

import json
import time

import pytest

from policyengine_core import StepTiming, StepTimings, record_step_timings
from policyengine_core import _step_timings
from policyengine_core.country_template import (
    COUNTRY_DIR,
    CountryTaxBenefitSystem,
    Simulation,
)
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.reforms import Reform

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
        raise ValueError("the reform could not be applied")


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
    assert step_names(outer_timings) == SYSTEM_BUILD_STEPS + [
        "TaxBenefitSystem.clone",
        "ParameterNode.clone",
    ]
    clone_step = outer_timings.steps[len(SYSTEM_BUILD_STEPS)]
    assert clone_step.parent_index is None
    assert outer_timings.steps[-1].parent_index == clone_step.index
    assert inner_timings.wall_seconds <= outer_timings.wall_seconds


def test_a_step_that_raises_is_recorded_as_not_completed(system):
    with pytest.raises(ValueError, match="the reform could not be applied"):
        with record_step_timings() as timings:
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
