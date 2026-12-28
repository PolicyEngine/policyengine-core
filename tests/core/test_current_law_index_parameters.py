"""When a run's current law follows the index parameters that the run changes.

``test_current_law_parameters.py`` has the rule itself. These tests change an
index before and after current law is read, on a system that is built or being
built, on clones, branches and samples, and in other ways than by its value.
"""

from __future__ import annotations

import copy
import gc
import weakref
from typing import Any

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.data import Dataset
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.reforms import (
    Reform,
    parameter_changes_from_dict,
    separate_overlapping_changes,
)
from policyengine_core.simulations import _simulation_current_law
from policyengine_core.simulations.current_law_values import export_current_law_values
from policyengine_core.taxbenefitsystems import ParameterStep
from policyengine_core.taxbenefitsystems.index_parameters import (
    index_parameter_paths,
)
from policyengine_core.taxbenefitsystems.parameter_build import apply_parameter_changes
from tests.fixtures.announced_clones import clone_announced_as_a_branch
from tests.fixtures.index_parameters import (
    CURRENT_LAW_RATE,
    EARNINGS_INDEX,
    INCOME_TAX_RATE,
    PERIOD,
    PRICE_INDEX,
    SALARIES,
    SITUATION,
    SystemWithIndex,
    index_simulation_class,
    index_values,
    values_with_index,
)
from tests.fixtures.subsample_inputs import DATASET_YEAR, dataframe
from tests.fixtures.tree_kept_elsewhere import NamesItsTree, keep_tree_elsewhere

LAW_INDEX = 121


# The country with an index, whose ``parameters`` is a property.
SystemThatKeepsItsTree: Any = type(
    "SystemThatKeepsItsTree", (NamesItsTree, SystemWithIndex), {}
)


def index_reform(value):
    return Reform.from_dict({PRICE_INDEX: {"2022-01-01.2022-12-31": value}})


def rate_reform(value):
    return Reform.from_dict({INCOME_TAX_RATE: {"2022-01-01": value}})


def index_run(reform, simulation_class=None) -> Any:
    simulation_class = simulation_class or index_simulation_class()
    return simulation_class(situation=SITUATION, reform=reform)


def current_law_of(simulation):
    return index_values(simulation.current_law_system.parameters(PERIOD))


def own_values_of(simulation):
    return index_values(simulation.tax_benefit_system.parameters(PERIOD))


@pytest.fixture
def indexed_systems_built(monkeypatch):
    """Return the current-law systems core made for a run's index changes."""
    built = []
    make_system = vars(_simulation_current_law)["_system_with_index_changes"]

    def make_and_note(*arguments):
        built.append(make_system(*arguments))
        return built[-1]

    monkeypatch.setattr(
        _simulation_current_law, "_system_with_index_changes", make_and_note
    )
    return built


# ----- A reform applied later ----- #


def read_nothing(simulation):
    """Leave current law as it is."""


def read_the_system(simulation):
    return simulation.current_law_system


def read_the_simulation(simulation):
    return simulation.current_law_simulation()


def read_the_alias(simulation):
    return simulation.baseline


def read_the_branch(simulation):
    return simulation.get_branch("baseline")


@pytest.mark.parametrize(
    "read_current_law",
    [
        read_nothing,
        read_the_system,
        read_the_simulation,
        read_the_alias,
        read_the_branch,
    ],
)
@pytest.mark.parametrize("first_reform", [rate_reform(0.42), index_reform(200)])
def test_current_law_follows_an_index_reform_applied_after_it_was_read(
    first_reform, read_current_law
):
    simulation = index_run(first_reform)
    read_current_law(simulation)

    simulation.apply_reform(index_reform(300))

    copy = simulation.get_branch("baseline")
    assert copy is simulation.current_law_simulation()
    assert current_law_of(simulation)[0] == 300
    assert copy.tax_benefit_system is simulation.current_law_system
    np.testing.assert_allclose(
        copy.calculate("income_tax", PERIOD), np.array(SALARIES) * 0.15, rtol=1e-6
    )
    assert current_law_of(simulation.get_branch("later"))[0] == 300


def set_the_index(value):
    """Return a modifier function that sets the price index from 2022."""

    def modifier(parameters):
        parameters.economy.price_index.update(start="2022-01-01", value=value)
        return parameters

    return modifier


class ReadsThenSetsTheIndex(Reform):
    """A reform that reads the run's current law before it changes an index."""

    def apply(self):
        self.simulation.current_law_simulation()
        self.modify_parameters(set_the_index(300))


class SetsTheIndexThenFails(Reform):
    def apply(self):
        self.modify_parameters(set_the_index(300))
        message = "The reform stops here."
        raise RuntimeError(message)


@pytest.mark.parametrize("read_current_law", [read_nothing, read_the_simulation])
def test_current_law_follows_a_reform_that_reads_it_first(read_current_law):
    simulation = index_run(rate_reform(0.42))
    read_current_law(simulation)

    simulation.apply_reform(ReadsThenSetsTheIndex)

    assert current_law_of(simulation)[0] == 300


@pytest.mark.parametrize("read_current_law", [read_nothing, read_the_simulation])
def test_current_law_follows_the_index_that_a_failing_reform_left(read_current_law):
    simulation = index_run(rate_reform(0.42))
    read_current_law(simulation)

    with pytest.raises(RuntimeError, match="The reform stops here"):
        simulation.apply_reform(SetsTheIndexThenFails)

    assert own_values_of(simulation)[0] == 300
    assert current_law_of(simulation)[0] == 300


def test_current_law_follows_an_index_reform_that_a_branch_applies():
    """The branch shares the run's system."""
    simulation = index_run(rate_reform(0.42))
    earlier_copy = simulation.current_law_simulation()

    simulation.get_branch("other").apply_reform(index_reform(300))

    copy = simulation.current_law_simulation()
    assert copy is not earlier_copy
    assert index_values(copy.tax_benefit_system.parameters(PERIOD))[0] == 300


def test_a_clone_made_after_an_index_reform_does_not_start_with_the_earlier_copy():
    simulation = index_run(rate_reform(0.42))
    simulation.current_law_simulation()
    simulation.apply_reform(index_reform(300))

    clone = simulation.clone()

    assert "baseline" not in clone.branches
    assert current_law_of(clone)[0] == 300


def test_current_law_values_can_be_supplied_again_after_an_index_reform():
    """Core refuses them once it has calculated without them."""
    simulation = index_run(rate_reform(0.42))
    simulation.current_law_simulation()
    supplied = export_current_law_values(index_run(None, type(simulation)), "2022")
    with pytest.raises(ValueError, match="has built it"):
        simulation.supply_current_law_values(supplied)

    simulation.apply_reform(index_reform(300))

    simulation.supply_current_law_values(supplied)


def test_reading_current_law_does_not_read_the_run_s_parameters_without_a_mark():
    simulation: Any = Simulation(situation=SITUATION, reform=rate_reform(0.42))
    keep_tree_elsewhere(simulation.tax_benefit_system)

    simulation.current_law_simulation()
    system_read = simulation.current_law_system

    assert system_read is Simulation.default_tax_benefit_system_instance
    assert simulation.tax_benefit_system.reads_of_parameters == 0


def test_a_clone_with_the_run_s_system_follows_its_index_reform():
    simulation = index_run(rate_reform(0.42))
    clone = simulation.clone(clone_tax_benefit_system=False)
    clone.current_law_simulation()

    simulation.apply_reform(index_reform(300))

    assert current_law_of(clone)[0] == 300


def test_applying_a_reform_does_not_read_the_parameters():
    """A country package can copy its whole tree when a reform reads it."""
    simulation = index_run(rate_reform(0.42))
    simulation.current_law_simulation()
    keep_tree_elsewhere(simulation.tax_benefit_system)
    reads = []

    class ReadsNoParameter(Reform):
        def apply(self):
            reads.append(self.reads_of_parameters)

    simulation.apply_reform(ReadsNoParameter)
    reads.append(simulation.tax_benefit_system.reads_of_parameters)

    assert reads == [0, 0]


def test_an_index_reform_keeps_a_branch_registered_as_baseline():
    """Another branch can be registered under the name of the copy it replaces."""
    simulation = index_run(rate_reform(0.42))
    simulation.current_law_simulation()
    registered = simulation.get_branch("registered")
    simulation.branches["baseline"] = registered

    simulation.apply_reform(index_reform(300))

    assert simulation.get_branch("baseline") is registered


def test_a_reform_of_no_index_keeps_the_current_law_copy():
    simulation = index_run(index_reform(220))
    copy = simulation.current_law_simulation()

    simulation.apply_reform(rate_reform(0.42))

    assert simulation.current_law_simulation() is copy


def test_a_reform_applied_later_keeps_a_simulation_assigned_to_baseline():
    simulation = index_run(rate_reform(0.42))
    simulation.baseline = assigned = index_run(None, type(simulation))

    simulation.apply_reform(index_reform(300))

    assert simulation.current_law_simulation() is assigned
    assert current_law_of(simulation) == values_with_index(LAW_INDEX)


# ----- What grows from the index ----- #


def give_the_class_a_reform(simulation_class, reform):
    return index_run(reform, simulation_class)


def give_a_simulation_both(simulation_class, reform):
    return simulation_class(
        tax_benefit_system=simulation_class.default_tax_benefit_system(),
        reform=reform,
        situation=SITUATION,
    )


def apply_to_a_simulation(simulation_class, reform):
    simulation = index_run(rate_reform(0.42), simulation_class)
    simulation.apply_reform(reform)
    return simulation


@pytest.mark.parametrize(
    "make_run", [give_the_class_a_reform, give_a_simulation_both, apply_to_a_simulation]
)
def test_an_index_change_alone_leaves_no_difference_from_current_law(make_run):
    """A reform of a built system leaves grown amounts, so current law does too."""
    simulation = make_run(index_simulation_class(), index_reform(220))

    expected = values_with_index(220)
    if make_run is not give_the_class_a_reform:
        expected = (220, *values_with_index(LAW_INDEX)[1:])

    assert own_values_of(simulation)[:3] == expected[:3]
    assert current_law_of(simulation) == expected


def test_current_law_grows_from_the_index_the_run_grew_from():
    """The run grew from the index it was built with, not from the later one."""
    simulation = index_run(index_reform(220))

    simulation.apply_reform(index_reform(300))

    expected = (300, *values_with_index(220)[1:])
    assert own_values_of(simulation) == expected
    assert current_law_of(simulation) == expected


def test_current_law_takes_an_index_whose_own_growth_was_interrupted():
    """The part that resumes states 200, the amount it grows from, not its value."""
    grows = {"value": 200, "indexing": {"index": {"parameter": EARNINGS_INDEX}}}
    changes = parameter_changes_from_dict(
        {PRICE_INDEX: {"2020-01-01": grows, "2021-01-01.2021-12-31": 150}}
    )
    ranges = separate_overlapping_changes(changes)
    assert (ranges[-1].start, ranges[-1].value) == ("2022-01-01", 200)

    simulation = index_run(Reform.from_changes(ranges))

    # Earnings grew by 4% in 2021, and so does the amount: from 200 to 208.
    expected = (208, *map(pytest.approx, (416, 1040)), CURRENT_LAW_RATE)
    assert own_values_of(simulation) == expected
    assert current_law_of(simulation) == expected


def assign_the_law_s_values(parameters):
    """Put the law's values back without setting one."""
    values = {"2020-01-01": 100, "2021-01-01": 110, "2022-01-01": LAW_INDEX}
    law_index = Parameter(PRICE_INDEX, {"values": values})
    parameters.economy.price_index.values_list = law_index.values_list
    return parameters


def remove_the_later_values(parameters):
    index = parameters.economy.price_index
    index.update(start="2021-01-01", value=110, remove_after=True)
    return set_the_index(300)(parameters)


def put_the_children_below_another_node(parameters):
    other = ParameterNode("", data={})
    for name, child in parameters.children.items():
        other.add_child(name, child)
    return other


class AssignsTheLawSValues(Reform):
    def apply(self):
        self.modify_parameters(assign_the_law_s_values)


@pytest.mark.parametrize(
    ("later_reform", "price_index"),
    [(rate_reform(0.42), 220), (AssignsTheLawSValues, LAW_INDEX)],
)
def test_current_law_grows_from_the_index_of_the_last_build(later_reform, price_index):
    """Each call of ``apply_parameter_changes`` works out what it changes."""
    simulation_class = index_simulation_class()
    system = simulation_class.default_tax_benefit_system()
    apply_parameter_changes(system, index_reform(220))
    apply_parameter_changes(system, later_reform)

    simulation = simulation_class(
        situation=SITUATION, tax_benefit_system=system, reform=rate_reform(0.3)
    )

    assert own_values_of(simulation) == values_with_index(price_index, rate=0.3)
    assert current_law_of(simulation) == values_with_index(price_index)


@pytest.mark.parametrize(
    ("modifier", "price_index"),
    [
        (assign_the_law_s_values, LAW_INDEX),
        (remove_the_later_values, 300),
        (put_the_children_below_another_node, 220),
    ],
)
def test_current_law_grows_as_the_run_did_after_its_index_is_replaced(
    modifier, price_index
):
    class ModifiesTheParameters(Reform):
        def apply(self):
            self.modify_parameters(modifier)

    simulation = index_run(index_reform(220))

    simulation.apply_reform(ModifiesTheParameters)

    expected = (price_index, *values_with_index(220)[1:])
    assert own_values_of(simulation) == expected
    assert current_law_of(simulation) == expected


def add_one_to_the_index(system, _changed_paths):
    for value in system.parameters.economy.price_index.values_list:
        value.value += 1


class SystemWithIndexStep(SystemWithIndex):
    parameter_steps = (
        ParameterStep(
            "add_one_to_the_index",
            add_one_to_the_index,
            after="backdate",
            runs_again_after_changes=True,
        ),
    )


def test_current_law_keeps_what_a_build_step_made_of_an_index():
    """The step ran on the first change, and not on the later one."""

    class SimulationWithIndexStep(index_simulation_class()):
        default_tax_benefit_system = SystemWithIndexStep
        default_tax_benefit_system_instance = SystemWithIndexStep()

    simulation = index_run(index_reform(220), SimulationWithIndexStep)
    simulation.apply_reform(Reform.from_dict({PRICE_INDEX: {"2023-01-01": 300}}))

    for system in (simulation.tax_benefit_system, simulation.current_law_system):
        index = system.parameters.economy.price_index
        assert [index("2022-01-01"), index("2023-01-01")] == [221, 300]


def test_current_law_keeps_a_build_step_s_values_when_a_reform_replaces_others():
    class SimulationWithIndexStep(index_simulation_class()):
        default_tax_benefit_system = SystemWithIndexStep
        default_tax_benefit_system_instance = SystemWithIndexStep()

    def replace_the_values_from_2022(parameters):
        index = parameters.economy.price_index
        index.values_list = [
            value for value in index.values_list if value.instant_str < "2022"
        ]
        index.update(start="2022-01-01", value=300)
        return parameters

    class ReplacesTheValues(Reform):
        def apply(self):
            self.modify_parameters(replace_the_values_from_2022)

    law: Any = SimulationWithIndexStep.default_tax_benefit_system_instance
    simulation = index_run(index_reform(220), SimulationWithIndexStep)
    simulation.apply_reform(ReplacesTheValues)

    for system in (simulation.tax_benefit_system, simulation.current_law_system):
        index = system.parameters.economy.price_index
        assert [index(f"{year}-01-01") for year in (2020, 2021, 2022)] == [
            101,
            111,
            300,
        ]
        assert [change.value for change in index.reform_values] == [300]
    shared_index = law.parameters.economy.price_index
    assert not {id(value) for value in shared_index.values_list} & {
        id(value) for value in index.values_list
    }


def put_a_copy_of_the_tree_in_place(system, _changed_paths):
    system.parameters = system.parameters.clone()


class SystemWhoseStepReplacesTheTree(SystemWithIndex):
    parameter_steps = (
        ParameterStep(
            "put_a_copy_of_the_tree_in_place",
            put_a_copy_of_the_tree_in_place,
            after="backdate",
            runs_again_after_changes=True,
        ),
    )


def test_current_law_grows_from_an_index_when_a_build_step_replaces_the_tree():
    class SimulationWhoseStepReplacesTheTree(index_simulation_class()):
        default_tax_benefit_system = SystemWhoseStepReplacesTheTree
        default_tax_benefit_system_instance = SystemWhoseStepReplacesTheTree()

    simulation = index_run(index_reform(220), SimulationWhoseStepReplacesTheTree)

    assert own_values_of(simulation) == values_with_index(220)
    assert current_law_of(simulation) == values_with_index(220)


# ----- Branches, clones and samples ----- #


def test_a_deep_copy_calculates_current_law_after_it_was_read():
    """Reading it makes the current-law simulation read-only."""
    simulation = index_run(index_reform(220))
    simulation.current_law_simulation()

    copied = copy.deepcopy(simulation)

    np.testing.assert_allclose(
        copied.current_law_simulation().calculate("income_tax", PERIOD),
        np.array(SALARIES) * CURRENT_LAW_RATE,
    )


def test_a_branch_made_before_baseline_is_assigned_keeps_its_current_law():
    """It needs no index parameter: the branch reads the shared system, as before."""
    simulation_class = index_simulation_class()
    simulation = index_run(rate_reform(0.42), simulation_class)
    branch = simulation.get_branch("made before")
    other_system = simulation_class.default_tax_benefit_system(reform=rate_reform(0.3))
    simulation.baseline = simulation_class(
        situation=SITUATION, tax_benefit_system=other_system
    )
    shared_system = simulation_class.default_tax_benefit_system_instance

    assert branch.current_law_system is shared_system
    assert branch.current_law_simulation().tax_benefit_system is shared_system
    assert branch.current_law_system is shared_system
    assert simulation.current_law_system is other_system


def test_a_branch_made_before_baseline_is_assigned_follows_an_index_reform():
    simulation = index_run(rate_reform(0.42))
    branch = simulation.get_branch("made before")
    simulation.baseline = index_run(None, type(simulation))
    branch.current_law_simulation()

    simulation.apply_reform(index_reform(300))

    assert own_values_of(branch)[0] == 300
    assert current_law_of(branch)[0] == 300


@pytest.mark.parametrize("has_a_record", [True, False])
def test_a_failed_build_leaves_the_simulation_s_own_record(monkeypatch, has_a_record):
    simulation = index_run(rate_reform(0.42))
    branch = simulation.get_branch("made before")
    simulation.baseline = assigned = index_run(None, type(simulation))
    if not has_a_record:
        del vars(simulation)["_current_law"]

    def fail_to_build():
        message = "No current law."
        raise RuntimeError(message)

    with monkeypatch.context() as patched:
        patched.setattr(simulation, "_build_current_law_simulation", fail_to_build)
        with pytest.raises(RuntimeError, match="No current law"):
            branch.current_law_simulation()

    if has_a_record:
        assert simulation.current_law_simulation() is assigned
    else:
        assert simulation.current_law_simulation() is branch.current_law_simulation()


def take_a_clone(simulation):
    return simulation.clone()


def take_a_branch(simulation):
    return simulation.get_branch("other", clone_system=True)


def take_an_announced_clone_of_a_clone(simulation):
    return clone_announced_as_a_branch(simulation.clone())


@pytest.mark.parametrize("read_first", [read_the_system, read_the_simulation])
@pytest.mark.parametrize(
    "take",
    [
        take_a_clone,
        take_a_branch,
        clone_announced_as_a_branch,
        take_an_announced_clone_of_a_clone,
    ],
)
def test_a_run_s_current_law_system_is_made_once(
    indexed_systems_built, read_first, take
):
    simulation = index_run(index_reform(220))
    read_first(simulation)

    other = take(simulation)

    assert current_law_of(other) == values_with_index(220)
    assert current_law_of(simulation) == values_with_index(220)
    other.current_law_simulation()
    assert len(indexed_systems_built) == 1


@pytest.mark.parametrize("read_first", [read_the_system, read_the_simulation])
def test_a_sample_keeps_the_run_s_current_law_system(indexed_systems_built, read_first):
    simulation: Any = index_simulation_class()(
        dataset=Dataset.from_dataframe(dataframe(), DATASET_YEAR),
        reform=index_reform(220),
    )
    read_first(simulation)

    simulation.subsample(n=3, seed=1, time_period=DATASET_YEAR)

    assert current_law_of(simulation) == values_with_index(220)
    copy = simulation.current_law_simulation()
    assert copy.tax_benefit_system is simulation.current_law_system
    assert copy.household.count == simulation.household.count
    assert len(indexed_systems_built) == 1


class BuildsAnotherSimulation(Simulation):
    """A country whose current-law copy isn't a branch of the run."""

    def _build_current_law_simulation(self):
        system = self._current_law_source().system()
        return type(self)(situation=SITUATION, tax_benefit_system=system)


@pytest.mark.parametrize("take", [take_a_clone, clone_announced_as_a_branch])
def test_a_clone_keeps_a_copy_that_is_not_a_branch(take):
    simulation_class = type(
        "IndexSimulation", (BuildsAnotherSimulation, index_simulation_class()), {}
    )
    simulation = index_run(index_reform(220), simulation_class)
    copy = simulation.current_law_simulation()

    assert take(simulation).current_law_simulation() is copy


def test_a_clone_keeps_its_copy_of_the_copy():
    simulation = index_run(index_reform(220))
    simulation.current_law_simulation()

    clone = simulation.clone()
    copy = clone.branches["baseline"]

    assert clone.current_law_simulation() is copy


def test_a_sample_keeps_the_system_of_a_branch_registered_as_baseline():
    simulation: Any = index_simulation_class()(
        dataset=Dataset.from_dataframe(dataframe(), DATASET_YEAR),
        reform=index_reform(220),
    )
    registered = simulation.get_branch("registered", clone_system=True)
    simulation.branches["baseline"] = registered

    simulation.subsample(n=3, seed=1, time_period=DATASET_YEAR)

    assert simulation.current_law_system is registered.tax_benefit_system


def as_saved_by_an_earlier_core(simulation):
    """Take away what an earlier core's simulation of current law doesn't have."""
    record = simulation._current_law_source()
    vars(record).pop("indexed_system", None)
    vars(record.simulation or simulation).pop("_built_for_index_changes", None)
    return simulation


def test_a_record_saved_by_an_earlier_core_still_works():
    simulation = as_saved_by_an_earlier_core(index_run(index_reform(220)))

    assert current_law_of(simulation.get_branch("other")) == values_with_index(220)
    clone = as_saved_by_an_earlier_core(simulation).clone()
    assert current_law_of(clone) == values_with_index(220)


def test_a_copy_saved_by_an_earlier_core_is_kept():
    simulation = index_run(rate_reform(0.42))
    copy = simulation.current_law_simulation()

    as_saved_by_an_earlier_core(simulation)

    assert simulation.current_law_simulation() is copy


def test_a_run_s_current_law_system_keeps_no_other_simulation():
    simulation_class = index_simulation_class()
    earlier_simulation = index_run(None, simulation_class)
    earlier = weakref.ref(earlier_simulation)
    simulation = index_run(index_reform(220), simulation_class)
    simulation.current_law_simulation()

    del earlier_simulation
    index_run(None, simulation_class)  # The shared system's last simulation now.
    gc.collect()

    assert earlier() is None


@pytest.mark.parametrize("make_run", [give_the_class_a_reform, apply_to_a_simulation])
def test_the_shared_system_keeps_its_values_wherever_its_tree_is(make_run):
    """``clone`` doesn't copy a tree that a system keeps elsewhere."""

    class SimulationOfSystemsThatKeepTheirTree(index_simulation_class()):
        default_tax_benefit_system = SystemThatKeepsItsTree
        default_tax_benefit_system_instance = SystemThatKeepsItsTree()

    simulation = make_run(SimulationOfSystemsThatKeepTheirTree, index_reform(220))
    assert current_law_of(simulation)[0] == 220

    later_run = index_run(rate_reform(0.42), SimulationOfSystemsThatKeepTheirTree)
    assert own_values_of(later_run) == values_with_index(LAW_INDEX, rate=0.42)
    assert current_law_of(later_run) == values_with_index(LAW_INDEX)


# ----- Finding the marked parameters ----- #


def add_a_region(system):
    """Copy the economy to another place, where its parameters keep their names."""
    system.parameters.add_child("region", system.parameters.economy.clone())


class SystemWithRegion(SystemWithIndex):
    parameter_steps = (ParameterStep("add_a_region", add_a_region, after="load"),)


def test_a_marked_parameter_is_found_by_its_path():
    class RegionSimulation(index_simulation_class()):
        default_tax_benefit_system = SystemWithRegion
        default_tax_benefit_system_instance = SystemWithRegion()

    simulation = index_run(
        Reform.from_dict({"region.price_index": {"2022-01-01": 220}}), RegionSimulation
    )
    current_law = simulation.current_law_system.parameters(PERIOD)

    assert index_parameter_paths(
        RegionSimulation.default_tax_benefit_system_instance
    ) == (PRICE_INDEX, "region.price_index")
    assert current_law.region.price_index == 220
    assert index_values(current_law) == values_with_index(LAW_INDEX)


OLD_INDEX_PATHS = {"economy.old_index": PRICE_INDEX}


class SystemWithAnOldIndexName(SystemWithIndex):
    parameter_aliases = OLD_INDEX_PATHS


@pytest.mark.parametrize("make_run", [give_the_class_a_reform, apply_to_a_simulation])
def test_an_index_that_a_reform_names_by_its_old_path_is_found(make_run):
    class SimulationWithAnOldIndexName(index_simulation_class()):
        default_tax_benefit_system = SystemWithAnOldIndexName
        default_tax_benefit_system_instance = SystemWithAnOldIndexName()

    reform = Reform.from_dict({"economy.old_index": {"2022-01-01": 220}})
    simulation = make_run(SimulationWithAnOldIndexName, reform)

    assert own_values_of(simulation)[0] == 220
    assert current_law_of(simulation)[:3] == own_values_of(simulation)[:3]
    # The run's current-law system knows the old name too.
    assert simulation.current_law_system.parameters(PERIOD).economy.old_index == 220


@pytest.mark.parametrize("name", [PRICE_INDEX, "chained_index", INCOME_TAX_RATE])
def test_a_parameter_put_in_an_index_s_place_is_found_by_its_path(name):
    """Its name can be another parameter's, or none's."""

    def replace_the_index(parameters):
        chained_index: Any = Parameter(name, {"values": {"2020-01-01": 100}})
        parameters.economy.children["price_index"] = chained_index
        parameters.economy.price_index = chained_index
        chained_index.parent = parameters.economy
        chained_index.update(start="2022-01-01", value=220)
        return parameters

    class ReplacesTheIndex(Reform):
        def apply(self):
            self.modify_parameters(replace_the_index)

    simulation = index_run(ReplacesTheIndex)

    assert current_law_of(simulation) == values_with_index(220)


def test_an_index_that_a_reform_removes_stays_in_current_law():
    def remove_the_economy(parameters):
        for node, name in (
            (parameters.benefits, "indexed_amount"),
            (parameters, "economy"),
        ):
            del node.children[name]
            delattr(node, name)
        return parameters

    class RemovesTheIndex(Reform):
        def apply(self):
            self.modify_parameters(remove_the_economy)

    simulation = index_run(RemovesTheIndex)

    assert current_law_of(simulation) == values_with_index(LAW_INDEX)


@pytest.mark.parametrize("mark", [False, "no", 1, None])
def test_only_true_marks_an_index(mark):
    class SystemWithAnotherMark(CountryTaxBenefitSystem):
        def load_parameters(self, path_to_yaml_dir):
            super().load_parameters(path_to_yaml_dir)
            assert self.parameters is not None
            data = {"values": {"2020-01-01": 1}, "metadata": {"index_parameter": mark}}
            self.parameters.add_child("index", Parameter("index", data))

    assert index_parameter_paths(SystemWithAnotherMark()) == ()


def test_each_tree_s_marks_are_listed_once():
    system: Any = SystemWithIndex()
    assert index_parameter_paths(system) == (PRICE_INDEX,)
    system.parameters.economy.earnings_index.metadata["index_parameter"] = True

    assert index_parameter_paths(system) == (PRICE_INDEX,)
    assert set(index_parameter_paths(system.clone())) == {PRICE_INDEX, EARNINGS_INDEX}


def test_the_marks_of_a_scale_s_values_are_listed_by_bracket():
    system: Any = SystemWithIndex()
    scale = system.parameters.taxes.social_security_contribution
    scale.brackets[1].threshold.metadata["index_parameter"] = True

    assert set(index_parameter_paths(system)) == {
        PRICE_INDEX,
        "taxes.social_security_contribution[1].threshold",
    }
