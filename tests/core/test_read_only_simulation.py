"""A simulation made read-only with ``make_read_only()``.

A read-only simulation still calculates values it does not hold yet, and
keeps them. It refuses everything that would change its inputs, its stored
values or its tax-benefit system:

- ``set_input`` and ``delete_arrays`` (on the simulation or a holder),
  ``drop_computed_arrays``, ``invalidate_cache_entry``, ``apply_reform``,
  ``subsample``, ``build_from_dataset``, ``build_from_populations``,
  ``SimulationBuilder`` building into it, the ``set_input`` helpers, and
  assigning or deleting ``tax_benefit_system`` raise
  ``ReadOnlySimulationError`` and change nothing;
- every array it stores is non-writable, in memory or on disk, and so is a
  value it reads from the macro cache, so writing into one in place raises
  numpy's ``ValueError``;
- a parameter change after ``make_read_only()`` (an update anywhere in its
  parameter tree, or a new tree) makes its next calculation raise.

A branch it makes with ``get_branch`` is part of it, but private: the branch
is not kept in its ``branches``, so nothing done through the branch stays in
the read-only simulation. The branch is not read-only itself.
"""

from __future__ import annotations

import copy
import pickle
import types
import warnings

import numpy as np
import pytest

from policyengine_core import errors, periods
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Microsimulation,
    Simulation,
)
from policyengine_core.country_template.entities import Person
from policyengine_core.country_template.reforms.removal_basic_income import (
    removal_basic_income,
)
from policyengine_core.experimental import MemoryConfig
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from policyengine_core.variables import Variable
from tests.fixtures.simulation_copy import COPIERS, DoubleIncomeTaxRate

PERIOD = "2022-01"
INSTANT = periods.instant("2022-01-01")
BASELINE_INCOME_TAX_RATE = 0.15
REFORM_INCOME_TAX_RATE = 0.42
SALARY = [4000.0, 2500.0]
OTHER_SALARY = [1000.0, 3000.0]
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: SALARY[0]}, "age": {PERIOD: 40}},
        "b": {"salary": {PERIOD: SALARY[1]}, "age": {PERIOD: 30}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}
OUTPUTS = ["income_tax", "disposable_income", "total_taxes", "household_income"]


@pytest.fixture(scope="module")
def shared_system():
    """Return a system the tests in this module read but never change."""
    return CountryTaxBenefitSystem()


def build_simulation(tax_benefit_system) -> Simulation:
    return Simulation(tax_benefit_system=tax_benefit_system, situation=SITUATION)


def stored_values(simulation) -> dict:
    """Return a copy of every array the simulation's holders store, memory and disk.

    The copies are keyed by (variable name, branch name, period).
    """
    values = {}
    for population in simulation.populations.values():
        for variable_name, holder in population._holders.items():
            for branch_name, period in holder.get_known_branch_periods():
                array = holder._get_array_from_storage(period, branch_name)
                values[(variable_name, branch_name, str(period))] = np.array(
                    array, copy=True
                )
    return values


def stored_arrays(simulation) -> dict:
    """Return the array objects the simulation's in-memory storages hold."""
    return {
        (variable_name, key): array
        for population in simulation.populations.values()
        for variable_name, holder in population._holders.items()
        for key, array in holder._memory_storage._arrays.items()
    }


def assert_same_values(before: dict, after: dict) -> None:
    assert before.keys() == after.keys()
    for key, array in after.items():
        assert np.array_equal(array, before[key]), key


# ----- The flag ----- #


def test_a_simulation_is_read_only_only_once_made_read_only(shared_system):
    simulation = build_simulation(shared_system)
    assert simulation.read_only is False

    simulation.make_read_only()

    assert simulation.read_only is True


def test_a_clone_of_a_read_only_simulation_is_not_read_only(shared_system):
    simulation = build_simulation(shared_system)
    simulation.make_read_only()

    clone = simulation.clone()
    clone.set_input("salary", PERIOD, OTHER_SALARY)

    assert clone.read_only is False
    assert clone.calculate("salary", PERIOD).tolist() == OTHER_SALARY
    assert clone.calculate("salary", PERIOD).flags.writeable
    assert simulation.calculate("salary", PERIOD).tolist() == SALARY


# ----- Refused operations ----- #


def _finalize_builder_persons_into(simulation) -> None:
    builder = SimulationBuilder()
    builder.add_person_entity(simulation.persons.entity, {"x": {}, "y": {}, "z": {}})
    builder.finalize_variables_init(simulation.persons)


REFUSED_OPERATIONS = [
    pytest.param(
        lambda simulation: simulation.set_input("salary", PERIOD, OTHER_SALARY),
        id="set_input",
    ),
    pytest.param(
        lambda simulation: simulation.get_holder("salary").set_input(
            periods.period(PERIOD), OTHER_SALARY
        ),
        id="holder-set_input",
    ),
    pytest.param(
        lambda simulation: simulation.delete_arrays("salary", PERIOD),
        id="delete_arrays-one-period",
    ),
    pytest.param(
        lambda simulation: simulation.delete_arrays("income_tax"),
        id="delete_arrays-every-period",
    ),
    pytest.param(
        lambda simulation: simulation.get_holder("income_tax").delete_arrays(),
        id="holder-delete_arrays",
    ),
    pytest.param(
        lambda simulation: simulation.drop_computed_arrays(),
        id="drop_computed_arrays",
    ),
    pytest.param(
        lambda simulation: simulation.apply_reform(removal_basic_income),
        id="apply_reform",
    ),
    pytest.param(
        lambda simulation: simulation.subsample(n=1),
        id="subsample",
    ),
    pytest.param(
        lambda simulation: simulation.build_from_dataset(),
        id="build_from_dataset",
    ),
    pytest.param(
        lambda simulation: simulation.build_from_populations(
            simulation.tax_benefit_system.instantiate_entities()
        ),
        id="build_from_populations",
    ),
    pytest.param(
        lambda simulation: setattr(
            simulation,
            "tax_benefit_system",
            simulation.tax_benefit_system.clone(),
        ),
        id="assign-tax_benefit_system",
    ),
    pytest.param(
        lambda simulation: delattr(simulation, "tax_benefit_system"),
        id="delete-tax_benefit_system",
    ),
    pytest.param(
        # The next calculation would delete the value (see
        # ``purge_cache_of_invalid_values``).
        lambda simulation: simulation.invalidate_cache_entry(
            "salary", periods.period(PERIOD)
        ),
        id="invalidate_cache_entry",
    ),
    pytest.param(
        lambda simulation: SimulationBuilder().build_from_dict(
            simulation.tax_benefit_system,
            {
                "persons": {"x": {}, "y": {}, "z": {}},
                "households": {"h": {"parents": ["x", "y"], "children": ["z"]}},
            },
            simulation,
        ),
        id="builder-entities-into-it",
    ),
    pytest.param(
        lambda simulation: SimulationBuilder().build_from_dict(
            simulation.tax_benefit_system,
            {"salary": {PERIOD: [1.0, 2.0, 3.0, 4.0, 5.0]}},
            simulation,
        ),
        id="builder-variables-into-it",
    ),
    pytest.param(
        lambda simulation: set_input_divide_by_period(
            simulation.get_holder("salary"),
            periods.period("2022"),
            np.array([12000.0, 24000.0]),
        ),
        id="set_input_divide_by_period",
    ),
    pytest.param(
        lambda simulation: set_input_dispatch_by_period(
            simulation.get_holder("salary"),
            periods.period("2022"),
            np.array([1000.0, 2000.0]),
        ),
        id="set_input_dispatch_by_period",
    ),
    pytest.param(
        _finalize_builder_persons_into,
        id="builder-finalize_variables_init",
    ),
]


def population_structure(simulation) -> dict:
    """Each population's size, IDs and memberships."""
    return {
        key: (
            population.count,
            list(population.ids),
            None if population.entity.is_person else list(population.members_entity_id),
        )
        for key, population in simulation.populations.items()
    }


@pytest.mark.parametrize("refused_operation", REFUSED_OPERATIONS)
def test_a_read_only_simulation_refuses_the_operation_and_changes_nothing(
    refused_operation,
):
    simulation = build_simulation(CountryTaxBenefitSystem())
    for output in OUTPUTS:
        simulation.calculate(output, PERIOD)
    simulation.make_read_only()
    values_before = stored_values(simulation)
    system_before = simulation.tax_benefit_system
    parameters_before = system_before.parameters
    populations_before = dict(simulation.populations)
    variables_before = dict(system_before.variables)
    branches_before = dict(simulation.branches)
    start_instant_before = simulation.start_instant
    structure_before = population_structure(simulation)

    with pytest.raises(errors.ReadOnlySimulationError):
        refused_operation(simulation)

    assert population_structure(simulation) == structure_before

    assert_same_values(values_before, stored_values(simulation))
    assert simulation.tax_benefit_system is system_before
    assert simulation.tax_benefit_system.parameters is parameters_before
    assert simulation.tax_benefit_system.variables == variables_before
    assert simulation.populations == populations_before
    assert simulation.branches == branches_before
    assert simulation.start_instant == start_instant_before
    # It still calculates, and gives what it gave before.
    for output in OUTPUTS:
        assert np.array_equal(
            simulation.calculate(output, PERIOD),
            values_before[(output, "default", PERIOD)],
        )


# ----- Non-writable arrays ----- #


def test_inputs_stored_before_make_read_only_become_non_writable(shared_system):
    simulation = build_simulation(shared_system)
    salary = simulation.get_array("salary", PERIOD)

    simulation.make_read_only()

    assert not salary.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        salary[0] = 0.0
    assert simulation.calculate("salary", PERIOD).tolist() == SALARY


def test_values_calculated_before_make_read_only_become_non_writable(shared_system):
    simulation = build_simulation(shared_system)
    income_tax = simulation.calculate("income_tax", PERIOD)
    expected = np.array(income_tax, copy=True)

    simulation.make_read_only()

    assert not simulation.get_array("income_tax", PERIOD).flags.writeable
    # A repeated calculation is answered from the simulation's fast cache.
    repeated = simulation.calculate("income_tax", PERIOD)
    assert not repeated.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        repeated += 1
    assert np.array_equal(simulation.calculate("income_tax", PERIOD), expected)


def test_every_array_a_read_only_simulation_stores_is_non_writable(shared_system):
    simulation = build_simulation(shared_system)
    simulation.make_read_only()

    disposable_income = simulation.calculate("disposable_income", PERIOD)
    simulation.calculate("household_income", PERIOD)

    assert not disposable_income.flags.writeable
    arrays = stored_arrays(simulation)
    assert ("disposable_income", f"default:{PERIOD}") in arrays
    for key, array in arrays.items():
        assert not array.flags.writeable, key


class salary_doubled_in_place(Variable):
    value_type = float
    entity = Person
    definition_period = periods.MONTH
    label = "Salary doubled by writing into the salary array it read"

    def formula(person, period, parameters):
        salary = person("salary", period)
        salary *= 2
        return salary


def test_a_formula_writing_into_an_array_it_read_raises():
    system = CountryTaxBenefitSystem()
    system.add_variable(salary_doubled_in_place)
    simulation = build_simulation(system)
    simulation.make_read_only()

    with pytest.raises(ValueError, match="read-only"):
        simulation.calculate("salary_doubled_in_place", PERIOD)

    assert simulation.calculate("salary", PERIOD).tolist() == SALARY


class salary_as_masked_array(Variable):
    value_type = float
    entity = Person
    definition_period = periods.MONTH
    label = "Salary, returned as a masked array"

    def formula(person, period, parameters):
        return np.ma.masked_array(person("salary", period))


def _assert_mask_refuses_changes(stored) -> None:
    assert isinstance(stored, np.ma.MaskedArray)
    with pytest.raises(ValueError, match="read-only"):
        stored[0] = np.ma.masked
    with pytest.raises(ValueError, match="read-only"):
        stored.mask = [True, False]
    assert not np.ma.getmaskarray(stored).any()


@pytest.mark.parametrize(
    "masked_salary",
    [
        pytest.param(np.ma.masked_array(SALARY), id="no-mask"),
        pytest.param(np.ma.masked_array(SALARY, mask=[False, False]), id="mask"),
    ],
)
def test_a_masked_array_stored_before_make_read_only_refuses_masking(
    shared_system, masked_salary
):
    simulation = build_simulation(shared_system)
    simulation.set_input("salary", PERIOD, masked_salary)
    simulation.make_read_only()

    _assert_mask_refuses_changes(simulation.get_array("salary", PERIOD))


def test_a_masked_array_a_read_only_simulation_calculates_refuses_masking():
    system = CountryTaxBenefitSystem()
    system.add_variable(salary_as_masked_array)
    simulation = build_simulation(system)
    simulation.make_read_only()

    simulation.calculate("salary_as_masked_array", PERIOD)

    _assert_mask_refuses_changes(simulation.get_array("salary_as_masked_array", PERIOD))


def _simulation_storing_on_disk(tax_benefit_system) -> Simulation:
    simulation = build_simulation(tax_benefit_system)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Every holder made from here on stores its values on disk.
        simulation.memory_config = MemoryConfig(max_memory_occupation=0)
    return simulation


def test_values_stored_on_disk_before_make_read_only_read_back_non_writable(
    shared_system,
):
    simulation = _simulation_storing_on_disk(shared_system)
    simulation.calculate("income_tax", PERIOD)
    assert simulation.get_holder("income_tax")._disk_storage.has(periods.period(PERIOD))

    simulation.make_read_only()

    stored = simulation.get_array("income_tax", PERIOD)
    assert not stored.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        stored[0] = 0.0


def test_values_a_read_only_simulation_stores_on_disk_are_non_writable(
    shared_system,
):
    simulation = _simulation_storing_on_disk(shared_system)
    simulation.make_read_only()

    income_tax = simulation.calculate("income_tax", PERIOD)

    assert simulation.get_holder("income_tax")._disk_storage.has(periods.period(PERIOD))
    assert not income_tax.flags.writeable
    assert not simulation.get_array("income_tax", PERIOD).flags.writeable


def test_the_first_read_of_an_array_shared_with_another_simulation_is_non_writable(
    shared_system,
):
    simulation = build_simulation(shared_system)
    simulation.calculate("income_tax", PERIOD)
    # A branch starts by sharing its parent's arrays, and copies each one the
    # first time it reads it.
    branch = simulation.get_branch("made_read_only_later")
    branch.make_read_only()

    income_tax = branch.get_array("income_tax", PERIOD)

    assert not income_tax.flags.writeable
    assert not branch.calculate("salary", PERIOD).flags.writeable


def test_a_read_only_branch_keeps_its_values_when_its_parent_writes_in_place(
    shared_system,
):
    parent = build_simulation(shared_system)
    income_tax = np.array(parent.calculate("income_tax", PERIOD), copy=True)
    branch = parent.get_branch("made_read_only_later")
    branch.make_read_only()

    # The parent is not read-only: a formula there could write into a value
    # it stores, which the branch shared until it first read it.
    parent.get_array("income_tax", PERIOD)[0] = -1.0

    assert np.array_equal(branch.get_array("income_tax", PERIOD), income_tax)
    assert np.array_equal(branch.calculate("income_tax", PERIOD), income_tax)


# ----- Simulations that are not read-only ----- #


def test_updating_a_clone_of_a_subtree_leaves_the_original_tree_unmarked():
    system = CountryTaxBenefitSystem()
    assert not system.parameters.modified
    taxes_copy = system.parameters.taxes.clone()

    taxes_copy.income_tax_rate.update(start=INSTANT, value=0.5)

    assert taxes_copy.parent is None
    assert not system.parameters.modified
    assert not system.parameters.taxes.modified
    assert system.parameters.taxes.income_tax_rate(INSTANT) == BASELINE_INCOME_TAX_RATE


def test_deleting_the_system_of_a_simulation_that_is_not_read_only_still_works(
    shared_system,
):
    simulation = build_simulation(shared_system)

    del simulation.tax_benefit_system

    assert not hasattr(simulation, "tax_benefit_system")


def test_a_parents_reform_leaves_a_read_only_branch_unchanged():
    parent = build_simulation(CountryTaxBenefitSystem())
    branch = parent.get_branch("own_system", clone_system=True)
    for output in OUTPUTS:
        branch.calculate(output, PERIOD)
    branch.make_read_only()
    branch_system = branch.tax_benefit_system
    values_before = stored_values(branch)

    parent.apply_reform(removal_basic_income)

    assert branch.tax_benefit_system is branch_system
    assert_same_values(values_before, stored_values(branch))
    for output in OUTPUTS:
        assert np.array_equal(
            branch.calculate(output, PERIOD),
            values_before[(output, "own_system", PERIOD)],
        )


def test_a_parents_reform_still_clears_the_branches_of_a_read_only_branch():
    parent = build_simulation(CountryTaxBenefitSystem())
    # Both branches share the parent's system, so the reform reaches them.
    read_only_branch = parent.get_branch("read_only_branch")
    nested_branch = read_only_branch.get_branch("nested_branch")
    nested_branch.calculate("income_tax", PERIOD)
    read_only_branch.make_read_only()

    parent.apply_reform(
        {"taxes.income_tax_rate": {"2022-01-01": REFORM_INCOME_TAX_RATE}}
    )

    # The nested branch is not read-only: it recalculates under the reform.
    assert np.allclose(
        nested_branch.calculate("income_tax", PERIOD),
        np.array(SALARY) * REFORM_INCOME_TAX_RATE,
    )
    # The read-only branch keeps its values, and refuses to calculate with
    # parameters that changed under it.
    with pytest.raises(errors.ReadOnlySimulationError):
        read_only_branch.calculate("income_tax", PERIOD)


def test_a_value_read_from_the_macro_cache_is_non_writable(tmp_path, monkeypatch):
    system = CountryTaxBenefitSystem()
    simulation = build_simulation(system)
    simulation.make_read_only()
    # Serve income_tax from a macro-cache file, as a simulation built over a
    # dataset would.
    cache_file_path = tmp_path / "income_tax.h5"
    cache_file_path.touch()
    simulation.macro_cache_read = True
    simulation.dataset = types.SimpleNamespace(
        file_path=tmp_path / "dataset.h5", name="dataset"
    )
    monkeypatch.setattr(Simulation, "check_macro_cache", lambda *arguments: True)
    monkeypatch.setattr(SimulationMacroCache, "set_cache_path", lambda *arguments: None)
    monkeypatch.setattr(
        SimulationMacroCache, "get_cache_path", lambda self: cache_file_path
    )
    monkeypatch.setattr(
        SimulationMacroCache,
        "get_cache_value",
        lambda self, path: np.array([600.0, 375.0], dtype=np.float32),
    )

    income_tax = simulation.calculate("income_tax", PERIOD)

    assert income_tax.tolist() == [600.0, 375.0]
    assert not income_tax.flags.writeable


def test_assigning_read_only_directly_is_refused(shared_system):
    simulation = build_simulation(shared_system)

    with pytest.raises(AttributeError):
        simulation.read_only = True

    assert simulation.read_only is False
    assert simulation.calculate("salary", PERIOD).tolist() == SALARY


# ----- Parameter changes ----- #


def _update_income_tax_rate(system):
    system.parameters.taxes.income_tax_rate.update(start=INSTANT, value=0.5)


def _update_a_scale_bracket_rate(system):
    system.parameters.taxes.social_security_contribution.brackets[0].rate.update(
        start=INSTANT, value=0.5
    )


def _mark_a_node_modified(system):
    system.parameters.benefits.mark_as_modified()


def _mark_a_scale_modified(system):
    system.parameters.taxes.social_security_contribution.mark_as_modified()


def _assign_the_values_of_a_parameter(system):
    income_tax_rate = system.parameters.taxes.income_tax_rate
    income_tax_rate.values_list = income_tax_rate.values_list[-1:]


def _add_a_parameter(system):
    system.parameters.taxes.add_child(
        "added_rate", Parameter("taxes.added_rate", {"2000-01-01": 0.1})
    )


def _modify_parameters_with_a_dictionary(system):
    system.modify_parameters({"taxes.income_tax_rate": {"2022-01-01": 0.5}})


def _edit_values_in_place_through_modify_parameters(system):
    def replace_income_tax_rate_values(parameters):
        income_tax_rate = parameters.taxes.income_tax_rate
        income_tax_rate.values_list = income_tax_rate.values_list[-1:]
        return parameters

    system.modify_parameters(replace_income_tax_rate_values)


def _replace_the_parameter_tree(system):
    system.parameters = system.parameters.clone()


PARAMETER_CHANGES = [
    pytest.param(_update_income_tax_rate, id="parameter-update"),
    pytest.param(_update_a_scale_bracket_rate, id="scale-bracket-update"),
    pytest.param(_mark_a_node_modified, id="node-marked-modified"),
    pytest.param(_mark_a_scale_modified, id="scale-marked-modified"),
    pytest.param(_assign_the_values_of_a_parameter, id="assigned-values"),
    pytest.param(_add_a_parameter, id="added-parameter"),
    pytest.param(_modify_parameters_with_a_dictionary, id="modify_parameters-dict"),
    pytest.param(
        _edit_values_in_place_through_modify_parameters,
        id="modify_parameters-in-place-edit",
    ),
    pytest.param(_replace_the_parameter_tree, id="new-parameter-tree"),
]


@pytest.mark.parametrize("change_parameters", PARAMETER_CHANGES)
def test_a_parameter_change_after_make_read_only_makes_the_next_calculation_raise(
    change_parameters,
):
    system = CountryTaxBenefitSystem()
    simulation = build_simulation(system)
    simulation.calculate("income_tax", PERIOD)
    simulation.make_read_only()

    change_parameters(system)

    # A value it holds (answered from the fast cache) and a new one.
    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.calculate("income_tax", PERIOD)
    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.calculate("disposable_income", PERIOD)


@pytest.mark.parametrize("change_parameters", PARAMETER_CHANGES)
def test_a_parameter_change_before_make_read_only_is_accepted(change_parameters):
    system = CountryTaxBenefitSystem()
    simulation = build_simulation(system)
    change_parameters(system)

    simulation.make_read_only()

    # It calculates with the changed parameters, as a new simulation does.
    month = periods.period(PERIOD)
    assert month is not None
    np.testing.assert_array_equal(
        simulation.calculate("disposable_income", month),
        build_simulation(system).calculate("disposable_income", month),
    )


def test_a_parameter_change_on_a_branch_with_its_own_system_is_accepted(
    shared_system,
):
    simulation = build_simulation(shared_system)
    simulation.make_read_only()
    branch = simulation.get_branch("own_system", clone_system=True)

    _update_income_tax_rate(branch.tax_benefit_system)

    income_tax = simulation.calculate("income_tax", PERIOD)
    assert np.allclose(income_tax, np.array(SALARY) * BASELINE_INCOME_TAX_RATE)


def _give_the_system_a_shallow_copy_of_its_top_node(system):
    """Replace the system's parameter tree's top node with a shallow copy.

    policyengine-us does the same for each traced simulation
    (``isolate_parameter_tracing``). The copy shares the original's children,
    whose ``parent`` is still the original top node.
    """
    private_top_node = copy.copy(system.parameters)
    private_top_node._at_instant_cache = {}
    system.parameters = private_top_node
    system._parameters_at_instant_cache = {}


@pytest.mark.parametrize("change_parameters", PARAMETER_CHANGES)
def test_a_parameter_change_is_caught_when_the_top_node_is_a_shallow_copy(
    change_parameters,
):
    system = CountryTaxBenefitSystem()
    _give_the_system_a_shallow_copy_of_its_top_node(system)
    simulation = build_simulation(system)
    simulation.calculate("income_tax", PERIOD)
    simulation.make_read_only()

    change_parameters(system)

    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.calculate("income_tax", PERIOD)


def test_a_shallow_copy_of_the_top_node_made_later_is_not_a_parameter_change():
    system = CountryTaxBenefitSystem()
    simulation = build_simulation(system)
    expected = {output: simulation.calculate(output, PERIOD) for output in OUTPUTS}
    simulation.make_read_only()

    _give_the_system_a_shallow_copy_of_its_top_node(system)

    for output in OUTPUTS:
        assert np.array_equal(simulation.calculate(output, PERIOD), expected[output])


def test_a_shallow_copy_of_a_top_node_without_children_is_not_a_parameter_change():
    system = CountryTaxBenefitSystem()
    system.parameters = ParameterNode("", data={})
    system._parameters_at_instant_cache = {}
    simulation = build_simulation(system)
    simulation.make_read_only()

    _give_the_system_a_shallow_copy_of_its_top_node(system)

    assert simulation.calculate("salary", PERIOD).tolist() == SALARY


def _update_a_clone_of_a_node(system):
    taxes_copy = system.parameters.taxes.clone()
    taxes_copy.income_tax_rate.update(start=INSTANT, value=0.5)


def _update_a_clone_of_a_scale(system):
    scale_copy = system.parameters.taxes.social_security_contribution.clone()
    scale_copy.brackets[0].rate.update(start=INSTANT, value=0.5)


def _update_a_clone_of_a_parameter(system):
    rate_copy = system.parameters.taxes.income_tax_rate.clone()
    rate_copy.update(start=INSTANT, value=0.5)


@pytest.mark.parametrize(
    "update_a_clone",
    [
        pytest.param(_update_a_clone_of_a_node, id="node"),
        pytest.param(_update_a_clone_of_a_scale, id="scale"),
        pytest.param(_update_a_clone_of_a_parameter, id="parameter"),
    ],
)
def test_updating_a_clone_of_a_subtree_is_not_a_change_to_the_tree(update_a_clone):
    system = CountryTaxBenefitSystem()
    simulation = build_simulation(system)
    simulation.make_read_only()

    update_a_clone(system)

    assert np.allclose(
        simulation.calculate("income_tax", PERIOD),
        np.array(SALARY) * BASELINE_INCOME_TAX_RATE,
    )


def test_a_change_to_a_child_added_through_a_shallow_copied_top_node_is_caught():
    system = CountryTaxBenefitSystem()
    _give_the_system_a_shallow_copy_of_its_top_node(system)
    added_node = ParameterNode(
        "added_node", data={"rate": {"values": {"2000-01-01": 0.1}}}
    )
    system.parameters.add_child("added_node", added_node)
    simulation = build_simulation(system)
    simulation.make_read_only()

    system.parameters.added_node.rate.update(start=INSTANT, value=0.5)

    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.calculate("income_tax", PERIOD)


def test_making_a_simulation_read_only_again_keeps_the_first_parameter_record():
    system = CountryTaxBenefitSystem()
    simulation = build_simulation(system)
    simulation.make_read_only()
    _update_income_tax_rate(system)

    simulation.make_read_only()

    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.calculate("income_tax", PERIOD)


# ----- Branches ----- #


def test_a_branch_of_a_read_only_simulation_is_not_kept_in_its_branches(
    shared_system,
):
    simulation = build_simulation(shared_system)
    simulation.make_read_only()

    branch = simulation.get_branch("what_if")

    assert "what_if" not in simulation.branches
    assert simulation.get_branch("what_if") is not branch
    assert branch.read_only is False
    assert branch.parent_branch is simulation


def test_a_branch_of_a_read_only_simulation_takes_inputs_and_calculates_from_them(
    shared_system,
):
    simulation = build_simulation(shared_system)
    simulation.calculate("income_tax", PERIOD)
    simulation.make_read_only()
    values_before = stored_values(simulation)

    branch = simulation.get_branch("what_if")
    branch.set_input("salary", PERIOD, OTHER_SALARY)
    branch_income_tax = branch.calculate("income_tax", PERIOD)
    branch_disposable_income = branch.calculate("disposable_income", PERIOD)

    assert np.allclose(
        branch_income_tax, np.array(OTHER_SALARY) * BASELINE_INCOME_TAX_RATE
    )
    assert branch_disposable_income.flags.writeable
    assert_same_values(values_before, stored_values(simulation))
    assert np.allclose(
        simulation.calculate("income_tax", PERIOD),
        np.array(SALARY) * BASELINE_INCOME_TAX_RATE,
    )


def test_a_branch_of_a_read_only_simulation_reads_its_values(shared_system):
    simulation = build_simulation(shared_system)
    simulation.make_read_only()

    branch = simulation.get_branch("what_if")

    assert branch.calculate("salary", PERIOD).tolist() == SALARY
    assert np.array_equal(
        branch.calculate("disposable_income", PERIOD),
        simulation.calculate("disposable_income", PERIOD),
    )


def test_a_branch_of_a_read_only_simulation_keeps_branches_of_its_own(
    shared_system,
):
    simulation = build_simulation(shared_system)
    simulation.make_read_only()
    branch = simulation.get_branch("what_if")

    nested = branch.get_branch("nested")

    assert branch.branches["nested"] is nested


def test_a_branch_registered_before_make_read_only_is_returned_as_it_is(
    shared_system,
):
    simulation = build_simulation(shared_system)
    earlier_branch = simulation.get_branch("earlier")

    simulation.make_read_only()

    assert simulation.get_branch("earlier") is earlier_branch
    assert simulation.branches == {"earlier": earlier_branch}


def test_a_read_only_reform_simulation_still_calculates_against_its_baseline():
    reform = {"taxes.income_tax_rate": {"2022-01-01": REFORM_INCOME_TAX_RATE}}
    simulation = Simulation(situation=SITUATION, reform=reform)
    simulation.make_read_only()

    reform_income_tax = simulation.calculate("income_tax", PERIOD)
    baseline_income_tax = simulation.baseline.calculate("income_tax", PERIOD)

    assert np.allclose(reform_income_tax, np.array(SALARY) * REFORM_INCOME_TAX_RATE)
    assert np.allclose(baseline_income_tax, np.array(SALARY) * BASELINE_INCOME_TAX_RATE)
    assert simulation.get_branch("baseline") is simulation.baseline


# ----- What a read-only simulation still does ----- #


def test_a_read_only_simulation_calculates_new_values_and_keeps_them(shared_system):
    plain_simulation = build_simulation(shared_system)
    simulation = build_simulation(shared_system)
    simulation.make_read_only()

    for output in OUTPUTS:
        result = simulation.calculate(output, PERIOD)
        assert np.array_equal(result, plain_simulation.calculate(output, PERIOD))
        assert np.array_equal(simulation.get_array(output, PERIOD), result)


def test_values_calculate_add_and_calculate_divide_keep_are_non_writable(
    shared_system,
):
    plain_simulation = build_simulation(shared_system)
    simulation = build_simulation(shared_system)
    simulation.make_read_only()

    results = {
        "salary over the year": simulation.calculate("salary", "2022"),
        "salary summed": simulation.calculate_add("salary", "2022"),
        "housing_tax over a month": simulation.calculate_divide("housing_tax", PERIOD),
    }

    assert np.array_equal(
        results["salary over the year"], plain_simulation.calculate("salary", "2022")
    )
    assert np.array_equal(
        results["salary summed"], plain_simulation.calculate_add("salary", "2022")
    )
    assert np.array_equal(
        results["housing_tax over a month"],
        plain_simulation.calculate_divide("housing_tax", PERIOD),
    )
    for description, result in results.items():
        assert not result.flags.writeable, description
    for key, array in stored_arrays(simulation).items():
        assert not array.flags.writeable, key


def test_a_read_only_microsimulation_gives_the_same_weighted_results():
    plain_microsimulation = Microsimulation()
    read_only_microsimulation = Microsimulation()
    read_only_microsimulation.make_read_only()

    for variable_name in ("disposable_income", "income_tax", "housing_tax"):
        period = "2022" if variable_name == "housing_tax" else PERIOD
        assert (
            read_only_microsimulation.calculate(variable_name, period).sum()
            == plain_microsimulation.calculate(variable_name, period).sum()
        )
    for key, array in stored_arrays(read_only_microsimulation).items():
        assert not array.flags.writeable, key


def test_a_pickled_read_only_simulation_stays_read_only(shared_system):
    simulation = build_simulation(shared_system)
    expected = simulation.calculate("disposable_income", PERIOD).copy()
    simulation.make_read_only()

    restored = pickle.loads(pickle.dumps(simulation))  # noqa: S301  # reads a pickle this test wrote itself

    assert restored.read_only is True
    for key, array in stored_arrays(restored).items():
        assert not array.flags.writeable, key
    with pytest.raises(errors.ReadOnlySimulationError):
        restored.set_input("salary", PERIOD, OTHER_SALARY)
    assert np.array_equal(restored.calculate("disposable_income", PERIOD), expected)


@pytest.mark.parametrize("make_copy", COPIERS.values(), ids=COPIERS)
def test_a_copy_of_a_read_only_simulation_with_a_reform_still_calculates(make_copy):
    """Its reform changed the parameters before the copy was made."""
    simulation = build_simulation(DoubleIncomeTaxRate(CountryTaxBenefitSystem()))
    simulation.make_read_only()

    copied = make_copy(simulation)

    np.testing.assert_allclose(
        copied.calculate("income_tax", PERIOD),
        np.array(SALARY) * BASELINE_INCOME_TAX_RATE * 2,
    )
    copied.tax_benefit_system.parameters.taxes.income_tax_rate.update(
        start=INSTANT, value=0.5
    )
    with pytest.raises(errors.ReadOnlySimulationError, match="changed after"):
        copied.calculate("income_tax", PERIOD)
    simulation.calculate("income_tax", PERIOD)


class spiral_this_month(Variable):
    value_type = int
    entity = Person
    definition_period = periods.MONTH
    label = "Reads spiral_last_month for the previous month"

    def formula(person, period):
        return person("spiral_last_month", period.last_month) + 1


class spiral_last_month(Variable):
    value_type = int
    entity = Person
    definition_period = periods.MONTH
    label = "Reads spiral_this_month for the same month"

    def formula(person, period):
        return person("spiral_this_month", period) + 1


def test_a_read_only_simulation_still_drops_the_values_a_spiral_invalidates():
    system = CountryTaxBenefitSystem()
    system.add_variables(spiral_this_month, spiral_last_month)
    plain_simulation = build_simulation(system)
    simulation = build_simulation(system)
    simulation.make_read_only()

    result = simulation.calculate("spiral_this_month", PERIOD)

    assert np.array_equal(
        result, plain_simulation.calculate("spiral_this_month", PERIOD)
    )
    assert stored_values(simulation).keys() == stored_values(plain_simulation).keys()
