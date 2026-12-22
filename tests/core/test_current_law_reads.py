"""Declared current-law reads, and the current-law copy built when one needs it.

A reform simulation compares with current law. Formulas read current law
through declared calls: ``Population.current_law`` for a variable whose
``current_law_read`` attribute is true, ``Simulation.compares_with_current_law``,
``Simulation.current_law_system`` and ``Simulation.current_law_simulation``.
Each call is reported to the simulation's tracer.

The simulation no longer branches a copy under current law while it is
constructed: the copy is built the first time something needs it, from the
inputs the simulation holds then, without the values it has calculated. The
first declared call that reaches the copy makes it read-only. A copy reached
only through the deprecated ``baseline`` alias stays writable, and so does a
simulation assigned to ``baseline``.
"""

from __future__ import annotations

import copy as copy_module
import functools

import numpy as np
import pytest

from policyengine_core import errors, tracers
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Microsimulation,
    Simulation,
)
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.periods import MONTH, YEAR
from policyengine_core.populations import Population
from policyengine_core.variables import Variable

MONTH_PERIOD = "2022-01"
YEAR_PERIOD = "2022"
INSTANT = "2022-01-01"
BASELINE_RATE = 0.15
REFORM_RATE = 0.42
REFORM = {"taxes.income_tax_rate": {INSTANT: REFORM_RATE}}
YEARLY_SALARY = [48000.0, 30000.0]
MONTHLY_SALARY = [salary / 12 for salary in YEARLY_SALARY]
OTHER_MONTHLY_SALARY = [1000.0, 3000.0]
SITUATION = {
    "persons": {
        "a": {"salary": {YEAR_PERIOD: YEARLY_SALARY[0]}},
        "b": {"salary": {YEAR_PERIOD: YEARLY_SALARY[1]}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


# Variables whose current-law values formulas may read.


class declared_monthly_tax(Variable):
    label = "Income tax in the month"
    value_type = float
    entity = Person
    definition_period = MONTH
    current_law_read = True

    def formula(person, period, parameters):
        return person("income_tax", period)


class declared_yearly_tax(Variable):
    label = "Income tax in the year"
    value_type = float
    entity = Person
    definition_period = YEAR
    current_law_read = True

    def formula(person, period, parameters):
        return person("income_tax", period, options=["add"])


class declared_household_monthly_tax(Variable):
    label = "Household income tax in the month"
    value_type = float
    entity = Household
    definition_period = MONTH
    current_law_read = True

    def formula(household, period, parameters):
        return household.sum(household.members("income_tax", period))


class declared_household_yearly_tax(Variable):
    label = "Household income tax in the year"
    value_type = float
    entity = Household
    definition_period = YEAR
    current_law_read = True

    def formula(household, period, parameters):
        return household.sum(household.members("income_tax", period, options=["add"]))


class declared_tax_after_income_tax(Variable):
    label = "Income tax, calculated only once income tax was requested"
    value_type = float
    entity = Person
    definition_period = MONTH
    current_law_read = True
    requires_computation_after = "income_tax"

    def formula(person, period, parameters):
        return person("income_tax", period)


class sets_salary_then_reads_current_law(Variable):
    label = "Current-law income tax, read after the formula changes salary"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        # An input set on the simulation while it calculates makes core run
        # the calculation again.
        person.simulation.set_input("salary", period, OTHER_MONTHLY_SALARY)
        return person.current_law("declared_monthly_tax", period)


# Variables whose formulas make declared calls.


class reform_then_current_law_tax(Variable):
    label = "Current-law income tax, read after the reform's"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        # The reform simulation calculates these first, in this calculation.
        reform_tax = person("income_tax", period)
        reform_declared_tax = person("declared_monthly_tax", period)
        current_law_tax = person.current_law("declared_monthly_tax", period)
        return current_law_tax + 0 * reform_tax + 0 * reform_declared_tax


class income_tax_change(Variable):
    label = "Income tax change from current law"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        return person("income_tax", period) - person.current_law(
            "declared_monthly_tax", period
        )


class makes_every_declared_call(Variable):
    label = "Current-law income tax, read with every declared call"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        simulation = person.simulation
        compares = simulation.compares_with_current_law
        rate = simulation.current_law_system.parameters(period).taxes.income_tax_rate
        current_law_tax = person.current_law("declared_monthly_tax", period)
        simulation.current_law_simulation()
        return current_law_tax + 0 * rate + 0 * compares


class reads_the_baseline_alias(Variable):
    label = "Whether the baseline alias returns a simulation"
    value_type = float
    entity = Person
    definition_period = MONTH

    def formula(person, period, parameters):
        baseline = person.simulation.baseline
        return person.filled_array(0.0 if baseline is None else 1.0)


TEST_VARIABLES = (
    declared_monthly_tax,
    declared_yearly_tax,
    declared_household_monthly_tax,
    declared_household_yearly_tax,
    declared_tax_after_income_tax,
    reform_then_current_law_tax,
    income_tax_change,
    sets_salary_then_reads_current_law,
    makes_every_declared_call,
    reads_the_baseline_alias,
)


class DeclaredSystem(CountryTaxBenefitSystem):
    def __init__(self, reform=None):
        super().__init__(reform=reform)
        for variable in TEST_VARIABLES:
            self.add_variable(variable)


def _require_declared_current_law_reads() -> None:
    """Fail on an assertion, not an error, where the declared calls are missing."""
    assert "current_law_read" in Variable.__dict__, "Variable.current_law_read"
    assert hasattr(Population, "current_law"), "Population.current_law"
    assert hasattr(Simulation, "current_law_simulation"), "current_law_simulation"
    assert hasattr(Simulation, "compares_with_current_law")
    assert hasattr(Simulation, "current_law_system")
    assert hasattr(errors, "UndeclaredCurrentLawReadError")
    assert hasattr(tracers.SimpleTracer, "record_current_law_call")
    assert hasattr(tracers.FullTracer, "record_current_law_call")


@functools.cache
def _simulation_classes():
    _require_declared_current_law_reads()
    current_law_system = DeclaredSystem()

    class DeclaredSimulation(Simulation):
        default_tax_benefit_system = DeclaredSystem
        default_tax_benefit_system_instance = current_law_system

    class DeclaredMicrosimulation(Microsimulation):
        default_tax_benefit_system = DeclaredSystem
        default_tax_benefit_system_instance = current_law_system

    return DeclaredSimulation, DeclaredMicrosimulation


def _declared_simulation(reform=REFORM, **options):
    simulation_class, _ = _simulation_classes()
    return simulation_class(situation=SITUATION, reform=reform, **options)


def _current_law_values(entity_key, variable, period):
    """Return what a simulation without a reform calculates."""
    plain = _declared_simulation(reform=None)
    return plain.populations[entity_key](variable, period)


def _assert_income_tax(values, salary, rate):
    """Income tax is calculated in float32, so compare to one part in a million."""
    np.testing.assert_allclose(values, np.array(salary) * rate, rtol=1e-6)


DECLARED_READS = [
    pytest.param("person", "declared_monthly_tax", MONTH_PERIOD, id="person-month"),
    pytest.param("person", "declared_yearly_tax", YEAR_PERIOD, id="person-year"),
    pytest.param(
        "household",
        "declared_household_monthly_tax",
        MONTH_PERIOD,
        id="household-month",
    ),
    pytest.param(
        "household",
        "declared_household_yearly_tax",
        YEAR_PERIOD,
        id="household-year",
    ),
]


@pytest.mark.parametrize(("entity_key", "variable", "period"), DECLARED_READS)
def test_a_declared_read_returns_the_value_the_baseline_alias_returns(
    entity_key, variable, period
):
    simulation = _declared_simulation()
    population = simulation.populations[entity_key]

    current_law_values = population.current_law(variable, period)

    np.testing.assert_array_equal(
        current_law_values, _current_law_values(entity_key, variable, period)
    )
    alias_values = _declared_simulation().baseline.populations[entity_key](
        variable, period
    )
    np.testing.assert_array_equal(current_law_values, alias_values)
    # The reform's own values differ, so the read did not return them.
    assert not np.array_equal(population(variable, period), current_law_values)


@pytest.mark.parametrize(
    ("entity_key", "variable"),
    [("person", "disposable_income"), ("household", "total_taxes")],
)
def test_an_undeclared_read_raises(entity_key, variable):
    simulation = _declared_simulation()

    with pytest.raises(errors.UndeclaredCurrentLawReadError, match=variable):
        simulation.populations[entity_key].current_law(variable, MONTH_PERIOD)
    # Without a reform the check is the same.
    with pytest.raises(errors.UndeclaredCurrentLawReadError, match=variable):
        _declared_simulation(reform=None).populations[entity_key].current_law(
            variable, MONTH_PERIOD
        )


def test_current_law_read_is_false_unless_a_variable_declares_it():
    _require_declared_current_law_reads()
    system = CountryTaxBenefitSystem()
    assert system.variables["income_tax"].current_law_read is False
    assert DeclaredSystem().variables["declared_monthly_tax"].current_law_read is True


def test_a_reform_simulation_has_no_copy_after_construction():
    simulation = Simulation(situation=SITUATION, reform=REFORM)

    assert "baseline" not in simulation.branches


def test_the_first_declared_read_builds_the_copy_once():
    simulation = _declared_simulation()
    assert "baseline" not in simulation.branches

    simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD)

    copy = simulation.branches["baseline"]
    assert simulation.current_law_simulation() is copy
    simulation.household.current_law("declared_household_yearly_tax", YEAR_PERIOD)
    assert simulation.branches["baseline"] is copy
    assert copy.parent_branch is simulation
    assert copy.branch_name == "baseline"
    assert (
        copy.tax_benefit_system
        is _simulation_classes()[0].default_tax_benefit_system_instance
    )
    # The copy is current law itself: it compares with nothing.
    assert copy.compares_with_current_law is False
    assert copy.current_law_simulation() is copy
    assert copy.baseline is None


def test_compares_with_current_law_never_builds_a_copy():
    simulation = _declared_simulation()

    assert simulation.compares_with_current_law is True
    assert "baseline" not in simulation.branches
    assert _declared_simulation(reform=None).compares_with_current_law is False


def test_current_law_system_never_builds_a_copy():
    simulation = _declared_simulation()
    current_law_system = _simulation_classes()[0].default_tax_benefit_system_instance

    assert simulation.current_law_system is current_law_system
    assert "baseline" not in simulation.branches
    assert (
        simulation.current_law_system.parameters(INSTANT).taxes.income_tax_rate
        == BASELINE_RATE
    )
    plain = _declared_simulation(reform=None)
    assert plain.current_law_system is plain.tax_benefit_system


def test_without_a_reform_a_declared_read_returns_the_simulations_own_values():
    simulation = _declared_simulation(reform=None)

    _assert_income_tax(
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        MONTHLY_SALARY,
        BASELINE_RATE,
    )
    assert simulation.current_law_simulation() is simulation
    assert simulation.baseline is None
    assert simulation.branches == {}
    assert not simulation.read_only


def test_the_copy_refuses_set_input_after_a_declared_call():
    simulation = _declared_simulation()

    simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD)

    copy = simulation.current_law_simulation()
    assert copy.read_only
    with pytest.raises(errors.ReadOnlySimulationError):
        copy.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)
    # The simulation itself still takes inputs.
    simulation.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)


def test_current_law_simulation_makes_the_copy_read_only():
    simulation = _declared_simulation()

    copy = simulation.current_law_simulation()

    assert copy is simulation.branches["baseline"]
    assert copy.read_only


def test_a_copy_reached_only_through_the_alias_stays_writable_until_a_declared_call():
    simulation = _declared_simulation()

    copy = simulation.baseline
    assert not copy.read_only
    copy.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    # The declared call reads the copy as it was given its input.
    _assert_income_tax(
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        OTHER_MONTHLY_SALARY,
        BASELINE_RATE,
    )
    assert simulation.baseline is copy
    assert copy.read_only


def test_get_branch_baseline_returns_the_copy():
    simulation = Simulation(situation=SITUATION, reform=REFORM)

    copy = simulation.get_branch("baseline")

    assert simulation.baseline is copy
    _assert_income_tax(
        copy.calculate("income_tax", MONTH_PERIOD), MONTHLY_SALARY, BASELINE_RATE
    )


def test_a_copy_built_after_reform_calculations_holds_no_reform_values():
    simulation = _declared_simulation()
    _assert_income_tax(
        simulation.calculate("income_tax", MONTH_PERIOD), MONTHLY_SALARY, REFORM_RATE
    )
    simulation.calculate("declared_yearly_tax", YEAR_PERIOD)

    _assert_income_tax(
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        MONTHLY_SALARY,
        BASELINE_RATE,
    )
    _assert_income_tax(
        simulation.persons.current_law("declared_yearly_tax", YEAR_PERIOD),
        YEARLY_SALARY,
        BASELINE_RATE,
    )


def test_a_copy_built_later_has_requested_nothing_its_simulation_requested():
    """``requires_computation_after`` holds in the copy as in one built at once.

    The reform simulation requested income tax; the copy has not, so a
    variable that must be calculated after income tax raises there, as it did
    when construction built the copy.
    """
    simulation = _declared_simulation()
    simulation.calculate("income_tax", MONTH_PERIOD)
    simulation.calculate("declared_tax_after_income_tax", MONTH_PERIOD)

    with pytest.raises(ValueError, match="requires income_tax to be requested first"):
        simulation.persons.current_law("declared_tax_after_income_tax", MONTH_PERIOD)


def test_an_input_set_after_construction_reaches_a_copy_built_later():
    simulation = Simulation(situation=SITUATION, reform=REFORM)

    simulation.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    _assert_income_tax(
        simulation.baseline.calculate("income_tax", MONTH_PERIOD),
        OTHER_MONTHLY_SALARY,
        BASELINE_RATE,
    )


def test_an_input_set_after_the_copy_is_built_does_not_reach_it():
    simulation = _declared_simulation()
    simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD)

    simulation.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    copy = simulation.current_law_simulation()
    np.testing.assert_array_equal(
        copy.calculate("salary", MONTH_PERIOD), MONTHLY_SALARY
    )
    np.testing.assert_array_equal(
        simulation.calculate("salary", MONTH_PERIOD), OTHER_MONTHLY_SALARY
    )


def test_a_branch_made_before_the_copy_reads_its_parents_copy():
    simulation = _declared_simulation()
    branch = simulation.get_branch("temporary")
    branch.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    branch_values = branch.persons.current_law("declared_monthly_tax", MONTH_PERIOD)

    # As the branch's ``baseline`` was its parent's, the branch reads the copy
    # built from its parent's inputs.
    assert branch.current_law_simulation() is simulation.current_law_simulation()
    _assert_income_tax(branch_values, MONTHLY_SALARY, BASELINE_RATE)
    assert branch.compares_with_current_law is True
    assert "baseline" not in branch.branches


def test_assigning_a_simulation_to_baseline_makes_it_the_copy():
    simulation = _declared_simulation()
    separate = _declared_simulation(reform=None)
    separate.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    simulation.baseline = separate

    assert simulation.baseline is separate
    assert simulation.current_law_simulation() is separate
    assert simulation.compares_with_current_law is True
    _assert_income_tax(
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        OTHER_MONTHLY_SALARY,
        BASELINE_RATE,
    )
    # Kept as it was given: core does not make it read-only.
    assert not separate.read_only
    assert simulation.current_law_system is separate.tax_benefit_system


def test_assigning_none_to_baseline_stops_comparing_with_current_law():
    simulation = _declared_simulation()

    simulation.baseline = None

    assert simulation.baseline is None
    assert simulation.compares_with_current_law is False
    assert simulation.current_law_simulation() is simulation
    _assert_income_tax(
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        MONTHLY_SALARY,
        REFORM_RATE,
    )
    assert "baseline" not in simulation.branches


def test_assigning_none_on_a_branch_leaves_its_parent_comparing():
    simulation = _declared_simulation()
    branch = simulation.get_branch("measurement")

    branch.baseline = None

    assert branch.compares_with_current_law is False
    assert simulation.compares_with_current_law is True
    assert simulation.baseline is not None


def test_a_simulation_not_built_by_cores_constructor_compares_once_assigned():
    """A country package's simulation may skip core's ``__init__``."""
    simulation_class, _ = _simulation_classes()
    simulation = simulation_class.__new__(simulation_class)

    assert simulation.baseline is None
    assert simulation.compares_with_current_law is False

    separate = _declared_simulation(reform=None)
    simulation.baseline = separate

    assert simulation.compares_with_current_law is True
    assert simulation.current_law_simulation() is separate


def test_a_clone_of_a_simulation_without_a_copy_builds_its_own_from_its_inputs():
    simulation = _declared_simulation()
    clone = simulation.clone()

    clone.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    _assert_income_tax(
        clone.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        OTHER_MONTHLY_SALARY,
        BASELINE_RATE,
    )
    assert clone.current_law_simulation().parent_branch is clone
    assert "baseline" not in simulation.branches
    _assert_income_tax(
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        MONTHLY_SALARY,
        BASELINE_RATE,
    )


def test_subsample_keeps_no_copy_when_none_was_built():
    _, microsimulation_class = _simulation_classes()
    simulation = microsimulation_class(reform=REFORM)

    simulation.subsample(n=3, seed="current-law", time_period="2022")

    assert "baseline" not in simulation.branches
    values = simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD)
    assert len(values) == simulation.persons.count
    assert simulation.current_law_simulation().persons.count == simulation.persons.count


def test_current_law_is_projected_like_a_population_call():
    simulation = _declared_simulation()

    per_person = simulation.persons.household.current_law(
        "declared_household_monthly_tax", MONTH_PERIOD
    )

    household_total = sum(MONTHLY_SALARY) * BASELINE_RATE
    _assert_income_tax(per_person, [household_total, household_total], 1.0)
    first_person = simulation.household.first_person.current_law(
        "declared_monthly_tax", MONTH_PERIOD
    )
    _assert_income_tax(first_person, [MONTHLY_SALARY[0]], BASELINE_RATE)


def test_current_law_passes_options_on():
    simulation = _declared_simulation()

    yearly = simulation.persons.current_law(
        "declared_monthly_tax", YEAR_PERIOD, options=["add"]
    )

    _assert_income_tax(yearly, YEARLY_SALARY, BASELINE_RATE)


def test_current_law_without_a_period_raises_before_building_the_copy():
    simulation = _declared_simulation()

    with pytest.raises(ValueError, match="did not specify on which period") as error:
        simulation.persons.current_law("declared_monthly_tax")

    assert "baseline" not in simulation.branches
    # The message points at the code that left the period out.
    assert "test_current_law_reads.py" in str(error.value)


def test_a_copy_built_in_a_calculation_ignores_what_that_calculation_calculated():
    simulation = _declared_simulation()

    values = simulation.calculate("reform_then_current_law_tax", MONTH_PERIOD)

    _assert_income_tax(values, MONTHLY_SALARY, BASELINE_RATE)
    _assert_income_tax(
        simulation.calculate("declared_monthly_tax", MONTH_PERIOD),
        MONTHLY_SALARY,
        REFORM_RATE,
    )


def test_a_derivative_does_not_depend_on_whether_the_copy_was_built():
    """``derivative`` changes an input on a clone; its current law does not."""
    fresh = _declared_simulation()
    built = _declared_simulation()
    built.current_law_simulation()

    fresh_derivative = fresh.derivative("income_tax_change", "salary", MONTH_PERIOD)
    built_derivative = built.derivative("income_tax_change", "salary", MONTH_PERIOD)

    np.testing.assert_allclose(fresh_derivative, built_derivative, rtol=1e-3)
    np.testing.assert_allclose(fresh_derivative, [REFORM_RATE] * 2, rtol=1e-3)


def test_removing_the_registered_copy_lets_get_branch_make_a_new_branch():
    """As before: code that rebuilds the baseline branch itself gets a new one."""
    simulation = _declared_simulation()
    copy = simulation.baseline

    simulation.branches.pop("baseline")
    new_branch = simulation.get_branch("baseline")

    assert new_branch is not copy
    assert simulation.branches["baseline"] is new_branch


def test_a_clone_of_a_simulation_with_a_read_only_copy_gets_its_own_copy():
    simulation = _declared_simulation()
    copy = simulation.current_law_simulation()
    copy_values = copy.calculate("declared_monthly_tax", MONTH_PERIOD)

    clone = simulation.clone()

    clone_copy = clone.branches["baseline"]
    assert clone_copy is not copy
    assert clone_copy.parent_branch is clone
    assert not clone_copy.read_only
    assert clone.current_law_simulation() is clone_copy
    assert clone_copy.read_only
    np.testing.assert_array_equal(
        clone_copy.calculate("declared_monthly_tax", MONTH_PERIOD), copy_values
    )
    assert copy.read_only
    assert simulation.current_law_simulation() is copy


def test_a_branch_of_a_branch_reads_the_first_simulations_copy():
    simulation = _declared_simulation()
    inner = simulation.get_branch("outer").get_branch("inner")

    values = inner.persons.current_law("declared_monthly_tax", MONTH_PERIOD)

    assert inner.current_law_simulation() is simulation.current_law_simulation()
    _assert_income_tax(values, MONTHLY_SALARY, BASELINE_RATE)


def test_a_deep_copy_keeps_its_own_copy():
    simulation = Simulation(situation=SITUATION, reform=REFORM)
    copy = simulation.baseline

    duplicate = copy_module.deepcopy(simulation)

    assert duplicate.compares_with_current_law is True
    assert duplicate.baseline is duplicate.branches["baseline"]
    assert duplicate.baseline is not copy
    assert duplicate.baseline.parent_branch is duplicate
    _assert_income_tax(
        duplicate.baseline.calculate("income_tax", MONTH_PERIOD),
        MONTHLY_SALARY,
        BASELINE_RATE,
    )


def test_a_simulation_saved_by_an_earlier_core_keeps_its_baseline():
    """An earlier core kept ``baseline`` in the instance dictionary."""
    simulation = Simulation(situation=SITUATION)
    separate = Simulation(situation=SITUATION)
    del simulation.__dict__["_current_law"]
    simulation.__dict__["baseline"] = separate

    assert simulation.compares_with_current_law is True
    assert simulation.current_law_simulation() is separate
    assert simulation.baseline is separate


def test_the_declaration_check_reads_an_assigned_simulations_system():
    simulation = _declared_simulation()
    # The template's own system has no ``declared_monthly_tax``.
    simulation.baseline = Simulation(situation=SITUATION)

    with pytest.raises(errors.VariableNotFoundError):
        simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD)


def test_an_attribute_error_while_building_is_not_read_as_no_baseline():
    simulation_class, _ = _simulation_classes()

    class FailingSimulation(simulation_class):
        def _build_current_law_simulation(self):
            msg = "a country package's builder failed"
            raise AttributeError(msg)

    simulation = FailingSimulation(situation=SITUATION, reform=REFORM)

    with pytest.raises(RuntimeError, match="builder failed"):
        getattr(simulation, "baseline", None)


def test_a_read_only_simulation_registers_the_copy_it_builds():
    simulation = _declared_simulation()
    simulation.make_read_only()

    copy = simulation.current_law_simulation()

    assert simulation.branches.get("baseline") is copy
    assert simulation.get_branch("baseline") is copy
    # Other branches of a read-only simulation stay unregistered.
    assert "temporary" not in simulation.get_branch("temporary").branches
    assert "temporary" not in simulation.branches


def test_a_clone_of_a_read_only_simulation_with_a_copy_keeps_it_registered():
    _, microsimulation_class = _simulation_classes()
    simulation = microsimulation_class(reform=REFORM)
    simulation.make_read_only()
    simulation.current_law_simulation()

    clone = simulation.clone()

    clone_copy = clone.branches.get("baseline")
    assert clone_copy is not None
    assert clone.get_branch("baseline") is clone_copy
    assert clone.current_law_simulation() is clone_copy
    clone.subsample(n=3, seed="current-law", time_period="2022")
    rebuilt = clone.current_law_simulation()
    assert rebuilt is not clone_copy
    assert rebuilt.persons.count == clone.persons.count
    assert rebuilt.tax_benefit_system is clone_copy.tax_benefit_system


def test_subsample_builds_a_read_only_copy_again_as_a_writable_one():
    _, microsimulation_class = _simulation_classes()
    simulation = microsimulation_class(reform=REFORM)
    old_copy = simulation.current_law_simulation()
    assert old_copy.read_only

    simulation.subsample(n=3, seed="current-law", time_period="2022")

    new_copy = simulation.branches["baseline"]
    assert new_copy is not old_copy
    assert not new_copy.read_only
    assert old_copy.read_only
    values = simulation.persons.current_law("declared_monthly_tax", MONTH_PERIOD)
    assert len(values) == simulation.persons.count
    assert simulation.current_law_simulation() is new_copy
    assert new_copy.read_only


def test_subsample_builds_the_copy_again_with_an_overridden_builder():
    _, microsimulation_class = _simulation_classes()

    class MarkingMicrosimulation(microsimulation_class):
        def _build_current_law_simulation(self):
            copy = super()._build_current_law_simulation()
            copy.built_by_override = True
            return copy

    simulation = MarkingMicrosimulation(reform=REFORM)
    simulation.current_law_simulation()

    simulation.subsample(n=3, seed="current-law", time_period="2022")

    assert simulation.current_law_simulation().built_by_override is True


def test_a_copy_built_in_a_calculation_that_runs_again_reads_the_new_input():
    simulation = _declared_simulation()

    values = simulation.calculate("sets_salary_then_reads_current_law", MONTH_PERIOD)

    # The formula set the input before the copy was built.
    _assert_income_tax(values, OTHER_MONTHLY_SALARY, BASELINE_RATE)


def test_a_saved_simulations_own_baseline_branch_is_copied_by_clone():
    """An earlier core kept ``baseline``, a branch, in the instance dictionary."""
    simulation = Simulation(situation=SITUATION, reform=REFORM)
    branch = simulation.baseline
    del simulation.__dict__["_current_law"]
    simulation.__dict__["baseline"] = branch

    clone = simulation.clone()

    assert clone.baseline is not branch
    assert clone.baseline.parent_branch is clone
    assert clone.branches.get("baseline") is clone.baseline
    assert simulation.baseline is branch


def test_assigning_baseline_on_a_read_only_simulation_raises():
    simulation = _declared_simulation()
    simulation.make_read_only()

    with pytest.raises(errors.ReadOnlySimulationError):
        simulation.baseline = None

    assert simulation.compares_with_current_law is True


def _clone_announced_as_a_branch(simulation):
    """Clone as policyengine-uk's subsample does, sharing arrays like a branch."""
    from policyengine_core.simulations.simulation import _branch_clone, _BranchClone

    request = _BranchClone(simulation)
    token = _branch_clone.set(request)
    try:
        return simulation.clone()
    finally:
        request.pending = False
        _branch_clone.reset(token)


def test_a_clone_announced_as_a_branch_builds_its_own_copy():
    simulation = _declared_simulation()
    clone = _clone_announced_as_a_branch(simulation)

    clone.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)

    _assert_income_tax(
        clone.persons.current_law("declared_monthly_tax", MONTH_PERIOD),
        OTHER_MONTHLY_SALARY,
        BASELINE_RATE,
    )
    assert clone.current_law_simulation().parent_branch is clone
    assert "baseline" not in simulation.branches


def test_a_clone_announced_as_a_branch_does_not_refer_to_its_source():
    """Its current-law record must not keep the source alive.

    (A weak reference cannot show this: the template's module-level system
    names the last simulation built from it, which keeps it alive anyway.)
    """
    simulation = _declared_simulation(reform=None)

    clone = _clone_announced_as_a_branch(simulation)

    record = clone._current_law_source()
    assert record.owner is clone
    assert record.simulation is None
    assert clone.compares_with_current_law is False


def test_assigning_baseline_on_a_saved_simulation_drops_the_saved_attribute():
    simulation = Simulation(situation=SITUATION, reform=REFORM)
    branch = simulation.baseline
    del simulation.__dict__["_current_law"]
    simulation.__dict__["baseline"] = branch
    separate = Simulation(situation=SITUATION)

    simulation.baseline = separate

    assert "baseline" not in simulation.__dict__
    clone = simulation.clone()
    assert "baseline" not in clone.__dict__
    assert clone.baseline is separate


def test_a_traced_clone_of_a_built_copy_traces_its_copy_in_the_clone():
    simulation = _declared_simulation(trace=True)
    copy = simulation.current_law_simulation()
    assert copy.tracer is simulation.tracer

    clone = simulation.clone(trace=True)

    clone_copy = clone.branches["baseline"]
    assert clone_copy is not copy
    assert clone_copy.tracer is clone.tracer
    assert clone_copy.trace


def _node_named(nodes, name):
    for node in nodes:
        if node.name == name:
            return node
        found = _node_named(node.children, name)
        if found is not None:
            return found
    return None


def _reported_calls(node):
    return [
        (
            call.call,
            call.variable,
            None if call.period is None else str(call.period),
            call.branch_name,
        )
        for call in node.current_law_calls
    ]


@pytest.mark.parametrize("reform", [REFORM, None], ids=["reform", "current-law"])
def test_each_declared_call_is_reported_to_the_tracer(reform):
    simulation = _declared_simulation(reform=reform, trace=True)

    simulation.calculate("makes_every_declared_call", MONTH_PERIOD)

    node = _node_named(simulation.tracer.trees, "makes_every_declared_call")
    assert _reported_calls(node) == [
        ("compares_with_current_law", None, None, "default"),
        ("current_law_system", None, None, "default"),
        ("current_law", "declared_monthly_tax", MONTH_PERIOD, "default"),
        ("current_law_simulation", None, None, "default"),
    ]
    # The value read is calculated as before: on the copy under a reform, in
    # the simulation itself without one.
    read = _node_named(node.children, "declared_monthly_tax")
    assert read.branch_name == ("baseline" if reform else "default")


def test_reading_the_baseline_alias_is_reported_to_the_tracer():
    simulation = _declared_simulation(trace=True)

    simulation.calculate("reads_the_baseline_alias", MONTH_PERIOD)

    node = _node_named(simulation.tracer.trees, "reads_the_baseline_alias")
    assert _reported_calls(node) == [("baseline", None, None, "default")]


def test_a_tracer_without_the_new_method_still_calculates():
    class TracerWithoutCurrentLawCalls:
        """A tracer written before core reported current-law calls."""

        def __init__(self):
            self._stack = []

        def record_calculation_start(self, variable, period, branch_name="default"):
            self._stack.append(
                {"name": variable, "period": period, "branch_name": branch_name}
            )

        def record_calculation_result(self, value):
            pass

        def record_parameter_access(self, parameter, period, branch_name, value):
            pass

        def record_formula_run(self):
            pass

        def record_calculation_end(self):
            self._stack.pop()

        @property
        def stack(self):
            return self._stack

    simulation = _declared_simulation()
    simulation.tracer = TracerWithoutCurrentLawCalls()

    _assert_income_tax(
        simulation.calculate("makes_every_declared_call", MONTH_PERIOD),
        MONTHLY_SALARY,
        BASELINE_RATE,
    )
