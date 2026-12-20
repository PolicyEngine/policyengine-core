"""``Simulation.temporary_branch``: a branch for one block of code.

A formula that needs a changed copy of its simulation (raised earnings, a
neutralized variable) creates a branch, calculates in it, and should leave
nothing behind. ``with simulation.temporary_branch(name) as branch:`` gives a
new branch, which a plain simulation keeps in ``branches`` only until the
block ends, whether it ends normally or raises. A read-only simulation (see
``make_read_only``) never keeps it, so there is nothing to remove.

The branch must be new: a name the simulation already holds, or its own
branch name, would make ``get_branch`` return a branch the block does not own
(or the simulation itself), which the block would then change and remove. So
those names raise ``ValueError`` before anything changes.
"""

from __future__ import annotations

import numpy as np
import pytest

from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Simulation,
)
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import MONTH
from policyengine_core.variables import Variable

PERIOD = "2022-01"
SALARY = [4000.0, 2500.0]
RAISED_SALARY = [5000.0, 2500.0]
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: SALARY[0]}, "age": {PERIOD: 40}},
        "b": {"salary": {PERIOD: SALARY[1]}, "age": {PERIOD: 30}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


class FailureInsideTheBlock(Exception):
    """Raised by a test inside a temporary branch's block."""


@pytest.fixture(scope="module")
def shared_system():
    """A system the tests in this module read but never change."""
    return CountryTaxBenefitSystem()


@pytest.fixture
def simulation(shared_system) -> Simulation:
    return Simulation(tax_benefit_system=shared_system, situation=SITUATION)


def test_a_plain_simulation_keeps_a_temporary_branch_only_inside_its_block(
    simulation,
):
    registered_before = dict(simulation.branches)
    with simulation.temporary_branch("temporary") as branch:
        assert simulation.branches["temporary"] is branch
        assert branch is not simulation
        assert branch.branch_name == "temporary"
        assert branch.parent_branch is simulation
    assert simulation.branches == registered_before


def test_a_temporary_branch_calculates_from_its_own_inputs(simulation):
    income_tax = simulation.calculate("income_tax", PERIOD).copy()
    with simulation.temporary_branch("raised_salary") as branch:
        branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
        raised_income_tax = branch.calculate("income_tax", PERIOD)
    assert raised_income_tax[0] > income_tax[0]
    np.testing.assert_array_equal(raised_income_tax[1], income_tax[1])
    np.testing.assert_array_equal(
        simulation.calculate("income_tax", PERIOD), income_tax
    )
    np.testing.assert_array_equal(simulation.calculate("salary", PERIOD), SALARY)


def test_a_temporary_branch_is_removed_when_its_block_raises(simulation):
    registered_before = dict(simulation.branches)
    with pytest.raises(FailureInsideTheBlock):
        with simulation.temporary_branch("temporary") as branch:
            branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
            raise FailureInsideTheBlock
    assert simulation.branches == registered_before
    # A later block with the same name starts from the simulation again,
    # not from the raised salary the failed block set.
    with simulation.temporary_branch("temporary") as branch:
        np.testing.assert_array_equal(branch.calculate("salary", PERIOD), SALARY)


def test_a_read_only_simulation_never_keeps_a_temporary_branch(simulation):
    income_tax = simulation.calculate("income_tax", PERIOD).copy()
    registered_before = dict(simulation.branches)
    simulation.make_read_only()
    with simulation.temporary_branch("raised_salary") as branch:
        assert simulation.branches == registered_before
        assert branch.parent_branch is simulation
        assert not branch.read_only
        branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
        raised_income_tax = branch.calculate("income_tax", PERIOD)
    assert raised_income_tax[0] > income_tax[0]
    assert simulation.branches == registered_before
    np.testing.assert_array_equal(
        simulation.calculate("income_tax", PERIOD), income_tax
    )


def test_a_read_only_simulation_gives_a_new_temporary_branch_every_time(
    simulation,
):
    simulation.make_read_only()
    with simulation.temporary_branch("temporary") as first:
        first.set_input("salary", PERIOD, np.array(RAISED_SALARY))
    with simulation.temporary_branch("temporary") as second:
        assert second is not first
        np.testing.assert_array_equal(second.calculate("salary", PERIOD), SALARY)


def test_a_temporary_branch_of_a_temporary_branch_is_removed_from_its_parent(
    simulation,
):
    with simulation.temporary_branch("outer") as outer:
        with outer.temporary_branch("inner") as inner:
            assert outer.branches["inner"] is inner
            assert inner.parent_branch is outer
        assert "inner" not in outer.branches
        assert simulation.branches["outer"] is outer
    assert "outer" not in simulation.branches


def test_a_temporary_branch_with_its_own_system_leaves_the_parents_system(
    simulation,
):
    with simulation.temporary_branch("neutralized", clone_system=True) as branch:
        assert branch.tax_benefit_system is not simulation.tax_benefit_system
        branch.tax_benefit_system.neutralize_variable("income_tax")
        np.testing.assert_array_equal(branch.calculate("income_tax", PERIOD), [0, 0])
    assert not simulation.tax_benefit_system.get_variable("income_tax").is_neutralized
    assert np.all(simulation.calculate("income_tax", PERIOD) > 0)


@pytest.mark.parametrize("read_only", [False, True], ids=["plain", "read-only"])
def test_a_temporary_branch_refuses_a_name_the_simulation_holds(simulation, read_only):
    held = simulation.get_branch("taken")
    held.set_input("salary", PERIOD, np.array(RAISED_SALARY))
    if read_only:
        simulation.make_read_only()
    block_ran = False
    with pytest.raises(ValueError, match="taken"):
        with simulation.temporary_branch("taken"):
            block_ran = True
    assert not block_ran
    assert simulation.branches["taken"] is held
    np.testing.assert_array_equal(held.calculate("salary", PERIOD), RAISED_SALARY)


def test_a_temporary_branch_refuses_the_simulations_own_name(simulation):
    branch = simulation.get_branch("own_name")
    block_ran = False
    with pytest.raises(ValueError, match="own_name"):
        with branch.temporary_branch("own_name"):
            block_ran = True
    assert not block_ran
    assert simulation.branches["own_name"] is branch
    np.testing.assert_array_equal(branch.calculate("salary", PERIOD), SALARY)


def test_a_block_that_replaces_its_branch_keeps_the_replacement(simulation):
    """The block's end removes only the branch it gave."""
    with simulation.temporary_branch("temporary") as branch:
        del simulation.branches["temporary"]
        replacement = simulation.get_branch("temporary")
        assert replacement is not branch
    assert simulation.branches["temporary"] is replacement


SALARY_RISE = 1000.0


class income_tax_after_a_salary_rise(Variable):
    """Income tax if salary rose by SALARY_RISE, from a temporary branch."""

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Income tax after a salary rise"

    def formula(person, period, parameters):
        simulation = person.simulation
        raised_salary = person("salary", period) + SALARY_RISE
        with simulation.temporary_branch("salary_rise") as branch:
            branch.set_input("salary", period, raised_salary)
            return branch.calculate("income_tax", period)


@pytest.fixture(scope="module")
def system_with_a_branching_formula():
    """A system the tests in this module read but never change."""
    system = CountryTaxBenefitSystem()
    system.add_variable(income_tax_after_a_salary_rise)
    return system


@pytest.mark.parametrize("read_only", [False, True], ids=["plain", "read-only"])
def test_a_formula_calculates_in_a_temporary_branch_and_keeps_its_result(
    system_with_a_branching_formula, read_only
):
    raised_situation = {
        "persons": {
            name: {**person, "salary": {PERIOD: salary + SALARY_RISE}}
            for (name, person), salary in zip(SITUATION["persons"].items(), SALARY)
        },
        "households": SITUATION["households"],
    }
    expected = Simulation(
        tax_benefit_system=system_with_a_branching_formula,
        situation=raised_situation,
    ).calculate("income_tax", PERIOD)

    simulation = Simulation(
        tax_benefit_system=system_with_a_branching_formula, situation=SITUATION
    )
    if read_only:
        simulation.make_read_only()
    registered_before = dict(simulation.branches)
    value = simulation.calculate("income_tax_after_a_salary_rise", PERIOD)

    np.testing.assert_array_equal(value, expected)
    assert simulation.branches == registered_before
    held = simulation.get_holder("income_tax_after_a_salary_rise").get_array(PERIOD)
    np.testing.assert_array_equal(held, expected)
    np.testing.assert_array_equal(simulation.calculate("salary", PERIOD), SALARY)


class SimulationWithABranchOverride(Simulation):
    """Marks each branch its own ``get_branch`` returns, with the request."""

    def get_branch(self, name="branch", clone_system=False):
        branch = super().get_branch(name, clone_system)
        branch.request_seen_by_the_override = (name, clone_system)
        return branch


def test_a_temporary_branch_is_made_by_the_simulations_own_get_branch(
    shared_system,
):
    simulation = SimulationWithABranchOverride(
        tax_benefit_system=shared_system, situation=SITUATION
    )
    with simulation.temporary_branch("temporary", clone_system=True) as branch:
        assert branch.request_seen_by_the_override == ("temporary", True)
    assert "temporary" not in simulation.branches


class FailureAfterTheBranchIsRegistered(Exception):
    """Raised by a ``get_branch`` override after core registered the branch."""


class SimulationWhoseBranchOverrideFails(Simulation):
    """Its ``get_branch`` registers a branch through core, then raises."""

    def get_branch(self, name="branch", clone_system=False):
        super().get_branch(name, clone_system)
        raise FailureAfterTheBranchIsRegistered


def test_a_branch_whose_creation_fails_after_registering_is_removed(shared_system):
    simulation = SimulationWhoseBranchOverrideFails(
        tax_benefit_system=shared_system, situation=SITUATION
    )
    registered_before = dict(simulation.branches)
    block_ran = False
    with pytest.raises(FailureAfterTheBranchIsRegistered):
        with simulation.temporary_branch("temporary"):
            block_ran = True
    assert not block_ran
    assert simulation.branches == registered_before


def test_a_read_only_simulation_keeps_nothing_when_a_block_raises(simulation):
    simulation.make_read_only()
    registered_before = dict(simulation.branches)
    with pytest.raises(FailureInsideTheBlock):
        with simulation.temporary_branch("temporary") as branch:
            branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
            raise FailureInsideTheBlock
    assert simulation.branches == registered_before
    with simulation.temporary_branch("temporary") as branch:
        np.testing.assert_array_equal(branch.calculate("salary", PERIOD), SALARY)


def test_temporary_branch_is_collectible_before_enclosing_calculation_returns():
    import gc
    import weakref

    from policyengine_core.country_template.entities import Person
    from policyengine_core.periods import MONTH
    from policyengine_core.variables import Variable

    observed = {}

    class inner_temp(Variable):
        value_type = float
        entity = Person
        label = "Income tax in a temporary branch"
        definition_period = MONTH

        def formula(person, period, parameters):
            with person.simulation.temporary_branch("ephemeral") as branch:
                observed["ref"] = weakref.ref(branch)
                branch.set_input("salary", period, person("salary", period) + 100)
                return branch.calculate("salary", period)

    class outer_temp(Variable):
        value_type = float
        entity = Person
        label = "Outer variable reading inner_temp"
        definition_period = MONTH

        def formula(person, period, parameters):
            result = person("inner_temp", period)
            gc.collect()
            observed["alive_mid_outer"] = observed["ref"]() is not None
            return result + 1

    system = CountryTaxBenefitSystem()
    system.add_variable(inner_temp)
    system.add_variable(outer_temp)
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    out = sim.calculate("outer_temp", PERIOD)
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32) + 101)
    assert observed["alive_mid_outer"] is False


def test_manually_deleted_branch_is_collectible_before_enclosing_calculation_returns():
    import gc
    import weakref

    from policyengine_core.country_template.entities import Person
    from policyengine_core.periods import MONTH
    from policyengine_core.variables import Variable

    observed = {}

    class inner_manual(Variable):
        value_type = float
        entity = Person
        label = "Salary in a manually deleted branch"
        definition_period = MONTH

        def formula(person, period, parameters):
            branch = person.simulation.get_branch("manual_tmp")
            observed["ref"] = weakref.ref(branch)
            try:
                branch.set_input("salary", period, person("salary", period) + 50)
                return branch.calculate("salary", period)
            finally:
                del person.simulation.branches["manual_tmp"]

    class outer_manual(Variable):
        value_type = float
        entity = Person
        label = "Outer variable reading inner_manual"
        definition_period = MONTH

        def formula(person, period, parameters):
            result = person("inner_manual", period)
            gc.collect()
            observed["alive_mid_outer"] = observed["ref"]() is not None
            return result + 2

    system = CountryTaxBenefitSystem()
    system.add_variable(inner_manual)
    system.add_variable(outer_manual)
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    out = sim.calculate("outer_manual", PERIOD)
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32) + 52)
    assert observed["alive_mid_outer"] is False


def test_stale_read_on_collected_temporary_branch_still_prevents_caching():
    import gc
    import weakref

    from policyengine_core.country_template.entities import Person
    from policyengine_core.periods import MONTH
    from policyengine_core.variables import Variable

    observed = {"calls": 0}

    class mutates_then_discards(Variable):
        value_type = float
        entity = Person
        label = "Reads a branch, mutates it, and discards it"
        definition_period = MONTH

        def formula(person, period, parameters):
            observed["calls"] += 1
            with person.simulation.temporary_branch("stale_tmp") as branch:
                observed["ref"] = weakref.ref(branch)
                first = branch.calculate("salary", period)
                branch.set_input("salary", period, first + 10)
            del branch
            gc.collect()
            observed["alive_after_exit"] = observed["ref"]() is not None
            return first

    system = CountryTaxBenefitSystem()
    system.add_variable(mutates_then_discards)
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    out = sim.calculate("mutates_then_discards", PERIOD)
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32))
    assert observed["alive_after_exit"] is False
    assert observed["calls"] >= 2
