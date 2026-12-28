"""``TaxBenefitSystem.record_reform_writes`` says which tree a reform writes to."""

from __future__ import annotations

from typing import Any

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.parameters import ValueSource
from policyengine_core.reforms import Reform
from tests.fixtures.tree_kept_elsewhere import (
    NamesItsTree,
    TreeKeptElsewhere,
    keep_tree_elsewhere,
)

RATE_REFORM = Reform.from_dict({"taxes.income_tax_rate": {"2022-01-01": 0.42}})
SITUATION = {
    "persons": {"a": {}},
    "households": {"h": {"parents": ["a"]}},
}


class ChangesNothing(Reform):
    def apply(self):
        """Read no parameter, like a reform that changes only variables."""


def apply_to_the_system(system, reform):
    system.apply_reform_set(reform)


def apply_in_a_simulation(system, reform):
    simulation: Any = Simulation(tax_benefit_system=system, situation=SITUATION)
    simulation.apply_reform(reform)


def give_a_simulation_both(system, reform):
    Simulation(tax_benefit_system=system, reform=reform, situation=SITUATION)


@pytest.mark.parametrize(
    "apply_reform",
    [apply_to_the_system, apply_in_a_simulation, give_a_simulation_both],
)
def test_a_system_can_name_the_tree_a_reform_writes_to(apply_reform):
    system = keep_tree_elsewhere(CountryTaxBenefitSystem())
    rate = system.parameters.taxes.income_tax_rate
    assert rate.reform_values == ()

    apply_reform(system, RATE_REFORM)

    assert rate.values_list[0].value == 0.42
    assert rate.values_list[0].source is ValueSource.REFORM
    assert [change.value for change in rate.reform_values] == [0.42]


@pytest.mark.parametrize("kind", [TreeKeptElsewhere, NamesItsTree])
def test_a_reform_that_reads_no_parameter_makes_core_read_none(kind):
    """Reading ``parameters`` while a reform applies can copy the whole tree."""
    system = keep_tree_elsewhere(CountryTaxBenefitSystem(), kind)
    reads_before = system.reads_of_parameters

    system.apply_reform_set(ChangesNothing)

    assert system.reads_of_parameters == reads_before


def test_only_the_tree_given_is_marked():
    system: Any = CountryTaxBenefitSystem()
    own_rate = system.parameters.taxes.income_tax_rate
    other_tree = system.parameters.clone()
    other_rate = other_tree.taxes.income_tax_rate

    system.record_reform_writes(other_tree)
    own_rate.update(start="2022-01-01", value=0.3)
    other_rate.update(start="2022-01-01", value=0.42)

    assert own_rate.reform_values == ()
    assert [change.value for change in other_rate.reform_values] == [0.42]


def test_without_a_tree_the_systems_own_is_marked():
    system: Any = CountryTaxBenefitSystem()
    rate = system.parameters.taxes.income_tax_rate

    system.record_reform_writes()
    rate.update(start="2022-01-01", value=0.42)

    assert [change.value for change in rate.reform_values] == [0.42]


@pytest.mark.parametrize("apply_reform", [apply_to_the_system, apply_in_a_simulation])
def test_a_tree_that_a_reform_puts_in_place_is_marked(apply_reform):
    """Core asks for the system's tree again once the reform has applied."""
    system: Any = CountryTaxBenefitSystem()
    other_tree = system.parameters.clone()

    class ReplacesTheTree(Reform):
        def apply(self):
            self.parameters = other_tree

    apply_reform(system, ReplacesTheTree)
    rate = other_tree.taxes.income_tax_rate
    rate.update(start="2022-01-01", value=0.42)

    assert system.parameters is other_tree
    assert [change.value for change in rate.reform_values] == [0.42]


class SystemOfAnotherClass:
    """A system that isn't core's ``TaxBenefitSystem``, as tests of packages have."""

    parameters: Any

    def __init__(self, system: Any) -> None:
        vars(self).update(vars(system))


def test_a_simulation_applies_a_reform_to_a_system_without_the_method():
    own_system = CountryTaxBenefitSystem()
    simulation: Any = Simulation(tax_benefit_system=own_system, situation=SITUATION)
    system = SystemOfAnotherClass(own_system)
    simulation.tax_benefit_system = system
    rate = system.parameters.taxes.income_tax_rate

    class ChangesTheRate(Reform):
        def apply(self):
            rate.update(start="2022-01-01", value=0.42)

    simulation.apply_reform(ChangesTheRate)

    assert not hasattr(system, "record_reform_writes")
    assert [change.value for change in rate.reform_values] == [0.42]
