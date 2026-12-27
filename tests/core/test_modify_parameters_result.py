"""What ``modify_parameters`` does with a function that returns no parameter tree.

A reform's parameter function changes the tree it is given and returns it.
``Reform.modify_parameters`` gives it a copy, so a function that returns nothing
loses its change, and the method raises an error.
``TaxBenefitSystem.modify_parameters``, which runs when a simulation is given
the reform, hands over the system's own tree, so the change is already there:
the method keeps it, and warns that core 4.0.0 raises an error.
"""

from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core import (
    CoreDeprecationWarning,
    country_template,
    record_step_timings,
)
from policyengine_core.reforms import Reform

if TYPE_CHECKING:
    from policyengine_core.parameters import ParameterNode
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

MONTH = "2022-01"
FIRST_DAY = "2022-01-01"
SITUATION = {
    "persons": {"person": {"salary": {MONTH: 1000}}},
    "households": {"household": {"parents": ["person"]}},
}


def raise_income_tax_without_returning(parameters: Any) -> Any:
    parameters.taxes.income_tax_rate.update(start=FIRST_DAY, value=0.99)


def raise_income_tax(parameters: Any) -> ParameterNode:
    parameters.taxes.income_tax_rate.update(start=FIRST_DAY, value=0.99)
    return parameters


class ReturnsNothing(Reform):
    """A reform whose parameter function forgets ``return parameters``."""

    def apply(self) -> None:
        self.modify_parameters(raise_income_tax_without_returning)


class ReturnsTheTree(Reform):
    def apply(self) -> None:
        self.modify_parameters(raise_income_tax)


@pytest.fixture
def system() -> TaxBenefitSystem:
    return country_template.CountryTaxBenefitSystem()


def income_tax_rate(system: Any) -> float:
    return system.parameters.taxes.income_tax_rate(FIRST_DAY)


def income_tax_with(reform: Any) -> float:
    """Return the income tax on a salary of 1,000 in a simulation given ``reform``."""
    simulation: Any = country_template.Simulation(situation=SITUATION, reform=reform)
    return simulation.calculate("income_tax", MONTH)[0]


def test_a_reform_system_refuses_a_function_that_returns_no_tree(system):
    message = (
        "modifier_function raise_income_tax_without_returning in module "
        f"{__name__} must return a ParameterNode"
    )
    with pytest.raises(ValueError, match=message):
        ReturnsNothing(system)
    assert income_tax_rate(system) == 0.15


def test_a_reform_system_refuses_a_partial_function_that_returns_no_tree(system):
    class ReturnsNothingFromPartial(Reform):
        def apply(self) -> None:
            self.modify_parameters(
                functools.partial(raise_income_tax_without_returning)
            )

    with pytest.raises(ValueError, match="must return a ParameterNode"):
        ReturnsNothingFromPartial(system)


def test_a_reform_system_takes_the_tree_the_function_returns(system):
    assert income_tax_rate(ReturnsTheTree(system)) == 0.99
    assert income_tax_rate(system) == 0.15


def test_a_simulation_applies_the_change_and_warns_once():
    assert income_tax_with(None) == pytest.approx(150)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tax = income_tax_with(ReturnsNothing)
    assert tax == pytest.approx(990)
    deprecations = [
        warning
        for warning in caught
        if issubclass(warning.category, CoreDeprecationWarning)
    ]
    assert len(deprecations) == 1
    text = str(deprecations[0].message)
    assert "return parameters" in text
    assert "core 4.0.0 raises an error" in text
    assert deprecations[0].filename == __file__


def test_the_warning_names_the_reforms_file_while_steps_are_timed():
    """Timing adds no function between the reform and the method."""
    with record_step_timings(), pytest.warns(CoreDeprecationWarning) as caught:
        income_tax_with(ReturnsNothing)
    assert [warning.filename for warning in caught] == [__file__]


def test_a_function_that_returns_the_tree_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoreDeprecationWarning)
        assert income_tax_with(ReturnsTheTree) == pytest.approx(990)


@pytest.mark.parametrize(
    "modifier",
    [
        pytest.param({"taxes.income_tax_rate": {FIRST_DAY: 0.99}}, id="dictionary"),
        pytest.param(raise_income_tax, id="returns-the-tree"),
        pytest.param(
            raise_income_tax_without_returning,
            id="returns-nothing",
            marks=pytest.mark.filterwarnings("ignore::DeprecationWarning"),
        ),
    ],
)
def test_the_country_systems_method_returns_the_system(system, modifier):
    assert system.modify_parameters(modifier) is system
    assert income_tax_rate(system) == 0.99
