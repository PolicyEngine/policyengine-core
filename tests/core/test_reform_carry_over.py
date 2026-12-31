"""A ``Reform`` system carries inputs over when its country's system does.

``Reform`` subclasses ``TaxBenefitSystem``, which declares
``auto_carry_over_input_variables``, so ``Reform.__getattr__`` never reaches the
baseline's value. A system built with a reform that changed nothing then
stopped carrying inputs over: a person with a salary for 2022 had none in 2027.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.reforms import Reform

INPUT_PERIOD = "2022-01"
LATER_PERIOD = "2027-01"
SALARY = 1000.0
INCOME_TAX_RATE = 0.15
RATE_PATH = "taxes.income_tax_rate"


class CarryOverSystem(CountryTaxBenefitSystem):
    """Declares the setting on the class, as the country packages do."""

    auto_carry_over_input_variables = True


class ChangeNothing(Reform):
    def apply(self):
        """Change nothing."""


def later_values(system, **simulation_arguments):
    """Return the salary and income tax of a later month than the salary's input."""
    simulation = Simulation(
        tax_benefit_system=system,
        situation={
            "persons": {"person": {"salary": {INPUT_PERIOD: SALARY}}},
            "households": {"household": {"parents": ["person"]}},
        },
        **simulation_arguments,
    )
    return [
        np.asarray(simulation.calculate(variable, LATER_PERIOD))[0]
        for variable in ("salary", "income_tax")
    ]


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda baseline: baseline, id="baseline"),
        pytest.param(ChangeNothing, id="reform"),
        pytest.param(
            lambda baseline: ChangeNothing(ChangeNothing(baseline)),
            id="reform of a reform",
        ),
        pytest.param(
            Reform.from_dict({RATE_PATH: {"2040": 0.5}}, country_id="template"),
            id="dictionary reform that starts later",
        ),
        pytest.param(
            lambda baseline: ChangeNothing(baseline).clone(), id="clone of a reform"
        ),
    ],
)
def test_an_input_carries_over_under_a_reform_that_changes_nothing(build):
    values = later_values(build(CarryOverSystem()))

    assert values == pytest.approx([SALARY, SALARY * INCOME_TAX_RATE])


def test_a_reform_system_gives_what_a_simulation_given_the_reform_gives():
    """The simulation applies the reform to the country's own system."""
    double_the_rate: Any = Reform.from_dict(
        {RATE_PATH: {"2023": 2 * INCOME_TAX_RATE}}, country_id="template"
    )

    reform_system_values = later_values(double_the_rate(CarryOverSystem()))

    assert reform_system_values == pytest.approx([SALARY, SALARY * 2 * INCOME_TAX_RATE])
    assert reform_system_values == later_values(
        CarryOverSystem(), reform=double_the_rate
    )


def test_an_input_does_not_carry_over_when_the_baseline_does_not_carry():
    system = ChangeNothing(ChangeNothing(CountryTaxBenefitSystem()))

    assert later_values(system) == [0, 0]


@pytest.mark.parametrize("baseline_carries", [True, False])
@pytest.mark.parametrize("where", ["class", "apply"])
def test_a_reforms_own_setting_is_kept(baseline_carries, where):
    """Also by a reform of that reform."""

    class OwnSetting(ChangeNothing):
        if where == "class":
            auto_carry_over_input_variables = not baseline_carries
        else:

            def apply(self):
                self.auto_carry_over_input_variables = not baseline_carries

    baseline = CarryOverSystem() if baseline_carries else CountryTaxBenefitSystem()

    # A subclass of the reform's class declares nothing itself.
    for reform_class in (OwnSetting, type("Subclass", (OwnSetting,), {})):
        reform = reform_class(baseline)
        assert reform.auto_carry_over_input_variables is not baseline_carries
        assert (
            ChangeNothing(reform).auto_carry_over_input_variables
            is not baseline_carries
        )
    assert baseline.auto_carry_over_input_variables is baseline_carries
