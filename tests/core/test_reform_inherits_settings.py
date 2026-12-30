"""A ``Reform`` system keeps the settings its country's system declares.

``Reform`` subclasses ``TaxBenefitSystem``, so a setting that class declares, such as
``auto_carry_over_input_variables``, is found there and ``Reform.__getattr__`` never
reaches the baseline's value. A system built with a reform that changed nothing then
stopped carrying inputs over: a person with a salary for 2022 had none in 2027.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

INPUT_PERIOD = "2022-01"
LATER_PERIOD = "2027-01"
SALARY = 1000.0
INCOME_TAX_RATE = 0.15
RATE_PATH = "taxes.income_tax_rate"

SETTINGS = {
    "auto_carry_over_input_variables": True,
    "basic_inputs": ["salary"],
    "cache_blacklist": {"income_tax"},
    "modelled_policies": None,  # The country template declares its own.
    "person_key_plural": "persons",
}

NOT_INHERITED = {
    # Each system has its own.
    "_base_tax_benefit_system",
    "_defined_for_checks_deferred",
    "_parameters_at_instant_cache",
    "baseline",
    "entities",
    "variable_module_metadata",
    # Used to build the variables and parameters, which a reform takes from its
    # baseline already built.
    "first_parameter_instant",
    "parameter_steps",
    "parameters_dir",
    "preprocess_parameters",
    "skipped_parameter_steps",
    "variables_dir",
}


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


@pytest.mark.parametrize("setting", SETTINGS)
def test_a_reform_of_a_reform_has_each_of_the_countrys_settings(setting):
    declared = {} if SETTINGS[setting] is None else {setting: SETTINGS[setting]}
    baseline = type("System", (CountryTaxBenefitSystem,), declared)()

    reform = ChangeNothing(ChangeNothing(baseline))

    assert getattr(baseline, setting) != getattr(TaxBenefitSystem, setting)
    assert getattr(reform, setting) == getattr(baseline, setting)


def test_every_setting_the_system_class_declares_is_inherited_or_listed():
    """A setting added to ``TaxBenefitSystem`` needs a place in one of the lists.

    ``Reform.__init__`` copies the ones named here on lines of their own.
    """
    copied_on_their_own = {
        "decomposition_file_path",
        "index_reading_day",
        "parameter_aliases",
        "removed_parameters",
    }
    declared = {
        name
        for name, value in vars(TaxBenefitSystem).items()
        if not name.startswith("__")
        and not inspect.isfunction(value)
        and not isinstance(value, property)
    }

    assert declared == set(SETTINGS) | copied_on_their_own | NOT_INHERITED
