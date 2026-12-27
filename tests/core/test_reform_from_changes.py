"""Reforms made from ``ParameterChange`` records with ``Reform.from_changes``."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import ParameterChange
from policyengine_core.reforms import Reform, set_parameter

RATE = "taxes.income_tax_rate"
INCOME = "benefits.basic_income"
FIRST_RATE = "taxes.social_security_contribution[0].rate"


@pytest.fixture(scope="module")
def baseline() -> Any:
    return CountryTaxBenefitSystem()


def test_changes_apply_together_in_the_order_given(baseline):
    """Of two changes that cover a day, the later one in the list applies."""
    changes = [
        ParameterChange(RATE, "2025-01-01", value=0.4),
        ParameterChange(RATE, "2020-01-01", "2026-12-31", value=0.3),
        ParameterChange(INCOME, "0000-01-01", value=700),
        ParameterChange(FIRST_RATE, "2020-01-01", value=0.05),
    ]

    reform: Any = Reform.from_changes(iter(changes), country_id="xx", name="Both")
    parameters: Any = reform(baseline).parameters

    assert (reform.country_id, reform.name) == ("xx", "Both")
    rate = parameters.taxes.income_tax_rate
    assert [rate(f"{year}-01-01") for year in (2019, 2020, 2026, 2027, 2090)] == [
        0.15,
        0.3,
        0.3,
        0.4,
        0.4,
    ]
    assert parameters.benefits.basic_income("1950-01-01") == 700
    assert parameters.get_child(FIRST_RATE)("2021-01-01") == 0.05
    assert rate.reform_values == tuple(changes[:2])
    assert baseline.parameters.taxes.income_tax_rate("2020-01-01") == 0.15


def test_dictionary_makes_the_same_changes(baseline):
    """A dictionary's keys turn into the changes a list would give."""
    reform: Any = Reform.from_dict(
        {
            RATE: {"2025-01-01": 0.4, "2020-01-01.2026-12-31": 0.3},
            INCOME: {"ETERNITY": 700},
            FIRST_RATE: 0.05,
        }
    )
    parameters: Any = reform(baseline).parameters

    assert reform.parameter_values[FIRST_RATE] == 0.05
    assert parameters.taxes.income_tax_rate.reform_values == (
        ParameterChange(RATE, "2020-01-01", "2026-12-31", value=0.3),
        ParameterChange(RATE, "2025-01-01", value=0.4),
    )
    assert parameters.benefits.basic_income.reform_values == (
        ParameterChange(INCOME, "0000-01-01", value=700),
    )
    assert parameters.get_child(FIRST_RATE).reform_values == (
        ParameterChange(FIRST_RATE, "2000-01-01", "2099-12-31", value=0.05),
    )


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (
            ParameterChange("taxes.missing", "2020-01-01", value=1),
            ValueError,
            "Could not find the parameter",
        ),
        (ParameterChange("taxes", "2020-01-01", value=1), TypeError, "not a parameter"),
        (
            ParameterChange(INCOME, "2020-01-01", value="text"),
            ParameterParsingError,
            "allowed types",
        ),
    ],
)
def test_changes_are_checked_before_any_is_applied(baseline, change, error, message):
    system = baseline.clone()
    rate: Any = system.parameters.taxes.income_tax_rate
    reform: Any = Reform.from_changes(
        [ParameterChange(RATE, "2020-01-01", value=0.4), change]
    )

    with pytest.raises(error, match=message):
        system.apply_reform_set(reform)

    assert rate("2020-01-01") == 0.15
    assert rate.reform_values == ()


def test_no_changes_change_nothing(baseline):
    reform: Any = Reform.from_changes([])
    system = reform(baseline)

    assert repr(system.parameters) == repr(baseline.parameters)


def test_country_packages_recognise_a_dictionary_reform():
    """policyengine-uk finds a dictionary's changes by these two names.

    It then reads them by its fiscal years. With either name changed, it would
    apply the class as core does, and calculate another result.
    """
    parameter_values = {RATE: {"2020-01-01": 0.4}}

    reform: Any = Reform.from_dict(parameter_values)

    assert reform.__qualname__ == "Reform.from_dict.<locals>.reform"
    held = inspect.getclosurevars(reform.apply).nonlocals
    assert held["parameter_values"] is parameter_values


def test_country_packages_find_the_parameter_that_set_parameter_changes():
    """policyengine-uk reads the path from what the two functions hold."""
    reform: Any = set_parameter(RATE, 0.4, "2026")

    assert reform.apply.__module__ == Reform.__module__
    modifier = inspect.getclosurevars(reform.apply).nonlocals["modifier"]
    assert inspect.getclosurevars(modifier).nonlocals["path"] == RATE


def test_dictionary_is_read_when_its_reform_applies(baseline):
    """A path added to the dictionary after the class was made applies too."""
    parameter_values = {RATE: {"2020-01-01": 0.4}}
    reform: Any = Reform.from_dict(parameter_values)

    parameter_values[INCOME] = {"2020-01-01": 700}
    parameters: Any = reform(baseline).parameters

    assert parameters.taxes.income_tax_rate("2020-01-01") == 0.4
    assert parameters.benefits.basic_income("2020-01-01") == 700
