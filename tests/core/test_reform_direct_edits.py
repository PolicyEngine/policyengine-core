"""Reforms that change parameters without ``Parameter.update``, or only their growth.

A reform given to a system's constructor applies to parameters that have grown,
been interpolated and been copied to earlier dates already.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.parameters import Parameter, ParameterAtInstant, ValueSource
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from tests.fixtures.small_parameter_system import (
    parameters_of,
    small_system_class,
    yearly_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

INTERPOLATED_FILE = """
metadata:
  interpolation:
    interval: year
values:
  2020-01-01: 0
  2024-01-01: 40
"""


def reform_that(change: Callable[[Any], None]) -> Any:
    """Return a reform that calls ``change`` with the system's parameters."""

    class ChangesParameters(Reform):
        def apply(self) -> None:
            change(parameters_of(self))

    return ChangesParameters


# ----- Values set in place ----- #


def set_values_from_2022(parameters: Any) -> None:
    for dated_value in parameters.amount.values_list:
        if dated_value.instant_str >= "2022-01-01":
            dated_value.value = 5


def set_value_of_2022(parameters: Any) -> None:
    for dated_value in parameters.amount.values_list:
        if dated_value.instant_str == "2022-01-01":
            dated_value.value = 5


def set_the_laws_value(parameters: Any) -> None:
    parameters.amount.values_list[-1].value = 50


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (set_values_from_2022, [100, 200, 5, 5, 5, 5]),
        (set_value_of_2022, [100, 200, 5, 800, 1600, 1600]),
        # The law's own value is what the parameter grows from.
        (set_the_laws_value, [50, 100, 200, 400, 800, 800]),
    ],
)
def test_value_set_in_place_is_read(tmp_path: Path, change, expected):
    """A grown value a reform changed itself isn't grown over again."""
    system = small_system_class(tmp_path)(reform=reform_that(change))

    assert list(yearly_values(system, "amount").values()) == expected


# ----- Growth settings ----- #


def remove_growth(parameters: Any) -> None:
    del parameters.amount.metadata["uprating"]


def grow_from_2022(parameters: Any) -> None:
    parameters.amount.metadata["uprating"] = {
        "parameter": "price_index",
        "start_instant": "2022-01-01",
    }


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (remove_growth, [100, 100, 100, 100, 100, 100]),
        (grow_from_2022, [100, 100, 100, 200, 400, 400]),
    ],
)
def test_changed_growth_settings_change_the_grown_values(
    tmp_path: Path, change, expected
):
    """Values that only the earlier settings gave don't stay."""
    system = small_system_class(tmp_path)(reform=reform_that(change))

    assert list(yearly_values(system, "amount").values()) == expected


def test_removed_start_of_growth_removes_what_it_placed(tmp_path: Path):
    """Growth between two law values goes with the setting that placed it there."""
    early_growth = """
metadata:
  uprating:
    parameter: price_index
    start_instant: 2020-01-01
values:
  2020-01-01: 100
  2023-01-01: 300
"""

    def grow_after_the_last_value(parameters: Any) -> None:
        parameters.early_growth.metadata["uprating"] = "price_index"

    system_class = small_system_class(tmp_path, {"early_growth": early_growth})
    system = system_class(reform=reform_that(grow_after_the_last_value))

    law_values = list(yearly_values(system_class(), "early_growth").values())
    assert law_values[1:3] != [100, 100]
    assert list(yearly_values(system, "early_growth").values()) == [
        100,
        100,
        100,
        300,
        600,
        600,
    ]


# ----- Interpolated parameters ----- #


def assign_the_list(parameters: Any) -> None:
    ramp = parameters.ramp
    ramp.values_list = [
        ParameterAtInstant(ramp.name, "2024-01-01", {"value": 400}),
        ParameterAtInstant(ramp.name, "2020-01-01", {"value": 0}),
    ]


def set_the_last_value(parameters: Any) -> None:
    parameters.ramp.values_list[0].value = 400


def remove_interpolation(parameters: Any) -> None:
    del parameters.ramp.metadata["interpolation"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (assign_the_list, [0, 100, 200, 300, 400, 400]),
        (set_the_last_value, [0, 100, 200, 300, 400, 400]),
        (remove_interpolation, [0, 0, 0, 0, 40, 40]),
        # A dated change leaves the law's interpolated values as they are.
        (
            lambda parameters: parameters.ramp.update(period="2024", value=400),
            [0, 10, 20, 30, 400, 40],
        ),
    ],
)
def test_changed_law_values_are_interpolated_again(tmp_path: Path, change, expected):
    system_class = small_system_class(tmp_path, {"ramp": INTERPOLATED_FILE})
    system = system_class(reform=reform_that(change))

    assert list(yearly_values(system, "ramp").values()) == expected


# ----- Values copied to earlier dates ----- #


def system_with_first_instant(system_class: Any, first_instant: str) -> Any:
    class Backdated(system_class):
        first_parameter_instant = first_instant

    return Backdated


def test_index_reform_grows_a_base_amount_that_was_copied_back(tmp_path: Path):
    """The value copied to an earlier date isn't the value of the base period."""
    base_amount = """
metadata:
  uprating:
    parameter: price_index
    base:
      period: 2020
      value: 50
values:
  2022-01-01: 210
"""
    system_class = system_with_first_instant(
        small_system_class(tmp_path, {"base_amount": base_amount}), "2019-01-01"
    )
    reformed = system_class(reform={"price_index": {"2024-01-01": 32}})

    law_values = yearly_values(system_class(), "base_amount", first_year=2019)
    reformed_values = yearly_values(reformed, "base_amount", first_year=2019)

    assert list(law_values.values()) == [210, 210, 210, 210, 400, 800, 800]
    assert list(reformed_values.values()) == [210, 210, 210, 210, 400, 1600, 1600]


def test_index_reform_leaves_earlier_years_of_a_cadence(tmp_path: Path):
    """Growth that starts before the first law value starts from the law's again."""
    long_index = "values:\n" + "".join(
        f"  {year}-01-01: {100 + 10 * (year - 2015)}\n" for year in range(2015, 2025)
    )
    cadence_amount = """
metadata:
  uprating:
    parameter: long_index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-04-01
      effective: 2020-04-01
values:
  2021-01-01: 100
"""
    files = {"long_index": long_index, "cadence_amount": cadence_amount}
    system_class = system_with_first_instant(
        small_system_class(tmp_path, files), "2019-01-01"
    )
    dates = [
        f"{year}-{month}-01" for year in range(2019, 2025) for month in ("01", "04")
    ]
    law = parameters_of(system_class()).cadence_amount
    reformed = parameters_of(
        system_class(reform={"long_index": {"2024-07-01": 300}})
    ).cadence_amount

    assert [reformed(date) for date in dates] == [law(date) for date in dates]


def test_bounded_value_of_a_parameter_only_a_reform_defines(tmp_path: Path):
    """The value is copied to the earlier dates, but nothing is read after its end."""

    def add_benefit(parameters: Any) -> None:
        parameters.add_child("benefit", Parameter("benefit", {}))
        parameters.benefit.update(
            start=instant("2022-01-01"), stop=instant("2022-12-31"), value=7
        )

    system_class = system_with_first_instant(small_system_class(tmp_path), "2015-01-01")
    benefit = parameters_of(system_class(reform=reform_that(add_benefit))).benefit

    dates = ("2015-01-01", "2021-12-31", "2022-12-31", "2023-01-01")
    assert [benefit(date) for date in dates] == [7, 7, 7, None]
    assert benefit.values_list[-1].source is ValueSource.BACKDATED


def test_copied_value_follows_the_first_law_value(tmp_path: Path):
    """A reform that changes the first law value itself changes its copy too."""

    def change_the_first_value(parameters: Any) -> None:
        first_law_value = parameters.flat.values_list[-2]
        assert first_law_value.instant_str == "2020-01-01"
        first_law_value.value = 99

    system_class = system_with_first_instant(small_system_class(tmp_path), "2015-01-01")
    system = system_class(reform=reform_that(change_the_first_value))

    assert parameters_of(system).flat("2015-01-01") == 99
