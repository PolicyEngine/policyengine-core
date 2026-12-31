"""An index of 0 in a year that an amount's growth reads is refused.

The error is the same at the build and after each way of giving a reform to a
system that is already built.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.simulations import Simulation
from tests.fixtures.recalculating_system import (
    AN_INDEXED_VALUE,
    INDEXED_AS_IN_CURRENT_LAW,
    MIDDLE_OF_2021,
    MONTH_OF_2021,
    SYSTEM_SETTINGS,
    WAYS,
    amount_in,
    apply_to_the_system,
    dated_values,
    recalculating_class,
)
from tests.fixtures.small_parameter_system import ONE_PERSON, parameters_of

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

AMOUNTS_THAT_GROW = {
    "an amount": """
metadata:
  uprating: price_index
values:
  2020-01-01: 1000
""",
    "an older form with rounding": """
metadata:
  uprating:
    parameter: price_index
    rounding:
      type: nearest
      interval: 10
values:
  2020-01-01: 1000
""",
    "each from the one before, at a defined interval": """
metadata:
  uprating:
    parameter: price_index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-07-01
values:
  2020-07-01: 1000
""",
    "each from the one before, unrounded": """
metadata:
  uprating:
    parameter: price_index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-07-01
    rounding:
      type: downwards
      interval: 1
      carry_unrounded: true
values:
  2020-07-01: 1000
""",
    "each from the one before, in four parts": """
metadata:
  uprating:
    index:
      parameter: price_index
    grow_from: previous_rounded_value
    rounding:
      type: nearest
      interval: 1
values:
  2020-01-01: 1000
""",
    "from a base amount, with a minimum": """
metadata:
  uprating:
    index:
      parameter: price_index
    grow_from:
      base:
        period: 2020
    limits:
      minimum: base
values:
  2020-01-01: 1000
""",
    "an infinite amount": """
metadata:
  uprating: price_index
values:
  2020-01-01: .inf
""",
    "an infinite amount in an older form": """
metadata:
  uprating:
    parameter: price_index
values:
  2020-01-01: .inf
""",
}


def index_of_zero(year: int) -> dict[str, dict[str, float]]:
    """Return a reform that sets the index to 0 for one year."""
    return {"price_index": {f"{year}-01-01.{year}-12-31": 0}}


def zero_index_error(year: int, action: str = "uprate") -> str:
    """Return the pattern of the error for an index of 0 in ``year``."""
    return (
        rf"^Failed to {action} (amount|flat) \(in .*\.yaml\): Cannot uprate a nonzero "
        rf"amount: the index price_index is 0 in {year}\.$"
    )


def class_with_one_amount(folder: Path, amount_file: str, **settings: Any) -> Any:
    """Return a recalculating class in which only one amount follows the index."""
    system_class = recalculating_class(folder, **settings)
    (folder / "amount.yaml").write_text(amount_file)
    (folder / "supplement.yaml").unlink()
    return system_class


@pytest.mark.parametrize("settings", SYSTEM_SETTINGS.values(), ids=SYSTEM_SETTINGS)
@pytest.mark.parametrize("year", [2020, 2021, 2022])
@pytest.mark.parametrize(
    "amount_file", AMOUNTS_THAT_GROW.values(), ids=AMOUNTS_THAT_GROW
)
@pytest.mark.parametrize("give", WAYS)
def test_an_index_set_to_zero_raises_in_every_way(
    tmp_path: Path,
    give: Callable[[Any, Any], Any],
    amount_file: str,
    year: int,
    settings: dict[str, Any],
):
    """2020 is the year of the newest stated value, and growth reads the others."""
    system_class = class_with_one_amount(tmp_path, amount_file, **settings)
    reform = index_of_zero(year)
    with pytest.raises(ValueError, match=zero_index_error(year)):
        system_class(reform=reform)
    system = system_class()
    values_before = dated_values(system)
    amount_before = amount_in(system)

    for _ in range(2):
        with pytest.raises(ValueError, match=zero_index_error(year)):
            give(system, reform)

    values_after = dated_values(system)
    assert values_after["amount"] == values_before["amount"]
    assert values_after["flat"] == values_before["flat"]
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    assert simulation.calculate("allowance", MONTH_OF_2021) == [amount_before]


def test_a_simulation_calculates_after_an_index_was_set_to_zero(tmp_path: Path):
    system = recalculating_class(tmp_path)()
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)

    with pytest.raises(ValueError, match=zero_index_error(2021)):
        simulation.apply_reform(index_of_zero(2021))

    assert system.parameters.price_index(MIDDLE_OF_2021) == 0
    assert simulation.calculate("allowance", MONTH_OF_2021) == [1200]
    simulation.apply_reform({"price_index": {"2021-01-01": 240}})
    assert simulation.calculate("allowance", MONTH_OF_2021) == [2400]


def test_the_error_names_the_year_in_which_the_index_is_zero(tmp_path: Path):
    """The amount for 2022 reads the index a half year earlier."""
    amount_file = """
metadata:
  uprating:
    index:
      parameter: price_index
      read:
        month: 7
        day: 1
        years_before: 1
      values_start:
        month: 1
        day: 1
values:
  2021-01-01: 1000
"""
    system = class_with_one_amount(tmp_path, amount_file)()

    with pytest.raises(ValueError, match="price_index is 0 in 2021"):
        system.apply_reform_set(index_of_zero(2021))


@pytest.mark.parametrize(
    "form", [form for form in AMOUNTS_THAT_GROW if not form.startswith("an infinite")]
)
def test_an_amount_of_zero_takes_an_index_of_zero(tmp_path: Path, form: str):
    system_class = class_with_one_amount(
        tmp_path, AMOUNTS_THAT_GROW[form].replace(": 1000", ": 0")
    )

    system = apply_to_the_system(system_class(), index_of_zero(2021))

    assert parameters_of(system).price_index(MIDDLE_OF_2021) == 0
    assert parameters_of(system).amount("2022-07-01") == 0


@pytest.mark.parametrize("year", [2020, 2022])
@pytest.mark.parametrize("give", WAYS)
def test_an_indexed_value_refuses_an_index_of_zero(
    tmp_path: Path, give: Callable[[Any, Any], Any], year: int
):
    """2020 is the year that the reform's value starts in."""
    system_class = class_with_one_amount(tmp_path, "values: {2020-01-01: 1}")
    reform = {**AN_INDEXED_VALUE, **index_of_zero(year)}

    error = zero_index_error(year, "index the reform value of")
    with pytest.raises(ValueError, match=error):
        system_class(reform=reform)
    with pytest.raises(ValueError, match=error):
        give(system_class(), reform)


@pytest.mark.parametrize("give", WAYS)
def test_an_indexed_value_takes_an_index_of_zero_after_its_end(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """Its growth reads no index from after the last day of the change."""
    system_class = class_with_one_amount(tmp_path, "values: {2020-01-01: 1}")
    [indexed_value] = AN_INDEXED_VALUE["flat"].values()
    reform = {"flat": {"2020-01-01.2021-12-31": indexed_value}, **index_of_zero(2022)}

    for system in (system_class(reform=reform), give(system_class(), reform)):
        flat = parameters_of(system).flat
        assert [flat(f"{year}-07-01") for year in (2020, 2021, 2022)] == [50, 60, 10]


def test_a_value_indexed_as_a_current_law_of_zero_stays(tmp_path: Path):
    """Current law starts at 0, so no later value of it gives a rate of growth."""
    system_class = class_with_one_amount(
        tmp_path, "values: {2020-01-01: 0, 2021-01-01: 0, 2022-01-01: 50}"
    )

    amount = parameters_of(system_class(reform=INDEXED_AS_IN_CURRENT_LAW)).amount

    assert [amount(f"{year}-07-01") for year in (2020, 2022)] == [500, 500]


def test_a_value_does_not_grow_on_from_a_current_law_of_zero(tmp_path: Path):
    """Its minimum keeps the value at 500 where current law falls to 0."""
    system_class = class_with_one_amount(
        tmp_path, "values: {2020-01-01: 100, 2022-01-01: 0, 2023-01-01: 50}"
    )
    indexing = {
        "grow_from": "previous_rounded_value",
        "limits": {"minimum": "previous_value"},
    }

    with pytest.raises(ValueError, match="amount is 0 in 2022"):
        system_class(
            reform={"amount": {"2020-01-01": {"value": 500, "indexing": indexing}}}
        )


@pytest.mark.parametrize("give", WAYS)
def test_a_value_indexed_as_in_current_law_falls_to_zero_with_it(
    tmp_path: Path, give: Callable[[Any, Any], Any]
):
    """No index is 0: the law's own amount ends, as a temporary credit does."""
    system_class = class_with_one_amount(
        tmp_path, "values: {2020-01-01: 100, 2022-01-01: 0}"
    )

    for system in (
        system_class(reform=INDEXED_AS_IN_CURRENT_LAW),
        give(system_class(), INDEXED_AS_IN_CURRENT_LAW),
    ):
        amount = parameters_of(system).amount
        assert [amount(f"{year}-07-01") for year in (2021, 2022, 2024)] == [500, 0, 0]
