"""Firms in core's country template, added as any country package would.

A firm table loaded once, at its data year, gives later years by core's own
mechanisms, as household data does: ``uprating`` grows an input with an
index, ``auto_carry_over_input_variables`` carries one, a
``variable__period`` column gives an input for a later period, and a formula
runs where no input is given. ``Population.supplied(...,
follow_inputs=True)`` gives the records that supplied the input a value comes
from, and ``to_entity_dataframe(projected=True)`` writes
the table as of a later year.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from policyengine_core import periods
from policyengine_core.parameters import Parameter
from policyengine_core.simulations import Simulation
from policyengine_core.simulations.simulation import UpratingIndexWarning
from tests.fixtures.template_firms import TemplateWithFirms

if TYPE_CHECKING:
    from policyengine_core.periods import Period

FIRM_NAMES = ["acme", "bolt", "cube"]

# A firm table for 2022: bolt does not give its sales (NaN), and every firm
# gives its sales again for 2024, the year of a revaluation, say.
TABLE = pd.DataFrame(
    {
        "firm_id": FIRM_NAMES,
        "firm_weight": [2.0, 3.0, 4.0],
        "firm_sales": [1_000.0, np.nan, 500.0],
        "firm_sales__2024": [2_000.0, 300.0, 600.0],
        "firm_staff": [10, 20, 30],
        "firm_sector": ["FACTORY", "RETAIL", "FACTORY"],
    }
)


def simulation(*, carry_over_inputs: bool = False) -> Simulation:
    """Return a simulation of one household and three firms with no data."""
    situation = {
        "persons": {"ann": {}},
        "households": {"home": {"parents": ["ann"]}},
        "firms": {name: {} for name in FIRM_NAMES},
    }
    return Simulation(
        tax_benefit_system=TemplateWithFirms(carry_over_inputs=carry_over_inputs),
        situation=situation,
    )


def loaded(table: pd.DataFrame = TABLE, year: str = "2022", **options) -> Simulation:
    """Return a simulation with ``table`` loaded once, for ``year``."""
    sim = simulation(**options)
    sim.set_inputs_from_table("firm", table, year, missing="not_supplied")
    return sim


def year_period(year: int) -> Period:
    """Return the period of ``year``."""
    when = periods.period(str(year))
    assert when is not None
    return when


def values(sim: Simulation, name: str, year: int) -> list:
    return np.asarray(sim.calculate(name, year_period(year))).round(6).tolist()


def supplied(sim: Simulation, name: str, year: int) -> list:
    """Return which firms supplied ``name`` as an input for exactly ``year``."""
    return sim.populations["firm"].supplied(name, year_period(year)).tolist()


def follows(sim: Simulation, name: str, year: int) -> list:
    """Return which firms supplied the input ``name`` is uprated or carried from.

    That is the input ``name``'s value for ``year`` comes from.
    """
    firms = sim.populations["firm"]
    return firms.supplied(name, year_period(year), follow_inputs=True).tolist()


def test_an_input_grows_with_its_uprating_index_until_a_later_input():
    sim = loaded()

    assert values(sim, "firm_sales", 2022) == [1_000, 0, 500]
    # 110 / 100 of the 2022 input; bolt's default stays 0.
    assert values(sim, "firm_sales", 2023) == [1_100, 0, 550]
    # The 2024 column is the 2024 input, and grows from there.
    assert values(sim, "firm_sales", 2024) == [2_000, 300, 600]
    assert values(sim, "firm_sales", 2025) == [2_200, 330, 660]


def test_a_formula_runs_on_the_grown_values():
    sim = loaded()

    assert values(sim, "firm_tax", 2023) == [110, 0, 55]
    assert values(sim, "firm_tax", 2025) == [220, 33, 66]


def test_the_records_that_supplied_an_input_supply_the_values_grown_from_it():
    sim = loaded()

    # Asked before and after the value is calculated.
    assert follows(sim, "firm_sales", 2023) == [True, False, True]
    sim.calculate("firm_sales", year_period(2023))
    assert follows(sim, "firm_sales", 2023) == [True, False, True]
    # From 2024 the 2024 input, which every firm gave.
    assert follows(sim, "firm_sales", 2025) == [True, True, True]
    # Before the first input nothing is supplied: nothing carries backwards.
    assert follows(sim, "firm_sales", 2021) == [False, False, False]
    # A formula's value is not supplied.
    assert follows(sim, "firm_tax", 2023) == [False, False, False]


def test_supplied_alone_reports_inputs_for_exactly_the_period():
    sim = loaded()

    assert supplied(sim, "firm_sales", 2022) == [True, False, True]
    assert supplied(sim, "firm_sales", 2024) == [True, True, True]
    # An uprated value is not an input for its period, calculated or not.
    assert supplied(sim, "firm_sales", 2023) == [False, False, False]
    sim.calculate("firm_sales", year_period(2023))
    assert supplied(sim, "firm_sales", 2023) == [False, False, False]
    carried = loaded(carry_over_inputs=True)
    assert supplied(carried, "firm_staff", 2025) == [False, False, False]


def test_an_input_without_uprating_carries_only_where_the_system_carries_inputs():
    assert values(loaded(), "firm_staff", 2023) == [0, 0, 0]
    assert follows(loaded(), "firm_staff", 2023) == [False, False, False]

    carried = loaded(carry_over_inputs=True)
    assert values(carried, "firm_staff", 2025) == [10, 20, 30]
    assert follows(carried, "firm_staff", 2025) == [True, True, True]
    # Weights carry flat too.
    assert values(carried, "firm_weight", 2025) == [2, 3, 4]


def test_a_later_input_of_a_formula_variable_holds_for_its_own_period():
    table = TABLE.assign(firm_tax__2023=[7.0, 8.0, 9.0])
    sim = loaded(table)

    assert values(sim, "firm_tax", 2023) == [7, 8, 9]
    assert supplied(sim, "firm_tax", 2023) == [True, True, True]
    # The formula runs after it.
    assert values(sim, "firm_tax", 2024) == [200, 30, 60]
    assert follows(sim, "firm_tax", 2024) == [False, False, False]


@pytest.mark.parametrize("options", [{}, {"carry_over_inputs": True}])
def test_a_table_projected_to_a_later_year_loads_to_the_same_values(
    options: dict,
):
    sim = loaded(**options)

    table = sim.to_entity_dataframe("firm", 2023, projected=True)

    assert table.columns[0] == "firm_id"
    assert table["firm_sales"].tolist()[0::2] == [1_100, 550]
    assert np.isnan(table["firm_sales"].tolist()[1])
    assert table["firm_sales__2024"].tolist() == [2_000, 300, 600]
    # A formula variable with no input is left out, so its formula runs.
    assert "firm_tax" not in table.columns
    # An input that does not carry has no value in 2023.
    assert ("firm_staff" in table.columns) == bool(options)
    if options:
        # An enum is written by name, as a table gives it.
        assert table["firm_sector"].tolist() == ["FACTORY", "RETAIL", "FACTORY"]

    reloaded = loaded(table, "2023", **options)
    for name in ("firm_sales", "firm_tax", "firm_staff", "firm_sector", "firm_weight"):
        for year in (2023, 2024, 2025):
            assert values(reloaded, name, year) == values(sim, name, year), (
                name,
                year,
            )
    for year in (2023, 2025):
        assert follows(reloaded, "firm_sales", year) == follows(sim, "firm_sales", year)


def test_projecting_a_table_needs_one_period():
    sim = loaded()

    with pytest.raises(ValueError, match="as of one period"):
        sim.to_entity_dataframe("firm", projected=True)


def test_a_table_cannot_give_other_ids_for_a_period():
    table = TABLE.assign(firm_id__2024=["bolt", "acme", "cube"])

    with pytest.raises(ValueError, match="other ids"):
        loaded(table)
    # The same ids are allowed.
    loaded(TABLE.assign(firm_id__2024=FIRM_NAMES))


def test_an_index_of_zero_carries_the_input_unchanged_and_says_so():
    sim = simulation()
    parameters = sim.tax_benefit_system.parameters
    assert parameters is not None
    index = parameters.get_child("firms.sales_index")
    assert isinstance(index, Parameter)
    index.update(period="year:2021:1", value=0.0)
    sim.set_input("firm_sales", year_period(2021), [1_000.0, 0.0, 0.0])

    with pytest.warns(UpratingIndexWarning, match="firm_sales"):
        assert values(sim, "firm_sales", 2023)[0] == 1_000


def test_growing_from_an_index_with_values_gives_no_warning():
    sim = loaded()

    with warnings.catch_warnings():
        warnings.simplefilter("error", UpratingIndexWarning)
        values(sim, "firm_sales", 2025)
