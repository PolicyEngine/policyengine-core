"""The sequence that builds a system's parameter values, and reforms in it.

Core loads a country's parameters, matches their structure to the variables,
propagates metadata, interpolates, grows and backdates them, then adds the
abolition switches, in one named sequence
(``policyengine_core/taxbenefitsystems/parameter_build.py``). A reform's
changes are applied to the built tree, once, and only what they change is
grown again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.country_template import entities
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

if TYPE_CHECKING:
    from pathlib import Path

# The index doubles every year, so a grown value shows which year it is for.
INDEX_FILE = """
description: An index that doubles every year.
values:
  2020-01-01: 1
  2021-01-01: 2
  2022-01-01: 4
  2023-01-01: 8
  2024-01-01: 16
"""
AMOUNT_FILE = """
description: An amount that grows with the index.
metadata:
  uprating: price_index
values:
  2020-01-01: 100
"""
FLAT_FILE = """
description: An amount that doesn't grow.
values:
  2020-01-01: 10
"""

ONE_PERSON = {
    "persons": {"person": {}},
    "households": {"household": {"parents": ["person"]}},
}


@pytest.fixture
def system_class(tmp_path: Path) -> type[TaxBenefitSystem]:
    """Return a system class that loads an index and two amounts."""
    folder = tmp_path / "parameters"
    folder.mkdir()
    (folder / "price_index.yaml").write_text(INDEX_FILE)
    (folder / "amount.yaml").write_text(AMOUNT_FILE)
    (folder / "flat.yaml").write_text(FLAT_FILE)

    class SmallSystem(TaxBenefitSystem):
        parameters_dir = str(folder)

        def __init__(self, reform: Any = None) -> None:
            super().__init__(entities.entities, reform=reform)

    return SmallSystem


def parameters_of(system: TaxBenefitSystem) -> Any:
    """Return a system's parameter tree, typed so that its children can be read."""
    assert system.parameters is not None
    return system.parameters


def yearly_values(system: TaxBenefitSystem, name: str) -> dict[int, float]:
    """Return the parameter's value on 1 January of each year of the index."""
    parameter = parameters_of(system).get_child(name)
    return {year: parameter(f"{year}-01-01") for year in range(2020, 2026)}


def test_future_reform_value_leaves_earlier_years_growing(system_class):
    """A reform value dated 2024 leaves 2021 to 2023 at current law's values."""
    reformed = system_class(reform={"amount": {"2024-01-01": 5}})

    assert yearly_values(system_class(), "amount") == {
        2020: 100,
        2021: 200,
        2022: 400,
        2023: 800,
        2024: 1600,
        2025: 1600,
    }
    assert yearly_values(reformed, "amount") == {
        2020: 100,
        2021: 200,
        2022: 400,
        2023: 800,
        2024: 5,
        2025: 5,
    }


class DoublesTheFlatAmount(Reform):
    """Sets the flat amount to twice what it is when the reform applies."""

    def apply(self) -> None:
        flat = parameters_of(self).flat
        flat.update(start="2020-01-01", value=2 * flat("2020-01-01"))


def test_reform_that_doubles_a_value_applies_once(system_class):
    """Building a simulation applies its reform once, not again to its system."""

    class SmallSimulation(Simulation):
        default_tax_benefit_system = system_class

    reform: Any = DoublesTheFlatAmount
    simulation = SmallSimulation(situation=ONE_PERSON, reform=reform)

    assert parameters_of(simulation.tax_benefit_system).flat("2020-01-01") == 20
