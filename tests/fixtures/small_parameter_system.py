"""A small tax-benefit system whose parameters core's constructor builds."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from policyengine_core.country_template import entities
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
INTERPOLATED_FILE = """
description: An amount that rises by 10 a year between two dates.
metadata:
  interpolation:
    interval: year
values:
  2020-01-01: 0
  2024-01-01: 40
"""

ONE_PERSON = {
    "persons": {"person": {}},
    "households": {"household": {"parents": ["person"]}},
}


def small_system_class(
    folder: Path, more_files: dict[str, str] | None = None
) -> type[TaxBenefitSystem]:
    """Return a system class that loads an index, two amounts and ``more_files``.

    ``more_files`` maps a parameter's name to the text of its file.
    """
    files = {
        "price_index": INDEX_FILE,
        "amount": AMOUNT_FILE,
        "flat": FLAT_FILE,
        **(more_files or {}),
    }
    for name, text in files.items():
        (folder / f"{name}.yaml").write_text(text)

    class SmallSystem(TaxBenefitSystem):
        parameters_dir = str(folder)

        def __init__(self, reform: Any = None) -> None:
            super().__init__(entities.entities, reform=reform)

    return SmallSystem


def parameters_of(system: TaxBenefitSystem) -> Any:
    """Return a system's parameter tree, typed so that its children can be read."""
    assert system.parameters is not None
    return system.parameters


def yearly_values(
    system: TaxBenefitSystem, name: str, first_year: int = 2020
) -> dict[int, float]:
    """Return the parameter's value on 1 January of each year to 2025."""
    parameter = parameters_of(system).get_child(name)
    return {year: parameter(f"{year}-01-01") for year in range(first_year, 2026)}
