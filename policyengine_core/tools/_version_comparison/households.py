"""Read the households file that lists the fixed households to compare.

A households file is YAML with three keys:

``household_variables``
    Variables calculated for every household, in every compared year.
``population_variables``
    Variables calculated over the population sample, whose weighted totals
    are reported. Optional; defaults to ``household_variables``.
``households``
    A list of ``{name, situation}`` entries. A situation is written as for
    ``Simulation(situation=...)``. A value without a period is set for each
    compared year: a yearly variable's value for that year, a monthly
    variable's value in each of its months, and an eternal variable's value
    for all time. A value given as a mapping of periods is used as written.

Core ships one file per country package in ``household_files``.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import yaml

HOUSEHOLD_FILES = Path(__file__).parent / "household_files"


class HouseholdsFileError(ValueError):
    """A households file is not in the expected form."""


def default_households_file(country_package: str) -> Path | None:
    """Return the households file core ships for a country package, or ``None``."""
    path = HOUSEHOLD_FILES / f"{country_package.split('.', maxsplit=1)[0]}.yaml"
    return path if path.exists() else None


def _json_ready(value: object) -> object:
    """Convert YAML dates and keys so the plan can be written as JSON."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def _variable_list(contents: dict, key: str, path: Path) -> list:
    names = contents.get(key)
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        msg = f"{path}: {key} must be a list of variable names"
        raise HouseholdsFileError(msg)
    return names


def read_households(path: str | Path) -> dict:
    """Read and check a households file, returning JSON-ready contents."""
    path = Path(path)
    try:
        contents = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        msg = f"{path}: not valid YAML: {error}"
        raise HouseholdsFileError(msg) from error
    if not isinstance(contents, dict):
        msg = f"{path}: expected a mapping at the top level"
        raise HouseholdsFileError(msg)
    household_variables = _variable_list(contents, "household_variables", path)
    population_variables = (
        _variable_list(contents, "population_variables", path)
        if "population_variables" in contents
        else list(household_variables)
    )
    entries = contents.get("households")
    if not isinstance(entries, list) or not entries:
        msg = f"{path}: households must be a non-empty list"
        raise HouseholdsFileError(msg)
    names = set()
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            msg = f"{path}: household {position + 1} needs a name"
            raise HouseholdsFileError(msg)
        if entry["name"] in names:
            msg = f"{path}: the household name {entry['name']!r} is used twice"
            raise HouseholdsFileError(msg)
        names.add(entry["name"])
        if not isinstance(entry.get("situation"), dict):
            msg = f"{path}: household {entry['name']!r} needs a situation mapping"
            raise HouseholdsFileError(msg)
    return _json_ready(
        {
            "household_variables": household_variables,
            "population_variables": population_variables,
            "households": [
                {"name": entry["name"], "situation": entry["situation"]}
                for entry in entries
            ],
        }
    )
