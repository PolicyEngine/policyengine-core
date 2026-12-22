"""Situations and helpers for the dependency recorder's tests."""

from __future__ import annotations

import importlib
import importlib.util

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

YEAR = "2022"
JANUARY = "2022-01"
FEBRUARY = "2022-02"
ROOT = ("default",)

SITUATION = {
    "persons": {
        "a": {"salary": {YEAR: 48000.0}, "age": {JANUARY: 40}},
        "b": {"salary": {YEAR: 12000.0}, "age": {JANUARY: 20}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


# ----- Helpers ----- #


def _module(name):
    """Import and return the module ``name``, which this change adds.

    An assertion fails while the module does not exist.
    """
    spec = importlib.util.find_spec(name)
    assert spec is not None, f"{name} does not exist"
    return importlib.import_module(name)


def _record_module():
    return _module("policyengine_core.simulations.dependency_record")


def _recorder_module():
    return _module("policyengine_core.tracers.dependency_recorder")


def _key(branch_path, variable, period):
    return _record_module().DependencyKey.of(tuple(branch_path), variable, period)


def _recording(simulation):
    """``simulation.record_dependencies()``; an assertion fails while it does not exist."""
    assert hasattr(simulation, "record_dependencies"), "record_dependencies is missing"
    return simulation.record_dependencies()


def _person_variable(
    name,
    formula=None,
    definition_period=periods.MONTH,
    value_type=float,
    **attributes,
):
    attributes.update(
        {
            "value_type": value_type,
            "entity": entities.Person,
            "definition_period": definition_period,
            "label": name,
        }
    )
    if formula is not None:
        attributes["formula"] = formula
    return type(name, (Variable,), attributes)


def _system_with(*variables):
    system = CountryTaxBenefitSystem()
    system.add_variables(*variables)
    return system


def _simulation(system=None, situation=SITUATION):
    return SimulationBuilder().build_from_entities(
        system if system is not None else CountryTaxBenefitSystem(), situation
    )


def _record_of(recorder, branch_path, variable, period):
    record = recorder.record()
    key = _key(branch_path, variable, period)
    assert key in record.keys, sorted(str(found) for found in record.keys)
    return record.keys[key]


def _period(value: str) -> periods.Period:
    result = periods.period(value)
    assert result is not None
    return result
