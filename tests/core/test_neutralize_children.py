"""A reform can repeal the exemptions listed by an aggregate."""

import numpy as np
import pytest

from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import YEAR
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable
from tests.fixtures.reform_holders import Person


def exemption_a(person, period):
    return person.filled_array(100)


def exemption_b(person, period):
    return person.filled_array(200)


def read_a(person, period):
    return person("a", period)


class a(Variable):
    label = "Exemption A"
    value_type = int
    entity = Person
    definition_period = YEAR
    default_value = 3

    formula = exemption_a


class b(Variable):
    label = "Exemption B"
    value_type = int
    entity = Person
    definition_period = YEAR

    formula = exemption_b


class direct_reader(Variable):
    label = "Direct reader"
    value_type = int
    entity = Person
    definition_period = YEAR

    formula = read_a


def build_system(components):
    class state_exemptions(Variable):
        label = "State exemptions"
        value_type = int
        entity = Person
        definition_period = YEAR
        adds = components

    system = TaxBenefitSystem([Person])
    system.add_variables(a, b, direct_reader, state_exemptions)
    system.parameters = ParameterNode(
        "",
        data={
            "state": {
                "amount": {"values": {"2024-01-01": 10}},
                "names": {
                    "values": {
                        "2024-01-01": ["a", "state.amount"],
                        "2025-01-01": ["b"],
                    }
                },
            }
        },
    )
    return system


def amounts(system, year):
    simulation = SimulationBuilder().build_from_dict(system, {"persons": {"p": {}}})
    names = ("state_exemptions", "a", "b", "direct_reader")
    return tuple(np.asarray(simulation.calculate(name, year)).item() for name in names)


def test_repealing_only_the_aggregate_keeps_both_exemptions():
    system = build_system(["a", "b"])
    assert amounts(system, "2024") == (300, 100, 200, 100)
    system.neutralize_variable("state_exemptions")
    assert amounts(system, "2024") == (0, 100, 200, 100)


@pytest.mark.parametrize(
    "components", [["a", "b"], ["a", "state.amount", "b"], "state.names"]
)
def test_repeal_includes_every_exemption_across_dates(components):
    system = build_system(components)
    system.neutralize_variable("state_exemptions", neutralize_children=True)
    for year in ("2024", "2025"):
        assert amounts(system, year) == (0, 3, 0, 3)


def test_repeal_without_adds():
    system = build_system(["a", "b"])
    system.neutralize_variable("a", neutralize_children=True)
    assert amounts(system, "2024") == (203, 3, 200, 3)


def test_repeal_stops_at_direct_adds_and_ignores_subtracts():
    system = build_system(["a"])

    class total(Variable):
        label = "Total"
        value_type = int
        entity = Person
        definition_period = YEAR
        adds = ["state_exemptions"]
        subtracts = ["b"]

    system.add_variable(total)
    system.neutralize_variable("total", neutralize_children=True)
    assert amounts(system, "2024") == (0, 100, 200, 100)
