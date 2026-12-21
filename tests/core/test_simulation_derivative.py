from unittest.mock import patch

import numpy as np
import pytest

from policyengine_core.entities import Entity
from policyengine_core.enums import Enum
from policyengine_core.model_api import FLOW
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, YEAR, Instant, Period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable

PERSON = Entity("person", "persons", "Person", "")
JANUARY = Period((MONTH, Instant((2024, 1, 1)), 1))
FEBRUARY = Period((MONTH, Instant((2024, 2, 1)), 1))
YEAR_2024 = Period((YEAR, Instant((2024, 1, 1)), 1))


def amount_formula(person, month):
    return person("Units", month).astype(np.float32)


def flag_formula(person, month):
    return person("Units", month) > 1


def category_formula(person, month):
    return np.where(person("Units", month) > 1, "START", "END")


class Units(Variable):
    entity = PERSON
    label = "Units"
    definition_period = MONTH
    value_type = int


class Amount(Variable):
    entity = PERSON
    label = "Amount"
    definition_period = MONTH
    value_type = float
    formula = amount_formula


class Flag(Variable):
    entity = PERSON
    label = "Flag"
    definition_period = MONTH
    value_type = bool
    formula = flag_formula


class CountedFlag(Variable):
    entity = PERSON
    label = "Flag counted over the year"
    definition_period = MONTH
    value_type = bool
    quantity_type = FLOW
    formula = flag_formula


class Status(Enum):
    START = "Start"
    END = "End"


class Category(Variable):
    entity = PERSON
    label = "Status"
    definition_period = MONTH
    value_type = Enum
    possible_values = Status
    default_value = Status.END
    formula = category_formula


@pytest.mark.parametrize("target", ["Flag", "Category"])
def test_derivative_rejects_categorical_target(target: str) -> None:
    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variables(Units, Amount, Flag, Category)
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("Units", JANUARY, [1])

    with (
        patch.object(simulation, "clone") as clone,
        patch.object(simulation, "calculate") as calculate,
        patch.object(simulation, "set_input") as set_input,
        pytest.raises(TypeError, match=rf"categorical variable '{target}'.*numeric"),
    ):
        simulation.derivative(target, "Units", JANUARY)

    clone.assert_not_called()
    calculate.assert_not_called()
    set_input.assert_not_called()
    np.testing.assert_array_equal(simulation.get_array("Units", JANUARY), [1])
    assert simulation.get_array(target, JANUARY) is None
    np.testing.assert_array_equal(
        simulation.derivative("Amount", "Units", JANUARY), [1.0]
    )


def test_derivative_checks_the_target_before_the_input() -> None:
    system = TaxBenefitSystem([PERSON])
    system.add_variables(Category)
    simulation = SimulationBuilder().build_default_simulation(system)

    with pytest.raises(TypeError, match="categorical variable 'Category'"):
        simulation.derivative("Category", "missing", JANUARY)


def test_derivative_rejects_a_yearly_count_of_a_boolean() -> None:
    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variables(Units, CountedFlag)
    simulation = SimulationBuilder().build_default_simulation(system)
    simulation.set_input("Units", JANUARY, [2])
    simulation.set_input("Units", FEBRUARY, [2])

    np.testing.assert_array_equal(simulation.calculate("CountedFlag", YEAR_2024), [2])
    with pytest.raises(TypeError, match="categorical variable 'CountedFlag'"):
        simulation.derivative("CountedFlag", "Units", YEAR_2024)
