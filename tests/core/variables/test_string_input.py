import numpy as np
import pytest

from policyengine_core.entities import build_entity
from policyengine_core.periods import YEAR
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable


@pytest.mark.parametrize(
    "value, expected",
    [
        (911, "911"),
        ("911", "911"),
        ("021", "021"),
        (0, "0"),
        (1.5, "1.5"),
        (np.int64(911), "911"),
        (np.float32(1.5), "1.5"),
    ],
)
def test_string_situation_input(value, expected):
    person = build_entity("person", "persons", "Person", "", is_person=True)

    class zip3(Variable):
        entity = person
        definition_period = YEAR
        value_type = str
        label = "ZIP prefix"

    system = TaxBenefitSystem([person])
    system.add_variable(zip3)
    simulation = SimulationBuilder().build_from_dict(
        system, {"persons": {"p": {"zip3": {"2024": value}}}}
    )
    assert simulation.calculate("zip3", "2024").item() == expected
