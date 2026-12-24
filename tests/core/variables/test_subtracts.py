import pytest

from policyengine_core.entities import Entity
from policyengine_core.model_api import ETERNITY, Variable
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem


def test_bad_subtracts_raises_error():
    """A basic test of an ill-defined subtracts attribute in a variable."""
    person_entity = Entity("person", "people", "Person", "A person")
    system = TaxBenefitSystem([person_entity])

    class some_income(Variable):
        value_type = float
        entity = person_entity
        definition_period = ETERNITY
        label = "Income"
        subtracts = ["income_not_defined"]

    system.add_variables(some_income)

    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "people": {
                "person": {},
            },
        },
    )

    with pytest.raises(ValueError, match="income_not_defined"):
        simulation.calculate("some_income")
