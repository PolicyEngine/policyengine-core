import numpy as np

from policyengine_core.entities import Entity
from policyengine_core.model_api import ETERNITY, Variable
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem


def test_defined_for_no_deps():
    """A basic test of the defined-for logic, on a variable with no dependencies."""
    person_entity = Entity("person", "people", "Person", "A person")
    system = TaxBenefitSystem([person_entity])

    class in_england(Variable):
        value_type = bool
        entity = person_entity
        definition_period = ETERNITY
        label = "In England"

    class income(Variable):
        value_type = float
        entity = person_entity
        definition_period = ETERNITY
        label = "Income"
        defined_for = "in_england"

        def formula(person, period, parameters):
            return 1

    system.add_variables(in_england, income)

    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "people": {
                "first_person": {
                    "in_england": {2022: True},
                },
                "second_person": {
                    "in_england": {2022: False},
                },
            },
        },
    )

    np.testing.assert_array_equal(simulation.calculate("income", 2022), [1, 0])


def test_defined_for_with_deps():
    """An intermediate defined-for test, on a variable with one dependent variable."""
    person_entity = Entity("person", "people", "Person", "A person")
    system = TaxBenefitSystem([person_entity])

    class in_england(Variable):
        value_type = bool
        entity = person_entity
        definition_period = ETERNITY
        label = "In England"

    class tax(Variable):
        value_type = float
        entity = person_entity
        definition_period = ETERNITY
        label = "Tax"

        def formula(person, period, parameters):
            return 0.5

    class income(Variable):
        value_type = float
        entity = person_entity
        definition_period = ETERNITY
        label = "Income"
        defined_for = "in_england"

        def formula(person, period, parameters):
            tax = person("tax", period)
            return 1 - tax

    system.add_variables(in_england, income, tax)

    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "people": {
                "first_person": {
                    "in_england": {2022: True},
                },
                "second_person": {
                    "in_england": {2022: False},
                },
            },
        },
    )

    np.testing.assert_array_equal(simulation.calculate("income", 2022), [0.5, 0])


test_defined_for_with_deps()


def test_subset_person_count_by_role():
    from policyengine_core.country_template import CountryTaxBenefitSystem
    from policyengine_core.country_template.entities import Household
    from policyengine_core.variables.defined_for import PopulationSubset

    simulation = SimulationBuilder().build_default_simulation(
        CountryTaxBenefitSystem(), 2
    )
    subset = PopulationSubset(
        simulation.populations["household"], np.array([False, True])
    )
    role = Household.PARENT
    np.testing.assert_array_equal(subset.nb_persons(role=role), [1.0])
    np.testing.assert_array_equal(subset.nb_persons(role), [1.0])
    np.testing.assert_array_equal(subset.nb_persons(), [1])
    np.testing.assert_array_equal(subset.sum(np.array([4.0])), [4.0])
