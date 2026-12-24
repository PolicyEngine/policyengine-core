import numpy as np
import pytest

from policyengine_core import commons, periods
from policyengine_core.commons import formulas
from policyengine_core.commons.formulas import add, and_, for_each_variable
from policyengine_core.country_template import entities
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable


class choice(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "choice"


class uses_multiplication(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "uses multiplication"

    def formula(person, period):
        choice = person("choice", period)
        return (choice == 1) * 80 + (choice == 2) * 90


class returns_scalar(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "returns scalar"

    def formula(person, period):
        return 666


class uses_switch(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "uses switch"

    def formula(person, period):
        choice = person("choice", period)
        return commons.switch(
            choice,
            {
                1: 80,
                2: 90,
            },
        )


@pytest.fixture(scope="module", autouse=True)
def add_variables_to_tax_benefit_system(tax_benefit_system):
    tax_benefit_system.add_variables(
        choice, uses_multiplication, uses_switch, returns_scalar
    )


@pytest.fixture
def month():
    return "2013-01"


@pytest.fixture
def simulation(tax_benefit_system, month):
    simulation_builder = SimulationBuilder()
    simulation_builder.default_period = month
    simulation = simulation_builder.build_from_variables(
        tax_benefit_system,
        {"choice": np.random.randint(2, size=1000) + 1},  # noqa: NPY002  # random choices; the test needs no fixed draw
    )
    simulation.debug = True
    return simulation


def test_switch(simulation, month):
    uses_switch = simulation.calculate("uses_switch", period=month)
    assert isinstance(uses_switch, np.ndarray)


def test_multiplication(simulation, month):
    uses_multiplication = simulation.calculate("uses_multiplication", period=month)
    assert isinstance(uses_multiplication, np.ndarray)


def test_broadcast_scalar(simulation, month):
    array_value = simulation.calculate("returns_scalar", period=month)
    assert isinstance(array_value, np.ndarray)
    assert array_value == pytest.approx(np.repeat(666, 1000))


def test_compare_multiplication_and_switch(simulation, month):
    uses_multiplication = simulation.calculate("uses_multiplication", period=month)
    uses_switch = simulation.calculate("uses_switch", period=month)
    assert np.all(uses_switch == uses_multiplication)


def test_for_each_variable_with_no_variables(simulation, month):
    person = simulation.populations["person"]
    assert np.array_equal(add(person, month, []), np.zeros(person.count))
    assert np.array_equal(and_(person, month, []), np.ones(person.count))
    with pytest.raises(ValueError, match="empty list"):
        for_each_variable(person, month, [], agg_func="max")


@pytest.mark.parametrize(
    ("second_name", "first_name"),
    [("or_", "add"), ("multiply", "and_"), ("any_of_variables", "sum_of_variables")],
)
def test_a_second_name_is_a_function_of_its_own(second_name, first_name):
    """Core can deprecate ``or_``, say, without marking ``add`` too."""
    second_function = getattr(formulas, second_name)
    assert second_function is not getattr(formulas, first_name)
    assert second_function.__name__ == second_name


def test_no_variables_through_a_projector(tax_benefit_system, month):
    """A formula for people can add up a list of their household's variables."""
    simulation = SimulationBuilder().build_from_entities(
        tax_benefit_system,
        {
            "persons": {"Ana": {}, "Ben": {}, "Cai": {}},
            "households": {
                "first": {"parents": ["Ana", "Ben"]},
                "second": {"parents": ["Cai"]},
            },
        },
    )
    household = simulation.populations["person"].household
    assert np.array_equal(add(household, month, []), [0, 0, 0])
    assert np.array_equal(and_(household, month, []), [1, 1, 1])


def test_group_encapsulation():
    """Projects a calculation to all members of an entity.

    When a household contains more than one family
    Variables can be defined for the the household
    And calculations are projected to all the member families.

    """
    from policyengine_core.entities import build_entity
    from policyengine_core.periods import ETERNITY
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

    person_entity = build_entity(
        key="person",
        plural="people",
        label="A person",
        is_person=True,
    )
    family_entity = build_entity(
        key="family",
        plural="families",
        label="A family (all members in the same household)",
        containing_entities=["household"],
        roles=[
            {
                "key": "member",
                "plural": "members",
                "label": "Member",
            }
        ],
    )
    household_entity = build_entity(
        key="household",
        plural="households",
        label="A household, containing one or more families",
        roles=[
            {
                "key": "member",
                "plural": "members",
                "label": "Member",
            }
        ],
    )

    entities = [person_entity, family_entity, household_entity]

    system = TaxBenefitSystem(entities)

    class household_level_variable(Variable):
        value_type = int
        entity = household_entity
        definition_period = ETERNITY
        label = "household level variable"

    class projected_family_level_variable(Variable):
        value_type = int
        entity = family_entity
        definition_period = ETERNITY
        label = "projected family level variable"

        def formula(family, period):
            return family.household("household_level_variable", period)

    system.add_variables(household_level_variable, projected_family_level_variable)

    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "people": {"person1": {}, "person2": {}, "person3": {}},
            "families": {
                "family1": {"members": ["person1", "person2"]},
                "family2": {"members": ["person3"]},
            },
            "households": {
                "household1": {
                    "members": ["person1", "person2", "person3"],
                    "household_level_variable": {"eternity": 5},
                }
            },
        },
    )

    assert (
        simulation.calculate("projected_family_level_variable", "2021-01-01") == 5
    ).all()
