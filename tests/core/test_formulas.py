import types

import numpy as np
import pytest

from policyengine_core import CoreDeprecationWarning, commons, periods
from policyengine_core.commons import formulas
from policyengine_core.commons.formulas import add, and_, for_each_variable
from policyengine_core.country_template import entities
from policyengine_core.populations import ADD
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import QuantityType, Variable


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


class savings(Variable):
    value_type = float
    entity = entities.Person
    definition_period = periods.MONTH
    quantity_type = QuantityType.STOCK
    label = "savings, which only ADD sums over a year's months"


@pytest.fixture(scope="module", autouse=True)
def add_variables_to_tax_benefit_system(tax_benefit_system):
    tax_benefit_system.add_variables(
        choice, uses_multiplication, uses_switch, returns_scalar, savings
    )


@pytest.fixture
def two_households(tax_benefit_system):
    """Ana and Ben, who save and pay 40 in rent, and Cai, who only saves."""
    simulation = SimulationBuilder().build_from_entities(
        tax_benefit_system,
        {
            "persons": {
                "Ana": {"savings": {"2026-01": 100, "2026-02": 50}},
                "Ben": {"savings": {"2026-01": 120, "2026-02": 80}},
                "Cai": {"savings": {"2026-01": 40, "2026-02": 20}},
            },
            "households": {
                "first": {"parents": ["Ana", "Ben"], "rent": {"2026-01": 40}},
                "second": {"parents": ["Cai"]},
            },
        },
    )
    return simulation.populations["household"]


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
    with pytest.warns(CoreDeprecationWarning, match=r"model_api\.switch"):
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
    with pytest.warns(CoreDeprecationWarning, match=r"model_api\.switch"):
        uses_switch = simulation.calculate("uses_switch", period=month)
    assert np.all(uses_switch == uses_multiplication)


def test_for_each_variable_with_no_variables(simulation, month):
    person = simulation.populations["person"]
    assert np.array_equal(add(person, month, []), np.zeros(person.count))
    assert np.array_equal(and_(person, month, []), np.ones(person.count))
    with (
        pytest.warns(CoreDeprecationWarning, match=r"model_api\.for_each_variable"),
        pytest.raises(ValueError, match="empty list"),
    ):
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


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("or_", {}, [350 + 40, 60]),
        ("multiply", {}, [350 * 40, 0]),
        ("for_each_variable", {}, [350 + 40, 60]),
        ("for_each_variable", {"group_agg_func": "max"}, [200 + 40, 60]),
        ("for_each_variable", {"agg_func": "min"}, [40, 0]),
    ],
)
def test_deprecated_combinations_use_their_arguments(
    two_households, name, arguments, expected
):
    """Each passes on ``options=[ADD]``, and the operations it is given.

    Over the year's months, the first household's savings add up to 150 and 200.
    """
    combine = getattr(formulas, name)
    with pytest.warns(CoreDeprecationWarning, match=rf"model_api\.{name} is"):
        combined = combine(
            two_households,
            periods.period("2026"),
            ["savings", "rent"],
            options=[ADD],
            **arguments,
        )
    np.testing.assert_allclose(combined, expected)


@pytest.mark.parametrize("name", ["sum_of_variables", "any_of_variables"])
def test_deprecated_sums_add_their_variables(two_households, name):
    """Each adds the variables of its list, or of the parameter it names."""
    january = periods.period("2026-01")
    parameters = types.SimpleNamespace(gov=types.SimpleNamespace(sources=["rent"]))
    with pytest.warns(CoreDeprecationWarning, match=rf"model_api\.{name} is"):
        add_list = getattr(formulas, name)(["savings", "rent"])
    with pytest.warns(CoreDeprecationWarning, match=rf"model_api\.{name} is"):
        add_parameter = getattr(formulas, name)("gov.sources")
    summed = add_list(two_households, january, None)
    np.testing.assert_allclose(summed, [100 + 120 + 40, 40])
    summed = add_parameter(two_households, january, lambda period: parameters)
    np.testing.assert_allclose(summed, [40, 0])


def test_uprated_uses_its_parameter_and_start_year():
    """The formula starts in ``start_year`` and grows with the parameter ``by``."""
    with pytest.warns(CoreDeprecationWarning, match=r"model_api\.uprated is"):
        uprate = formulas.uprated(by="gov.index", start_year=2020)
    variable = uprate(type("rent", (), {}))
    rent = {2025: 50}
    index = {2025: 100, 2026: 110}
    uprated_rent = variable.formula_2020(
        lambda name, period: rent[period.start.year],
        periods.period("2026"),
        lambda period: types.SimpleNamespace(
            gov=types.SimpleNamespace(index=index[period.start.year])
        ),
    )
    assert uprated_rent == pytest.approx(55)
    assert not hasattr(variable, "formula_2015")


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
