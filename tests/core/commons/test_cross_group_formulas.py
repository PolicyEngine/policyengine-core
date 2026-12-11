import pytest

from policyengine_core.commons import formulas
from policyengine_core.entities import build_entity
from policyengine_core.periods import MONTH, YEAR
from policyengine_core.populations.config import DIVIDE
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import QuantityType, Variable


@pytest.fixture
def cross_group_simulation():
    person = build_entity("person", "persons", "Person", is_person=True)
    household = build_entity(
        "household",
        "households",
        "Household",
        roles=[
            {
                "key": "parent",
                "plural": "parents",
                "subroles": ["first_parent", "second_parent"],
            },
            {"key": "child", "plural": "children"},
        ],
    )
    family = build_entity(
        "family",
        "families",
        "Family",
        roles=[{"key": "member", "plural": "members"}],
    )

    class family_stock(Variable):
        label = "Family stock"
        value_type = float
        entity = family
        definition_period = YEAR
        quantity_type = QuantityType.STOCK

    class family_eligible(Variable):
        label = "Family is eligible"
        value_type = bool
        entity = family
        definition_period = YEAR

    class household_total(Variable):
        label = "Household calculation"
        value_type = float
        entity = household
        definition_period = YEAR

        def formula(household, period):
            return formulas.for_each_variable(household, period, ["family_stock"])

    class household_peak(household_total):
        def formula(household, period):
            return formulas.for_each_variable(
                household, period, ["family_stock"], group_agg_func="max"
            )

    class household_minimum(household_total):
        def formula(household, period):
            return formulas.for_each_variable(
                household, period, ["family_stock"], group_agg_func="min"
            )

    class household_twelfth(household_total):
        definition_period = MONTH

        def formula(household, period):
            return formulas.add(household, period, ["family_stock"], options=[DIVIDE])

    class household_all_eligible(Variable):
        label = "All families in the household are eligible"
        value_type = bool
        entity = household
        definition_period = YEAR

        def formula(household, period):
            return formulas.for_each_variable(
                household, period, ["family_eligible"], group_agg_func="all"
            )

    system = TaxBenefitSystem([person, household, family])
    system.add_variables(
        family_stock,
        family_eligible,
        household_total,
        household_peak,
        household_minimum,
        household_twelfth,
        household_all_eligible,
    )
    return SimulationBuilder().build_from_entities(
        system,
        {
            "persons": {"p": {}, "q": {}, "r": {}},
            "households": {"h": {"parents": ["p", "q"], "children": ["r"]}},
            "families": {
                "f": {
                    "members": ["p", "q"],
                    "family_stock": {"2024": 120},
                    "family_eligible": {"2024": True},
                },
                "g": {
                    "members": ["r"],
                    "family_stock": {"2024": 24},
                    "family_eligible": {"2024": False},
                },
            },
        },
    )


@pytest.mark.parametrize(
    "variable, period, expected",
    [
        ("household_total", "2024", 144.0),
        ("household_peak", "2024", 120.0),
        ("household_minimum", "2024", 24.0),
        ("household_twelfth", "2024-01", 12.0),
        ("household_all_eligible", "2024", False),
    ],
)
def test_cross_group_reducer_and_options(
    cross_group_simulation, variable, period, expected
):
    assert cross_group_simulation.calculate(variable, period).item() == expected
