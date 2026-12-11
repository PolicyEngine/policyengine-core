import pytest

from policyengine_core.commons import formulas
from policyengine_core.entities import build_entity
from policyengine_core.periods import MONTH, YEAR
from policyengine_core.populations.config import ADD, DIVIDE
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import QuantityType, Variable


@pytest.fixture
def cross_group_system():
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

    class family_monthly_stock(family_stock):
        definition_period = MONTH
        quantity_type = QuantityType.STOCK

    class family_eligible(Variable):
        label = "Family is eligible"
        value_type = bool
        entity = family
        definition_period = YEAR

    class family_other(family_eligible):
        label = "Family meets another condition"

    class household_first(Variable):
        label = "Household meets the first condition"
        value_type = bool
        entity = household
        definition_period = YEAR

    class household_second(household_first):
        label = "Household meets the second condition"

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

    class household_annual_stock_sum(household_total):
        def formula(household, period):
            return formulas.add(
                household, period, ["family_monthly_stock"], options=[ADD]
            )

    class household_all_eligible(Variable):
        label = "All families in the household are eligible"
        value_type = bool
        entity = household
        definition_period = YEAR

        def formula(household, period):
            return formulas.for_each_variable(
                household, period, ["family_eligible"], group_agg_func="all"
            )

    class household_all_count(Variable):
        label = "Number of conditions met by every family in the household"
        value_type = int
        entity = household
        definition_period = YEAR

        def formula(household, period):
            return formulas.for_each_variable(
                household,
                period,
                ["family_eligible", "family_other"],
                group_agg_func="all",
            )

    class household_count_household_first(household_all_count):
        label = "Number of household and family conditions met"

        def formula(household, period):
            return formulas.for_each_variable(
                household,
                period,
                [
                    "household_first",
                    "household_second",
                    "family_eligible",
                    "family_other",
                ],
                group_agg_func="all",
            )

    class household_count_family_first(household_count_household_first):
        def formula(household, period):
            return formulas.for_each_variable(
                household,
                period,
                [
                    "family_eligible",
                    "family_other",
                    "household_first",
                    "household_second",
                ],
                group_agg_func="all",
            )

    system = TaxBenefitSystem([person, household, family])
    system.add_variables(
        family_stock,
        family_monthly_stock,
        family_eligible,
        family_other,
        household_first,
        household_second,
        household_total,
        household_peak,
        household_minimum,
        household_twelfth,
        household_annual_stock_sum,
        household_all_eligible,
        household_all_count,
        household_count_household_first,
        household_count_family_first,
    )
    return system


@pytest.fixture
def cross_group_simulation(cross_group_system):
    return SimulationBuilder().build_from_entities(
        cross_group_system,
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


@pytest.mark.parametrize("eligible", [True, False])
def test_cross_group_singleton_all_stays_boolean(cross_group_simulation, eligible):
    simulation = cross_group_simulation
    simulation.set_input("family_eligible", "2024", [eligible, eligible])
    household = simulation.populations["household"]
    result = formulas.for_each_variable(
        household, "2024", ["family_eligible"], group_agg_func="all"
    )

    assert result.item() is eligible
    assert (~result).item() is (not eligible)


def test_cross_group_add_counts_two_true_all_results(cross_group_system):
    simulation = SimulationBuilder().build_from_entities(
        cross_group_system,
        {
            "persons": {"p": {}},
            "households": {"h": {"parents": ["p"]}},
            "families": {
                "f": {
                    "members": ["p"],
                    "family_eligible": {"2024": True},
                    "family_other": {"2024": True},
                },
            },
        },
    )

    assert simulation.calculate("household_all_count", "2024").item() == 2


def test_cross_group_add_counts_true_flags_in_either_order(cross_group_system):
    simulation = SimulationBuilder().build_from_entities(
        cross_group_system,
        {
            "persons": {"p": {}},
            "households": {
                "h": {
                    "parents": ["p"],
                    "household_first": {"2024": True},
                    "household_second": {"2024": True},
                },
            },
            "families": {
                "f": {
                    "members": ["p"],
                    "family_eligible": {"2024": True},
                    "family_other": {"2024": True},
                },
            },
        },
    )

    assert simulation.calculate("household_count_household_first", "2024").item() == 4
    assert simulation.calculate("household_count_family_first", "2024").item() == 4

    household = simulation.populations["household"]
    flags = ["household_first", "household_second"]
    same_group_result = formulas.for_each_variable(
        household, "2024", flags, group_agg_func="all"
    )
    assert same_group_result.item() is True
    assert formulas.add(household, "2024", flags).item() is True


def test_cross_group_explicit_add_sums_monthly_stocks(cross_group_system):
    simulation = SimulationBuilder().build_from_entities(
        cross_group_system,
        {
            "persons": {"p": {}, "q": {}},
            "households": {"h": {"parents": ["p", "q"]}},
            "families": {
                "f": {
                    "members": ["p"],
                    "family_monthly_stock": {"2024-01": 100, "2024-12": 20},
                },
                "g": {
                    "members": ["q"],
                    "family_monthly_stock": {"2024-01": 50, "2024-12": 4},
                },
            },
        },
    )

    assert simulation.calculate("household_annual_stock_sum", "2024").item() == 174.0


def test_cross_group_reducers_with_split_family(cross_group_system):
    simulation = SimulationBuilder().build_from_entities(
        cross_group_system,
        {
            "persons": {"p": {}, "q": {}, "r": {}},
            "households": {
                "h1": {"parents": ["p", "r"]},
                "h2": {"parents": ["q"]},
            },
            "families": {
                "f": {
                    "members": ["p", "q"],
                    "family_stock": {"2024": 120},
                    "family_eligible": {"2024": True},
                    "family_other": {"2024": True},
                },
                "g": {
                    "members": ["r"],
                    "family_stock": {"2024": 24},
                    "family_eligible": {"2024": False},
                    "family_other": {"2024": True},
                },
            },
        },
    )

    assert simulation.calculate("household_total", "2024").tolist() == [84.0, 60.0]
    assert simulation.calculate("household_peak", "2024").tolist() == [120.0, 120.0]
    assert simulation.calculate("household_minimum", "2024").tolist() == [24.0, 120.0]
    assert simulation.calculate("household_all_eligible", "2024").tolist() == [
        False,
        True,
    ]
    assert simulation.calculate("household_all_count", "2024").tolist() == [1, 2]
