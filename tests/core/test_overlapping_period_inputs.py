from math import fsum

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from policyengine_core import periods
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable


def build_households(tax_benefit_system, inputs, variable="rent"):
    return SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {person: {} for person in inputs},
            "households": {
                person: {"parents": [person], variable: dict(values)}
                for person, values in inputs.items()
            },
        },
    )


def rent_total(simulation, span, household=0):
    return fsum(
        simulation.calculate("rent", month)[household]
        for month in periods.period(span).get_subperiods(periods.MONTH)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_yearly_totals_for_monthly_rent(tax_benefit_system, reverse):
    inputs = [("year:2022:2", 48), ("year:2022:10", 144)]
    if reverse:
        inputs.reverse()
    simulation = build_households(tax_benefit_system, {"A": inputs})

    assert simulation.calculate("rent", "2022-01").item() == 2
    assert simulation.calculate("rent", "2024-01").item() == 1
    for span, amount in inputs:
        assert rent_total(simulation, span) == pytest.approx(amount)


def test_joint_allocation_conserves_three_overlapping_totals(tax_benefit_system):
    inputs = [
        ("year:2022:2", 24),
        ("year:2022:10", 120),
        ("year:2024:9", 216),
    ]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    for span, amount in inputs:
        assert rent_total(simulation, span) == pytest.approx(amount)


def test_households_allocate_their_own_totals(tax_benefit_system):
    inputs_a = [("year:2022:2", 48), ("year:2022:10", 144)]
    inputs_b = [("year:2022:10", 120)]
    both = build_households(tax_benefit_system, {"A": inputs_a, "B": inputs_b})
    solo = build_households(tax_benefit_system, {"B": inputs_b})

    np.testing.assert_array_equal(both.calculate("rent", "2022-01"), [2, 1])
    np.testing.assert_array_equal(both.calculate("rent", "2024-01"), [1, 1])
    for month in periods.period("year:2022:10").get_subperiods(periods.MONTH):
        assert both.calculate("rent", month)[1] == solo.calculate("rent", month).item()
    for span, amount in inputs_a:
        assert rent_total(both, span) == pytest.approx(amount)
    assert rent_total(both, "year:2022:10", household=1) == pytest.approx(120)


def test_explicit_zero_and_omitted_month_are_distinct(tax_benefit_system):
    simulation = build_households(
        tax_benefit_system,
        {"A": [("2022-01", 0), ("2022", 120)], "B": [("2022", 120)]},
    )

    np.testing.assert_array_equal(simulation.calculate("rent", "2022-01"), [0, 10])
    assert rent_total(simulation, "2022") == pytest.approx(120)
    assert rent_total(simulation, "2022", household=1) == pytest.approx(120)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stock", [False, True], ids=["flow", "stock"])
def test_overlapping_month_spans_for_yearly_housing_tax(
    tax_benefit_system, monkeypatch, reverse, stock
):
    inputs = [("month:2022-01:18", 12), ("month:2022-01:6", 4)]
    if reverse:
        inputs.reverse()
    if stock:
        monkeypatch.setattr(
            tax_benefit_system.get_variable("housing_tax"),
            "set_input",
            set_input_dispatch_by_period,
        )
    simulation = build_households(tax_benefit_system, {"A": inputs}, "housing_tax")

    assert [
        simulation.calculate("housing_tax", year).item() for year in ("2022", "2023")
    ] == ([12, 12] if stock else [4, 8])


def test_crossing_rent_totals_are_independent_of_input_order(tax_benefit_system):
    inputs = [("year:2022:2", 48), ("year:2023:2", 96)]
    forward = build_households(tax_benefit_system, {"A": inputs})
    backward = build_households(tax_benefit_system, {"A": reversed(inputs)})

    for month in periods.period("year:2022:3").get_subperiods(periods.MONTH):
        np.testing.assert_array_equal(
            forward.calculate("rent", month), backward.calculate("rent", month)
        )
    for span, amount in inputs:
        assert rent_total(forward, span) == pytest.approx(amount)


def test_inconsistent_totals_raise(tax_benefit_system):
    inputs = [("2022", 12), ("2023", 12), ("year:2022:2", 25)]

    with pytest.raises(ValueError, match="[Ii]nconsistent.*rent"):
        build_households(tax_benefit_system, {"A": inputs})


def test_joint_allocation_keeps_small_explicit_totals(tax_benefit_system):
    inputs = [
        ("2022-01", 2**60),
        ("2022-02", 1),
        ("2022-03", -(2**60)),
        ("2022", 1),
    ]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    for month, amount in inputs[:3]:
        assert simulation.calculate("rent", month).item() == amount
    assert rent_total(simulation, "2022") == 1


def test_crossing_totals_avoid_rounding_away_a_small_total(tax_benefit_system):
    inputs = [("year:2022:2", 1e8), ("year:2023:2", 0.01)]
    simulation = build_households(tax_benefit_system, {"A": inputs})

    for span, amount in inputs:
        assert rent_total(simulation, span) == pytest.approx(amount)


def test_joint_allocation_preserves_integer_totals(isolated_tax_benefit_system):
    class integer_rent(Variable):
        value_type = int
        entity = isolated_tax_benefit_system.get_variable("rent").entity
        definition_period = periods.MONTH
        label = "Integer rent"
        set_input = set_input_divide_by_period

    isolated_tax_benefit_system.add_variable(integer_rent)
    inputs = [("2022-01", 1), ("2022", 29)]
    simulation = build_households(
        isolated_tax_benefit_system, {"A": inputs}, variable="integer_rent"
    )
    months = periods.period("2022").get_subperiods(periods.MONTH)
    values = [simulation.calculate("integer_rent", month).item() for month in months]
    assert values[0] == 1
    assert max(values[1:]) - min(values[1:]) == 1
    assert sum(values) == 29


def test_axis_inputs_apply_only_to_selected_entities(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022": 120}},
                "B": {"parents": ["B"], "rent": {"2022": 120}},
            },
            "axes": [
                [
                    {
                        "name": "rent",
                        "period": "2022-01",
                        "index": 0,
                        "count": 2,
                        "min": 0,
                        "max": 20,
                    }
                ]
            ],
        },
    )

    np.testing.assert_array_equal(
        simulation.calculate("rent", "2022-01"), [0, 10, 20, 10]
    )
    for household in range(4):
        assert rent_total(simulation, "2022", household) == pytest.approx(120)


def test_single_rent_total_keeps_its_equal_shares(tax_benefit_system):
    simulation = build_households(tax_benefit_system, {"A": [("year:2022:2", 36)]})

    for month in periods.period("year:2022:2").get_subperiods(periods.MONTH):
        assert simulation.calculate("rent", month).item() == 1.5


@given(
    annual_amounts=st.tuples(*(st.integers(-300, 300),) * 3),
    order=st.permutations((0, 1, 2)),
)
@settings(max_examples=25, deadline=None, database=None)
def test_permuted_satisfiable_rent_totals_are_conserved(
    tax_benefit_system, annual_amounts, order
):
    first, middle, last = annual_amounts
    inputs = [
        ("year:2022:2", first + middle),
        ("year:2023:2", middle + last),
        ("year:2022:3", first + middle + last),
    ]
    original = build_households(tax_benefit_system, {"A": inputs})
    permuted = build_households(tax_benefit_system, {"A": [inputs[i] for i in order]})

    for month in periods.period("year:2022:3").get_subperiods(periods.MONTH):
        np.testing.assert_array_equal(
            original.calculate("rent", month), permuted.calculate("rent", month)
        )
    for span, amount in inputs:
        assert rent_total(original, span) == pytest.approx(amount, abs=1e-4)
