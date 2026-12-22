"""Country packages find inputs in a holder and must not lose any.

They read them with ``Holder.get_known_periods`` and ``Holder.get_array``, to
move ``employment_income`` to the variable it derives from, say. In core's
country template, a ``null`` beside another person's value must leave an input
those two methods show, and a firm's partial input must never look like none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.entities import Entity, build_entity
from policyengine_core.errors import (
    PartialInputError,
    PartialInputNotCarriedWarning,
    PeriodMismatchError,
)
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.model_api import ETERNITY, MONTH
from policyengine_core.parameters import ParameterNode
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from tests.fixtures.firms import (
    PERIOD,
    YEAR_KEY,
    Firm,
    FirmSystem,
    Household,
    Person,
    firm_simulation,
    firms,
    variable,
)

if TYPE_CHECKING:
    from policyengine_core.simulations import Simulation

JANUARY = PERIOD.start.period("month")
JANUARY_KEY = str(JANUARY)


def values(sim: Simulation, name: str, when: Any) -> list:
    """Calculate a variable."""
    return np.asarray(sim.calculate(name, when)).tolist()


def read_inputs(sim: Simulation, name: str) -> dict[str, list]:
    """Read a variable's inputs as a country package moving them does."""
    holder = sim.get_holder(name)
    return {
        str(when): np.asarray(holder.get_array(when)).tolist()
        for when in holder.get_known_periods()
    }


def couple(**options: Any) -> Simulation:
    """Build a template household: one person's tax is given, one's is null."""
    situation = {
        "persons": {
            "ann": {"income_tax": {JANUARY_KEY: 500.0}},
            "bob": {"income_tax": {JANUARY_KEY: None}},
        },
        "households": {"home": {"parents": ["ann", "bob"]}},
        **options,
    }
    return SimulationBuilder().build_from_entities(CountryTaxBenefitSystem(), situation)


def test_a_null_beside_a_persons_value_is_read_as_a_stored_input():
    sim = couple()

    assert read_inputs(sim, "income_tax") == {JANUARY_KEY: [500.0, 0.0]}
    assert np.asarray(sim.calculate("income_tax", JANUARY)).tolist() == [500.0, 0.0]


def test_an_axis_beside_a_persons_null_is_read_as_a_stored_input():
    axis = {
        "name": "income_tax",
        "count": 3,
        "min": 10,
        "max": 30,
        "period": JANUARY_KEY,
    }
    sim = couple(axes=[[axis]])

    expected = [10.0, 0.0, 20.0, 0.0, 30.0, 0.0]
    assert read_inputs(sim, "income_tax") == {JANUARY_KEY: expected}
    assert np.asarray(sim.calculate("income_tax", JANUARY)).tolist() == expected


def test_a_missing_persons_value_raises_and_changes_nothing():
    sim = couple()

    with pytest.raises(ValueError, match="NaN"):
        sim.set_input("income_tax", JANUARY, [np.nan, 1.0])

    assert read_inputs(sim, "income_tax") == {JANUARY_KEY: [500.0, 0.0]}


def firms_supplying(employees: list[float]) -> Simulation:
    """Build two firms with 1,000 and 200 of turnover, and an employees input."""
    sim = firm_simulation(
        {
            "people": {"ann": {}},
            "firms": {
                "acme": {"turnover": {YEAR_KEY: 1_000.0}},
                "bolt": {"turnover": {YEAR_KEY: 200.0}},
            },
        }
    )
    values = np.asarray(employees, dtype=float)
    supplied = ~np.isnan(values)
    sim.set_input("employees", PERIOD, np.nan_to_num(values), supplied=supplied)
    return sim


def test_a_firms_partial_input_is_listed_and_not_read_as_no_input():
    sim = firms_supplying([7, np.nan])
    holder = sim.get_holder("employees")

    assert holder.get_known_periods() == [PERIOD]
    assert holder.get_known_periods("default") == [PERIOD]
    assert sim.populations["firm"].has_any_input("employees")
    with pytest.raises(PartialInputError, match="employees"):
        read_inputs(sim, "employees")
    with pytest.raises(PartialInputError, match="employees"):
        sim.get_array("employees", PERIOD)

    assert np.asarray(sim.calculate("employees", PERIOD)).tolist() == [7, 2]
    assert read_inputs(sim, "employees") == {YEAR_KEY: [7, 2]}


def test_a_branch_reads_its_own_partial_input_before_its_parents_value():
    sim = firms_supplying([4, 5])
    branch = sim.get_branch("other")
    branch.set_input("employees", PERIOD, [7, 0], supplied=[1, 0])

    with pytest.raises(PartialInputError, match="employees"):
        branch.get_array("employees", PERIOD)
    assert np.asarray(branch.calculate("employees", PERIOD)).tolist() == [7, 2]
    assert np.asarray(sim.calculate("employees", PERIOD)).tolist() == [4, 5]


def filled(value: float) -> Any:
    """Return a formula giving every record ``value``."""
    return lambda population, _period: population.filled_array(value)


ENTITIES = {"person": Person, "household": Household, "firm": Firm}
MARCH = JANUARY.offset(2)


def two_of_each() -> Simulation:
    """Build two people, households and firms, with plain and formula variables."""
    system = FirmSystem()
    for key, entity in ENTITIES.items():
        for kind, formula in (("plain", {}), ("formula", {"formula": filled(3.0)})):
            system.add_variable(variable(f"{key}_{kind}", entity, **formula))
            system.add_variable(
                variable(
                    f"{key}_monthly_{kind}",
                    entity,
                    definition_period=MONTH,
                    set_input=set_input_dispatch_by_period,
                    **formula,
                )
            )
    situation = {
        "people": {"ann": {}, "bob": {}},
        "households": {"one": {"members": ["ann"]}, "two": {"members": ["bob"]}},
        "firms": {"acme": {}, "bolt": {}},
    }
    return SimulationBuilder().build_from_entities(system, situation)


def state(sim: Simulation, name: str) -> tuple:
    """Give all a holder keeps of a variable's inputs."""
    holder = sim.get_holder(name)
    stored = {
        str(when): np.asarray(holder._get_array_from_storage(when, "default")).tolist()
        for _, when in holder._memory_storage.get_known_branch_periods()
    }
    partial = {
        str(when): [np.asarray(part).tolist() for part in holder._partial_inputs[key]]
        for key in holder._partial_inputs
        for when in key[:1]
    }
    masks = {str(key[0]): mask.tolist() for key, mask in holder._input_masks.items()}
    return stored, partial, masks


TAKES_NO_MASK = "|root entity"
REFUSED: dict[str, tuple[Any, dict, str]] = {
    "length": ([1, 2, 3], {}, "3"),
    "missing": ([np.nan, np.nan], {}, "NaN"),
    "text": (["many", "few"], {}, "many|would be lost"),
    "mask length": ([1, 2], {"supplied": [1, 0, 1]}, "3 value" + TAKES_NO_MASK),
    "masked text": (
        ["many", 1],
        {"supplied": [1, 0]},
        "many" + TAKES_NO_MASK,
    ),
}


@pytest.mark.parametrize("refused", REFUSED)
@pytest.mark.parametrize("supplied", [[1, 1], [1, 0]], ids=["full", "partial"])
@pytest.mark.parametrize("kind", ["plain", "formula"])
@pytest.mark.parametrize("key", ENTITIES)
def test_a_refused_input_changes_nothing(key, kind, supplied, refused):
    if supplied == [1, 0] and kind == "formula" and key != "firm":
        pytest.skip("takes no mask")
    sim = two_of_each()
    array, options, message = REFUSED[refused]
    for name, when in (
        (f"{key}_{kind}", PERIOD),
        (f"{key}_monthly_{kind}", MARCH),
    ):
        sim.set_input(name, when, [5.0, 6.0], supplied=supplied)
        before = state(sim, name)
        for target in (when, PERIOD):
            with pytest.raises(ValueError, match=message):
                sim.set_input(name, target, array, **options)
            with pytest.raises(ValueError, match=message):
                sim.get_holder(name).set_input(target, array, **options)
        assert state(sim, name) == before


def test_a_years_partial_input_is_spread_over_its_months_with_the_mask():
    sim = two_of_each()
    sim.set_input("firm_monthly_formula", PERIOD, [5.0, 6.0], supplied=[1, 0])
    sim.set_input("person_monthly_plain", PERIOD, [5.0, 6.0], supplied=[1, 0])

    for month in PERIOD.get_subperiods(MONTH):
        assert values(sim, "firm_monthly_formula", month) == [5.0, 3.0]
        assert values(sim, "person_monthly_plain", month) == [5.0, 0.0]
        supplied = firms(sim).supplied("firm_monthly_formula", month)
        assert supplied.tolist() == [True, False]


def test_an_input_for_the_same_year_replaces_what_a_partial_one_spread():
    sim = two_of_each()
    name = "firm_monthly_formula"
    sim.set_input(name, PERIOD, [5.0, 6.0], supplied=[1, 0])

    sim.set_input(name, PERIOD, [7.0, 8.0], supplied=[0, 1])
    assert values(sim, name, MARCH) == [3.0, 8.0]
    assert firms(sim).supplied(name, MARCH).tolist() == [False, True]

    sim.set_input(name, PERIOD, [1.0, 2.0])
    assert values(sim, name, MARCH) == [1.0, 2.0]
    assert firms(sim).supplied(name, MARCH).tolist() == [True, True]


def test_a_table_for_a_year_of_a_monthly_variable_loads_twice():
    sim = two_of_each()
    table = pd.DataFrame({"firm_monthly_formula": [5.0, np.nan]})
    for _ in range(2):
        sim.set_inputs_from_table("firm", table, YEAR_KEY, missing="not_supplied")

    assert values(sim, "firm_monthly_formula", MARCH) == [5.0, 3.0]


def test_a_refused_input_for_the_year_keeps_what_was_spread():
    sim = two_of_each()
    name = "firm_monthly_formula"
    sim.set_input(name, PERIOD, [5.0, 6.0], supplied=[1, 0])

    with pytest.raises(ValueError, match="many"):
        sim.set_input(name, PERIOD, ["many", 1])
    assert values(sim, name, MARCH) == [5.0, 3.0]
    assert firms(sim).supplied(name, MARCH).tolist() == [True, False]


@pytest.mark.parametrize("value_type", [int, float])
@pytest.mark.parametrize("formula", [filled(3), None])
def test_a_record_left_out_of_a_divided_year_is_not_divided(value_type, formula):
    system = FirmSystem()
    system.add_variable(
        variable(
            "monthly",
            Firm,
            value_type=value_type,
            default_value=value_type(1),
            definition_period=MONTH,
            set_input=set_input_divide_by_period,
            formula=formula,
        )
    )
    left_out = 1 if formula is None else 3
    situation = {
        "people": {"ann": {}},
        "firms": {
            "a": {"monthly": {YEAR_KEY: 24}},
            "b": {"monthly": {YEAR_KEY: None}},
        },
    }
    sim = SimulationBuilder().build_from_entities(system, situation)
    assert values(sim, "monthly", JANUARY) == [2, left_out]

    # A month both firms gave keeps its values; the year's remainder is firm a's.
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )
    sim.set_input("monthly", MARCH, [2, 5])
    sim.set_input("monthly", PERIOD, [24, 0], supplied=[1, 0])
    assert values(sim, "monthly", MARCH) == [2, 5]
    assert values(sim, "monthly", JANUARY) == [2, left_out]

    # A year that cannot be divided leaves what was there.
    if value_type is int:
        with pytest.raises(PeriodMismatchError, match="Cannot split"):
            sim.set_input("monthly", PERIOD, [25, 0], supplied=[1, 0])
        assert values(sim, "monthly", JANUARY) == [2, left_out]


def test_a_year_that_cannot_be_divided_keeps_what_was_spread():
    system = FirmSystem()
    system.add_variable(
        variable(
            "monthly",
            Firm,
            value_type=int,
            definition_period=MONTH,
            set_input=set_input_divide_by_period,
            formula=filled(3),
        )
    )
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )
    sim.set_input("monthly", PERIOD, [24, 0], supplied=[1, 0])
    for year in ([25, 12], [24.5, 12]):
        with pytest.raises(PeriodMismatchError, match="Cannot split"):
            sim.set_input("monthly", PERIOD, year)
    assert values(sim, "monthly", MARCH) == [2, 3]
    assert firms(sim).supplied("monthly", MARCH).tolist() == [True, False]


@pytest.mark.parametrize("spread", [False, True])
def test_an_abolished_variable_is_the_default_over_a_partial_input(*, spread: bool):
    switch = {"2000-01-01": {"value": False}, "2024-03-01": {"value": True}}
    system = FirmSystem()
    system.parameters = ParameterNode(
        "", data={"gov": {"abolitions": {"monthly": switch}}}
    )
    system.add_variable(
        variable(
            "monthly",
            Firm,
            definition_period=MONTH,
            set_input=set_input_divide_by_period,
            formula=filled(3.0),
        )
    )
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )
    given = [PERIOD] if spread else [JANUARY, MARCH]
    for when in given:
        sim.set_input("monthly", when, [24.0 if spread else 2.0, 0.0], supplied=[1, 0])

    assert values(sim, "monthly", JANUARY) == [2.0, 3.0]
    assert values(sim, "monthly", MARCH) == [0.0, 0.0]


def test_another_period_over_a_spread_partial_input_is_refused():
    sim = two_of_each()
    name = "firm_monthly_formula"
    sim.set_input(name, PERIOD, [5.0, 6.0], supplied=[1, 0])
    sim.set_input(name, MARCH, [9.0, 0.0], supplied=[1, 0])

    with pytest.raises(ValueError, match="would be lost"):
        sim.set_input(name, PERIOD, [1.0, 1.0])
    assert values(sim, name, MARCH) == [9.0, 3.0]
    assert values(sim, name, JANUARY) == [5.0, 3.0]


def test_a_branch_may_set_a_year_over_its_parent_s_spread_partial_input():
    sim = two_of_each()
    name = "firm_monthly_formula"
    sim.set_input(name, PERIOD, [5.0, 6.0], supplied=[1, 0])
    branch = sim.get_branch("reform")

    branch.set_input(name, PERIOD, [1.0, 2.0])

    assert values(branch, name, MARCH) == [1.0, 2.0]
    assert values(sim, name, MARCH) == [5.0, 3.0]


def test_a_years_partial_input_needs_a_helper_for_a_monthly_variable():
    system = FirmSystem()
    system.add_variable(
        variable(
            "bare", Firm, definition_period=MONTH, set_input=None, formula=filled(3.0)
        )
    )
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )

    with pytest.raises(ValueError, match="no set_input helper"):
        sim.set_input("bare", PERIOD, [5.0, 6.0], supplied=[1, 0])
    assert state(sim, "bare") == ({}, {}, {})


def test_a_years_input_does_not_replace_a_months_partial_input():
    sim = two_of_each()
    name = "firm_monthly_formula"
    sim.set_input(name, MARCH, [5.0, 0], supplied=[1, 0])

    with pytest.raises(ValueError, match="would be lost"):
        sim.set_input(name, PERIOD, [1.0, 1.0])

    assert np.asarray(sim.calculate(name, MARCH)).tolist() == [5.0, 3.0]


def test_a_years_input_keeps_a_months_input_and_its_mask():
    sim = two_of_each()
    name = "firm_monthly_plain"
    sim.set_input(name, MARCH, [5.0, 0.0], supplied=[1, 0])
    sim.set_input(name, PERIOD, [1.0, 1.0])

    assert firms(sim).supplied(name, MARCH).tolist() == [True, False]
    assert firms(sim).supplied(name, JANUARY).tolist() == [True, True]


def test_a_full_input_replaces_a_mask():
    sim = two_of_each()
    sim.set_input("person_plain", PERIOD, [5.0, 0.0], supplied=[1, 0])
    sim.set_input("person_plain", PERIOD, [5.0, 6.0])

    assert state(sim, "person_plain") == ({YEAR_KEY: [5.0, 6.0]}, {}, {})


def one_more_than_last_year(firm: Any, when: Any) -> Any:
    """Grow a stock by one from last year's."""
    return firm("stock", when.last_year) + 1


def stock_simulation(*, spiral_loops: int) -> Simulation:
    """Build three firms, one of which supplies its stock for the year."""
    system = FirmSystem()
    system.add_variable(variable("stock", Firm, formula=one_more_than_last_year))
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}, "c": {}}}
    )
    sim.max_spiral_loops = spiral_loops
    sim.set_input("stock", PERIOD, [0, 50.0, 0], supplied=[0, 1, 0])
    return sim


def test_a_spiral_keeps_the_partial_input_it_went_through():
    # The other firms' stock goes back a year at a time until core stops it,
    # then deletes what it calculated on the way.
    sim = stock_simulation(spiral_loops=10)

    first = np.asarray(sim.calculate("stock", PERIOD)).tolist()
    assert first == [10.0, 50.0, 10.0]
    assert np.asarray(sim.calculate("stock", PERIOD)).tolist() == first
    assert firms(sim).supplied("stock", PERIOD).tolist() == [False, True, False]


def test_a_spiral_that_stops_at_a_partial_input_reads_it():
    sim = stock_simulation(spiral_loops=2)

    later = sim.calculate("stock", PERIOD.offset(2))
    assert np.asarray(later).tolist() == [2.0, 52.0, 2.0]


def dated_simulation(**attributes: Any) -> Simulation:
    """Build two firms and a variable whose formula is not for every year."""
    system = FirmSystem()
    system.auto_carry_over_input_variables = True
    system.add_variable(variable("dated", Firm, **attributes))
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )
    sim.set_input("dated", PERIOD, [0, 50.0], supplied=[0, 1])
    return sim


def test_a_partial_input_before_the_formula_starts_is_kept():
    sim = dated_simulation(formula_2025=filled(1.0))

    assert np.asarray(sim.calculate("dated", PERIOD)).tolist() == [0.0, 50.0]


def test_a_partial_input_not_carried_past_the_formulas_end_warns():
    sim = dated_simulation(formula=filled(1.0), end=f"{YEAR_KEY}-12-31")

    assert np.asarray(sim.calculate("dated", PERIOD)).tolist() == [1.0, 50.0]
    with pytest.warns(PartialInputNotCarriedWarning, match="2025 takes the default"):
        later = sim.calculate("dated", PERIOD.offset(1))
    assert np.asarray(later).tolist() == [0.0, 0.0]


def test_the_warning_names_the_earlier_input_carried_instead():
    sim = dated_simulation(formula=filled(1.0), end=f"{YEAR_KEY}-12-31")
    sim.set_input("dated", PERIOD.offset(-1), [7.0, 8.0])

    with pytest.warns(PartialInputNotCarriedWarning, match="takes the input for 2023"):
        later = sim.calculate("dated", PERIOD.offset(1))
    assert np.asarray(later).tolist() == [7.0, 8.0]


# Anthony's review of #786: a firm supplies a value, another gives ``null``.


def null_beside_a_value(name: str, key: str, **attributes: Any) -> Simulation:
    """Build two firms; acme gives ``name`` 5 for ``key``, bolt gives null."""
    system = FirmSystem()
    system.add_variable(variable(name, Firm, formula=filled(1.0), **attributes))
    situation = {
        "people": {"ann": {}},
        "firms": {"acme": {name: {key: 5.0}}, "bolt": {name: {key: None}}},
    }
    return SimulationBuilder().build_from_entities(system, situation)


def test_a_null_beside_a_firm_s_value_is_listed_as_an_input():
    sim = null_beside_a_value("given", YEAR_KEY)

    assert sim.get_holder("given").get_known_periods() == [PERIOD]
    assert values(sim, "given", PERIOD) == [5.0, 1.0]


def test_a_null_beside_a_year_s_value_of_a_monthly_variable_is_calculated():
    # The year's value is spread over its months, and each month keeps the
    # null: bolt gets the formula's value for every month, not 0.
    with pytest.raises(ValueError, match="no set_input helper"):
        null_beside_a_value(
            "monthly", YEAR_KEY, definition_period=MONTH, set_input=None
        )

    for helper, january in (
        (set_input_dispatch_by_period, 5.0),
        (set_input_divide_by_period, 5.0 / 12),
    ):
        sim = null_beside_a_value(
            "monthly", YEAR_KEY, definition_period=MONTH, set_input=helper
        )
        assert values(sim, "monthly", JANUARY) == pytest.approx([january, 1.0])
        assert np.asarray(
            sim.calculate_add("monthly", PERIOD)
        ).tolist() == pytest.approx([12 * january, 12.0])


@pytest.mark.parametrize("key", ["ETERNITY", YEAR_KEY])
def test_a_null_beside_a_firm_s_eternal_value_keeps_the_value(key: str):
    sim = null_beside_a_value("eternal", key, definition_period=ETERNITY)

    assert values(sim, "eternal", PERIOD) == [5.0, 1.0]
    assert values(sim, "eternal", "ETERNITY") == [5.0, 1.0]


@pytest.mark.parametrize("key", ["ETERNITY", YEAR_KEY])
def test_an_eternal_partial_input_may_be_given_for_any_period(key: str):
    system = FirmSystem()
    system.add_variable(
        variable("eternal", Firm, definition_period=ETERNITY, formula=filled(1.0))
    )
    sim = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )
    when = periods.period(key)
    assert when is not None
    sim.set_input("eternal", when, [5.0, 0.0], supplied=[1, 0])
    assert values(sim, "eternal", PERIOD.offset(3)) == [5.0, 1.0]

    again = SimulationBuilder().build_from_entities(
        system, {"people": {"ann": {}}, "firms": {"a": {}, "b": {}}}
    )
    table = pd.DataFrame({"eternal": [5.0, np.nan]})
    again.set_inputs_from_table("firm", table, key, missing="not_supplied")
    assert values(again, "eternal", PERIOD) == [5.0, 1.0]


def test_a_missing_firm_value_in_an_array_raises_unless_marked():
    sim = firms_supplying([4, 5])

    with pytest.raises(ValueError, match="NaN"):
        sim.set_input("employees", PERIOD, [7, np.nan])
    assert values(sim, "employees", PERIOD) == [4, 5]


def test_a_system_has_exactly_one_person_entity():
    person = build_entity("person", "people", "Person", is_person=True)
    firm = Entity("firm", "firms", "Firm", "A firm declared as a plain entity.")

    with pytest.raises(ValueError, match=r"2 are declared \(firm, person\)"):
        TaxBenefitSystem([firm, person])
    with pytest.raises(ValueError, match=r"0 are declared \(none\)"):
        TaxBenefitSystem([build_entity("firm", "firms", "Firm", is_root=True)])
