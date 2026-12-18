"""Country packages find inputs in a holder and must not lose any.

They read them with ``Holder.get_known_periods`` and ``Holder.get_array``, to
move ``employment_income`` to the variable it derives from, say. In core's
country template, a ``null`` beside another person's value must leave an input
those two methods show, and a firm's partial input must never look like none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.errors import PartialInputError, PartialInputNotCarriedWarning
from policyengine_core.holders import set_input_dispatch_by_period
from policyengine_core.model_api import MONTH
from policyengine_core.simulations import SimulationBuilder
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
    sim.set_input("employees", PERIOD, employees)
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
    branch.set_input("employees", PERIOD, [7, np.nan])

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
        "many|must be for one month" + TAKES_NO_MASK,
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


def test_a_mask_for_another_period_unit_is_refused_before_anything_is_stored():
    sim = two_of_each()

    for name in ("firm_monthly_formula", "person_monthly_plain"):
        with pytest.raises(ValueError, match="must be for one month"):
            sim.set_input(name, PERIOD, [5.0, 6.0], supplied=[1, 0])
        assert state(sim, name) == ({}, {}, {})


def test_a_years_input_does_not_replace_a_months_partial_input():
    sim = two_of_each()
    name = "firm_monthly_formula"
    sim.set_input(name, MARCH, [5.0, np.nan])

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
    sim.set_input("stock", PERIOD, [np.nan, 50.0, np.nan])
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
    sim.set_input("dated", PERIOD, [np.nan, 50.0])
    return sim


def test_a_partial_input_before_the_formula_starts_is_kept():
    sim = dated_simulation(formula_2025=filled(1.0))

    assert np.asarray(sim.calculate("dated", PERIOD)).tolist() == [0.0, 50.0]


def test_a_partial_input_not_carried_past_the_formulas_end_warns():
    sim = dated_simulation(formula=filled(1.0), end=f"{YEAR_KEY}-12-31")

    assert np.asarray(sim.calculate("dated", PERIOD)).tolist() == [1.0, 50.0]
    with pytest.warns(PartialInputNotCarriedWarning, match="not carried to 2025"):
        later = sim.calculate("dated", PERIOD.offset(1))
    assert np.asarray(later).tolist() == [0.0, 0.0]
