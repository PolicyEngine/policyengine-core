"""What a simulation records of a partial input stays right everywhere.

On a branch and its parent, a clone and a restored dump; when a helper
refuses an input, a table leaves every value out, or an input is deleted.
And asking for a simulation's inputs makes no holder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from policyengine_core.errors import SituationParsingError
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.model_api import ETERNITY, MONTH
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools import simulation_dumper
from tests.fixtures.firms import PERIOD, Firm, FirmSystem, firms, variable

if TYPE_CHECKING:
    from pathlib import Path

    from policyengine_core.periods import Period
    from policyengine_core.simulations import Simulation

JANUARY = PERIOD.start.period("month")
FEBRUARY = JANUARY.offset(1)
MARCH = JANUARY.offset(2)
NAME = "monthly_sales"
# The second of three firms leaves the year out; its formula gives 3 a month.
YEAR_SALES = [1_200.0, 0.0, 2_400.0]
SUPPLIED = [1, 0, 1]
SPREAD = [100.0, 3.0, 200.0]


def filled(value: float) -> Any:
    """Return a formula giving every record ``value``."""
    return lambda population, _period: population.filled_array(value)


def system(set_input: Any = set_input_divide_by_period) -> FirmSystem:
    """Firms with monthly sales, divided from a year, and eternal variables."""
    system = FirmSystem()
    system.add_variable(
        variable(
            NAME,
            Firm,
            definition_period=MONTH,
            set_input=set_input,
            formula=filled(3.0),
        )
    )
    system.add_variable(variable("eternal", Firm, definition_period=ETERNITY))
    system.add_variable(
        variable(
            "eternal_formula", Firm, definition_period=ETERNITY, formula=filled(5.0)
        )
    )
    return system


def simulation(set_input: Any = set_input_divide_by_period) -> Simulation:
    return SimulationBuilder().build_from_entities(
        system(set_input),
        {"people": {"ann": {}}, "firms": {"a": {}, "b": {}, "c": {}}},
    )


def values(sim: Simulation, when: Period, name: str = NAME) -> list:
    return np.round(np.asarray(sim.calculate(name, when), dtype=float), 2).tolist()


def supplied(sim: Simulation, when: Period, name: str = NAME) -> list:
    return firms(sim).supplied(name, when).tolist()


def restored(sim: Simulation, tmp_path: Path) -> Simulation:
    directory = str(tmp_path / "dump")
    simulation_dumper.dump_simulation(sim, directory)
    return simulation_dumper.restore_simulation(directory, system())


def test_a_branch_spreads_a_partial_year_over_a_month_its_parent_gave():
    sim = simulation()
    sim.set_input(NAME, JANUARY, [100.0, 50.0, 200.0])
    branch = sim.get_branch("audit")

    branch.set_input(NAME, PERIOD, YEAR_SALES, supplied=SUPPLIED)

    for month in (JANUARY, FEBRUARY):
        assert values(branch, month) == SPREAD
        assert supplied(branch, month) == [True, False, True]
    assert values(sim, JANUARY) == [100.0, 50.0, 200.0]
    assert supplied(sim, JANUARY) == [True] * 3


@pytest.mark.parametrize("where", ["simulation", "branch", "clone", "restored"])
def test_a_year_replaces_the_partial_input_spread_from_it(where, tmp_path):
    sim = simulation()
    sim.set_input(NAME, PERIOD, YEAR_SALES, supplied=SUPPLIED)
    target = {
        "simulation": lambda: sim,
        "branch": lambda: sim.get_branch("audit"),
        "clone": sim.clone,
        "restored": lambda: restored(sim, tmp_path),
    }[where]()
    assert values(target, JANUARY) == SPREAD
    assert supplied(target, JANUARY) == [True, False, True]

    target.set_input(NAME, PERIOD, [12.0, 24.0, 36.0])

    assert values(target, MARCH) == [1.0, 2.0, 3.0]
    assert supplied(target, MARCH) == [True] * 3
    if where == "branch":
        assert values(sim, MARCH) == SPREAD
        assert supplied(sim, MARCH) == [True, False, True]


@pytest.mark.parametrize("partial", [True, False])
def test_a_branchs_year_replaces_a_month_its_parent_gave(*, partial: bool):
    """A helper keeps only the inputs stored under the branch itself."""
    sim = simulation()
    mask = SUPPLIED if partial else None
    sim.set_input(NAME, MARCH, [7.0, 0.0, 9.0], supplied=mask)
    parent = values(sim, MARCH)
    branch = sim.get_branch("audit")

    branch.set_input(NAME, PERIOD, [12.0, 24.0, 36.0])

    assert values(branch, MARCH) == [1.0, 2.0, 3.0]
    assert values(sim, MARCH) == parent
    # A month the branch itself gave only some firms for is refused.
    branch.set_input(NAME, MARCH, [7.0, 0.0, 9.0], supplied=SUPPLIED)
    with pytest.raises(ValueError, match="would be lost"):
        branch.set_input(NAME, PERIOD, [12.0, 24.0, 36.0])


def refuse_negative(holder, period, array):
    """Divide a year, refusing a negative total."""
    if np.any(np.asarray(array) < 0):
        message = "negative"
        raise ValueError(message)
    return set_input_divide_by_period(holder, period, array)


def store_january_then_refuse_negative(holder, period, array):
    """Divide a year; for a negative total, store January, then refuse."""
    if np.any(np.asarray(array) < 0):
        holder._set(JANUARY, np.asarray(array, dtype=float) / 12)
        message = "negative"
        raise ValueError(message)
    return set_input_divide_by_period(holder, period, array)


def test_a_year_a_helper_refuses_keeps_the_partial_input_spread_before():
    sim = simulation(refuse_negative)
    sim.set_input(NAME, PERIOD, YEAR_SALES, supplied=SUPPLIED)

    with pytest.raises(ValueError, match="negative"):
        sim.set_input(NAME, PERIOD, [-12.0, 12.0, 12.0])

    for month in (JANUARY, MARCH):
        assert values(sim, month) == SPREAD
        assert supplied(sim, month) == [True, False, True]
    # It is still replaced by a year the helper accepts.
    sim.set_input(NAME, PERIOD, [12.0, 24.0, 36.0])
    assert values(sim, MARCH) == [1.0, 2.0, 3.0]


def test_a_month_a_refusing_helper_stored_keeps_what_it_stored():
    sim = simulation(store_january_then_refuse_negative)
    sim.set_input(NAME, PERIOD, YEAR_SALES, supplied=SUPPLIED)

    with pytest.raises(ValueError, match="negative"):
        sim.set_input(NAME, PERIOD, [-12.0, 12.0, 12.0])

    assert values(sim, JANUARY) == [-1.0, 1.0, 1.0]
    assert values(sim, MARCH) == SPREAD
    assert supplied(sim, MARCH) == [True, False, True]


@pytest.mark.parametrize(("name", "when"), [("corporation_tax", PERIOD), (NAME, MARCH)])
def test_a_table_column_with_every_value_missing_replaces_an_earlier_input(name, when):
    def given() -> Simulation:
        sim = simulation()
        sim.set_input("turnover", PERIOD, [400.0, 100.0, 0.0])
        sim.set_input(name, when, [1.0, 2.0, 3.0])
        return sim

    from_table = given()
    column = f"{name}__{when}"
    from_table.set_inputs_from_table(
        "firm",
        pd.DataFrame({column: [np.nan] * 3}),
        PERIOD,
        missing="not_supplied",
    )
    with_mask = given()
    with_mask.set_input(name, when, [0.0] * 3, supplied=[0, 0, 0])

    expected = [100.0, 25.0, 0.0] if name == "corporation_tax" else [3.0] * 3
    for sim in (from_table, with_mask):
        assert values(sim, when, name) == expected
        assert supplied(sim, when, name) == [False] * 3


def test_a_years_column_with_every_value_missing_keeps_months_given():
    """As any year's input to a monthly variable does (see the helper)."""
    sim = simulation()
    sim.set_input(NAME, PERIOD, [12.0, 24.0, 36.0])

    sim.set_inputs_from_table(
        "firm",
        pd.DataFrame({f"{NAME}__{PERIOD}": [np.nan] * 3}),
        PERIOD,
        missing="not_supplied",
    )

    assert values(sim, MARCH) == [1.0, 2.0, 3.0]
    assert supplied(sim, MARCH) == [True] * 3


@pytest.mark.parametrize(("name", "left"), [("eternal", 0.0), ("eternal_formula", 5.0)])
def test_deleting_a_year_deletes_an_eternal_partial_input(name, left):
    sim = simulation()
    sim.set_input(name, PERIOD, [2_000.0, 0.0, 2_002.0], supplied=SUPPLIED)
    holder = sim.get_holder(name)

    sim.delete_arrays(name, PERIOD)

    assert values(sim, PERIOD, name) == [left] * 3
    assert supplied(sim, PERIOD, name) == [False] * 3
    assert holder.get_partial_input_periods() == []
    assert holder.get_input_mask(PERIOD) is None


def holder_count(sim: Simulation) -> int:
    return sum(len(population._holders) for population in sim.populations.values())


def test_reading_a_simulations_inputs_makes_no_holder():
    sim = simulation()
    sim.set_input(NAME, PERIOD, YEAR_SALES, supplied=SUPPLIED)
    sim.set_input("turnover", PERIOD, [1.0, 2.0, 3.0])
    before = holder_count(sim)

    sim.to_input_dataframe()
    for key in sim.populations:
        sim.to_entity_dataframe(key, PERIOD)
        sim.to_entity_dataframe(key, PERIOD, projected=True)
    for name in sim.tax_benefit_system.variables:
        sim._get_set_input_periods(name)
    branch = sim.get_branch("audit")

    assert holder_count(sim) == before
    assert holder_count(branch) == before


def situation_simulation(c_gives: object) -> Simulation:
    """Firm a gives the year, b gives January, and c gives ``c_gives``."""
    return SimulationBuilder().build_from_entities(
        system(),
        {
            "people": {"ann": {}},
            "firms": {
                "a": {NAME: {str(PERIOD): 1_200.0}},
                "b": {NAME: {str(JANUARY): 50.0}},
                "c": c_gives,
            },
        },
    )


# Set together, the firms' inputs keep no record of c's null, so c would hold
# the default rather than its formula's 3. A null for a year no other firm gives
# is refused too.
@pytest.mark.parametrize("when", [PERIOD, MARCH, PERIOD.offset(1)])
def test_a_null_beside_inputs_for_different_periods_is_refused(when: Period):
    with pytest.raises(SituationParsingError) as caught:
        situation_simulation({NAME: {str(when): None}})

    assert list(caught.value.error) == ["firms"]
    assert list(caught.value.error["firms"]) == ["c"]
    assert list(caught.value.error["firms"]["c"][NAME]) == [str(when)]


def test_a_refused_null_leaves_a_simulation_it_updates_unchanged():
    sim = simulation()
    situation = {
        "people": {"ann": {}},
        "firms": {
            "a": {NAME: {str(PERIOD): 1_200.0}},
            "b": {NAME: {str(JANUARY): 50.0}},
            "c": {NAME: {str(PERIOD): None}},
        },
    }

    with pytest.raises(SituationParsingError):
        SimulationBuilder().build_from_entities(system(), situation, simulation=sim)

    assert sim.get_holder(NAME).get_known_periods() == []


def test_inputs_for_different_periods_without_a_null_are_set():
    sim = situation_simulation({})

    assert values(sim, JANUARY) == [100.0, 50.0, 0.0]


def test_a_null_beside_inputs_for_the_same_period_runs_the_formula():
    sim = SimulationBuilder().build_from_entities(
        system(),
        {
            "people": {"ann": {}},
            "firms": {
                "a": {NAME: {str(PERIOD): 1_200.0}},
                "b": {NAME: {str(PERIOD): 600.0}},
                "c": {NAME: {str(PERIOD): None}},
            },
        },
    )

    assert values(sim, JANUARY) == [100.0, 50.0, 3.0]
