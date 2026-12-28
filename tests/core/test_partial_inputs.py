"""Partial inputs: a variable supplied for some records only.

Its formula calculates the others
(``policyengine_core.holders.partial_inputs``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools import simulation_dumper
from tests.fixtures.firms import (
    PERIOD,
    YEAR_KEY,
    FirmSystem,
    firm_simulation,
    firms,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import ArrayLike

    from policyengine_core.periods import Period
    from policyengine_core.simulations import Simulation

NEXT_YEAR = PERIOD.offset(1)

SITUATION = {
    "people": {"ann": {}},
    "firms": {
        "acme": {"turnover": {YEAR_KEY: 1_000.0}, "costs": {YEAR_KEY: 600.0}},
        "bolt": {"turnover": {YEAR_KEY: 200.0}, "costs": {YEAR_KEY: 100.0}},
        "cube": {"turnover": {YEAR_KEY: 400.0}},
    },
}


def simulation() -> Simulation:
    return firm_simulation(SITUATION)


def values(sim: Simulation, name: str, when: Period = PERIOD) -> list:
    return np.asarray(sim.calculate(name, when)).tolist()


def employees(sim: Simulation, when: Period = PERIOD) -> list:
    return values(sim, "employees", when)


def test_missing_values_leave_records_to_the_formula():
    sim = simulation()

    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])

    assert employees(sim) == [10, 7, 4]


def test_a_supplied_mask_marks_the_records_that_supply_the_value():
    sim = simulation()

    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[False, True, False])

    assert employees(sim) == [10, 7, 4]


def test_a_variable_without_a_formula_refuses_missing_values():
    sim = simulation()

    with pytest.raises(ValueError, match="NaN"):
        sim.set_input("turnover", PERIOD, [np.nan, 1.0, 2.0])


def test_a_mask_without_a_formula_gives_the_default_and_marks_the_records():
    sim = simulation()

    sim.set_input("turnover", PERIOD, [np.nan, 1.0, 2.0], supplied=[0, 1, 1])

    assert values(sim, "turnover") == [0.0, 1.0, 2.0]
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [False, True, True]
    # Only the mask is new: the results are those of the values stored.
    full = simulation()
    full.set_input("turnover", PERIOD, [0.0, 1.0, 2.0])
    assert values(sim, "corporation_tax") == values(full, "corporation_tax")
    sim.set_input("turnover", PERIOD, [5.0, 1.0, 2.0])
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [True] * 3


def test_supplied_reports_inputs_partial_inputs_and_calculated_values():
    sim = simulation()
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])
    sim.calculate("corporation_tax", PERIOD)

    assert firms(sim).supplied("employees", PERIOD).tolist() == [False, True, False]
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [True] * 3
    assert firms(sim).supplied("corporation_tax", PERIOD).tolist() == [False] * 3
    assert firms(sim).supplied("employees", NEXT_YEAR).tolist() == [False] * 3


def test_a_full_input_replaces_a_partial_one_and_deleting_forgets_it():
    sim = simulation()
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])

    sim.set_input("employees", PERIOD, [1, 2, 3])
    assert employees(sim) == [1, 2, 3]

    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])
    sim.delete_arrays("employees", PERIOD)
    assert employees(sim) == [10, 2, 4]


def test_another_period_runs_the_formula_for_every_record():
    sim = simulation()
    sim.set_input("turnover", NEXT_YEAR, [100.0, 200.0, 300.0])
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])

    assert employees(sim, NEXT_YEAR) == [1, 2, 3]


def test_a_partial_input_survives_dropping_calculated_values():
    sim = simulation()
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])
    employees(sim)

    sim.drop_computed_arrays()
    sim.set_input("turnover", PERIOD, [2_000.0, 200.0, 400.0])

    assert employees(sim) == [20, 7, 4]


def test_clones_and_branches_keep_the_partial_input_apart():
    sim = simulation()
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])

    assert employees(sim.clone()) == [10, 7, 4]
    branch = sim.get_branch("more_staff")
    assert employees(branch) == [10, 7, 4]
    branch.set_input("employees", PERIOD, [0, 0, 9], supplied=[0, 0, 1])
    assert employees(branch) == [10, 2, 9]
    assert employees(sim) == [10, 7, 4]


def test_clones_and_branches_keep_a_plain_input_mask():
    sim = simulation()
    sim.set_input("turnover", PERIOD, [np.nan, 1.0, 2.0], supplied=[0, 1, 1])

    assert firms(sim.clone()).supplied("turnover", PERIOD).tolist() == [
        False,
        True,
        True,
    ]
    branch = sim.get_branch("audit")
    assert firms(branch).supplied("turnover", PERIOD).tolist() == [False, True, True]
    branch.set_input("turnover", PERIOD, [3.0, 1.0, 2.0])
    assert firms(branch).supplied("turnover", PERIOD).tolist() == [True] * 3
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [False, True, True]


def test_a_supplied_value_stands_where_defined_for_is_false():
    sim = simulation()
    sim.set_input("is_company", PERIOD, [True, False, False])

    sim.set_input("company_tax", PERIOD, [0, 5.0, 0], supplied=[0, 1, 0])

    # bolt is not a company, so the formula gives it nothing, but bolt
    # supplied 5; cube is not a company and supplied nothing.
    assert values(sim, "company_tax", PERIOD) == [100.0, 5.0, 0.0]


def test_a_situation_gives_null_to_records_the_formula_calculates():
    situation = {
        "people": {"ann": {}},
        "firms": {
            "acme": {"turnover": {YEAR_KEY: 1_000.0}, "employees": {YEAR_KEY: None}},
            "bolt": {"turnover": {YEAR_KEY: 200.0}, "employees": {YEAR_KEY: 7}},
            "cube": {"turnover": {YEAR_KEY: 400.0}},
        },
    }

    sim = firm_simulation(situation)

    # cube leaves employees out and takes the default, as before.
    assert employees(sim) == [10, 7, 0]
    assert firms(sim).supplied("employees", PERIOD).tolist() == [False, True, True]


def test_a_situation_null_without_a_formula_keeps_the_default():
    situation = {
        "people": {"ann": {}},
        "firms": {
            "acme": {"turnover": {YEAR_KEY: None}},
            "bolt": {"turnover": {YEAR_KEY: 200.0}},
        },
    }

    sim = firm_simulation(situation)

    assert values(sim, "turnover", PERIOD) == [0.0, 200.0]


def test_a_situation_with_only_null_runs_the_formula_for_all():
    situation = {
        "people": {"ann": {}},
        "firms": {"acme": {"turnover": {YEAR_KEY: 300.0}, "employees": None}},
    }
    builder = SimulationBuilder()
    builder.set_default_period(YEAR_KEY)

    sim = builder.build_from_entities(FirmSystem(), situation)

    assert employees(sim) == [3]


def test_dump_and_restore_keep_a_partial_input(tmp_path: Path):
    sim = simulation()
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])
    directory = tmp_path / "dump"

    simulation_dumper.dump_simulation(sim, str(directory))
    restored = simulation_dumper.restore_simulation(str(directory), FirmSystem())
    restored.set_input("turnover", PERIOD, [2_000.0, 200.0, 400.0])

    assert employees(restored) == [20, 7, 4]


HOUSEHOLDS = {"one": {"members": ["ann"]}, "two": {"members": ["bob"]}}


def household_simulation(incomes: dict) -> Simulation:
    """Two households, each giving ``household_income`` (which has a formula)."""
    return firm_simulation(
        {
            "people": {
                "ann": {"salary": {YEAR_KEY: 100.0}},
                "bob": {"salary": {YEAR_KEY: 50.0}},
            },
            "households": {
                name: {**HOUSEHOLDS[name], "household_income": income}
                for name, income in incomes.items()
            },
        }
    )


def test_a_household_null_beside_a_value_stays_a_stored_input():
    # Country packages find inputs with ``get_known_periods`` and
    # ``get_array`` (to move ``employment_income``, say): an input kept
    # anywhere else is lost there, with the values it was given.
    sim = household_simulation({"one": {YEAR_KEY: 500.0}, "two": {YEAR_KEY: None}})
    holder = sim.get_holder("household_income")

    assert holder.get_known_periods() == [PERIOD]
    assert np.asarray(holder.get_array(PERIOD)).tolist() == [500.0, 0.0]
    assert "household_income" in sim.input_variables
    assert values(sim, "household_income") == [500.0, 0.0]


def test_an_axis_varies_a_household_value_given_as_null():
    sim = firm_simulation(
        {
            "people": {"ann": {}, "bob": {}},
            "households": {
                "one": {"members": ["ann"], "household_income": {YEAR_KEY: None}},
                "two": {"members": ["bob"], "household_income": {YEAR_KEY: 7.0}},
            },
            "axes": [
                [
                    {
                        "name": "household_income",
                        "count": 3,
                        "min": 10,
                        "max": 30,
                        "period": YEAR_KEY,
                    }
                ]
            ],
        }
    )

    assert values(sim, "household_income") == [10.0, 7.0, 20.0, 7.0, 30.0, 7.0]


def test_a_missing_household_value_is_refused_and_changes_nothing():
    sim = household_simulation({"one": {YEAR_KEY: 500.0}, "two": {YEAR_KEY: 9.0}})

    with pytest.raises(ValueError, match="NaN"):
        sim.set_input("household_income", PERIOD, [np.nan, 1.0])
    with pytest.raises(ValueError, match="root entity"):
        sim.set_input("household_income", PERIOD, [1.0, 1.0], supplied=[0, 1])
    with pytest.raises(ValueError, match="root entity"):
        sim.get_holder("household_income").set_input(
            PERIOD, [1.0, 1.0], supplied=[0, 1]
        )
    with pytest.raises(ValueError, match="root entity"):
        sim.get_holder("household_income").mark_supplied(PERIOD, [0, 1])

    table = pd.DataFrame({"household_income": [np.nan, 1.0]})
    with pytest.raises(ValueError, match="missing values in household_income"):
        sim.set_inputs_from_table("household", table, PERIOD)
    with pytest.raises(ValueError, match="root entity"):
        sim.set_inputs_from_table("household", table, PERIOD, missing="not_supplied")

    assert values(sim, "household_income") == [500.0, 9.0]


def test_a_refused_input_keeps_the_partial_input_before_it():
    sim = simulation()
    sim.set_input("employees", PERIOD, [0, 7, 0], supplied=[0, 1, 0])

    with pytest.raises(ValueError, match="value"):
        sim.set_input("employees", PERIOD, [1, 2])

    assert employees(sim) == [10, 7, 4]


def test_a_value_and_a_null_for_the_same_year_supply_the_value():
    sim = firm_simulation(
        {
            "people": {"ann": {}},
            "firms": {
                "acme": {"employees": {YEAR_KEY: None, f"year:{YEAR_KEY}": 5}},
                "bolt": {"employees": {YEAR_KEY: 7, f"year:{YEAR_KEY}": None}},
                "cube": {
                    "turnover": {YEAR_KEY: 400.0},
                    "employees": {YEAR_KEY: None},
                },
            },
        }
    )

    assert employees(sim) == [5, 7, 4]


def test_every_value_missing_is_still_an_error():
    sim = simulation()

    with pytest.raises(ValueError, match="NaN"):
        sim.set_input("employees", PERIOD, [np.nan, np.nan, np.nan])


def test_null_for_a_plain_input_keeps_the_default_and_marks_the_firm():
    situation = {
        "people": {"ann": {}},
        "firms": {
            "acme": {"turnover": {YEAR_KEY: 1_000.0}},
            "bolt": {"turnover": {YEAR_KEY: None}},
            "cube": {},
        },
    }
    sim = firm_simulation(situation)

    assert values(sim, "turnover") == [1_000.0, 0.0, 0.0]
    # Only null marks a firm: one that leaves the variable out supplies the
    # default, as before.
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [True, False, True]


def test_dump_and_restore_keep_a_plain_input_mask(tmp_path: Path):
    sim = simulation()
    sim.set_input("turnover", PERIOD, [np.nan, 1.0, 2.0], supplied=[0, 1, 1])
    directory = tmp_path / "dump"

    simulation_dumper.dump_simulation(sim, str(directory))
    restored = simulation_dumper.restore_simulation(str(directory), FirmSystem())

    assert values(restored, "turnover") == [0.0, 1.0, 2.0]
    assert firms(restored).supplied("turnover", PERIOD).tolist() == [False, True, True]


def test_marks_reach_a_holder_whose_set_input_a_package_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # Like a country package that wraps Holder.set_input in a function
    # written before ``supplied`` existed.
    from policyengine_core.holders import Holder

    core_set_input = Holder.set_input
    seen = []

    def wrapped(
        holder: Holder,
        period: Period,
        array: ArrayLike,
        branch_name: str = "default",
    ) -> None:
        seen.append(holder.variable.name)
        core_set_input(holder, period, array, branch_name)

    monkeypatch.setattr(Holder, "set_input", wrapped)
    situation = {
        "people": {"ann": {}},
        "firms": {
            "acme": {"turnover": {YEAR_KEY: None}, "employees": {YEAR_KEY: None}},
            "bolt": {"turnover": {YEAR_KEY: 200.0}, "employees": {YEAR_KEY: 7}},
            "cube": {"turnover": {YEAR_KEY: 400.0}, "employees": {YEAR_KEY: 3}},
        },
    }

    sim = firm_simulation(situation)
    sim.set_input("costs", PERIOD, [np.nan, 1.0, 2.0], supplied=[0, 1, 1])

    assert {"turnover", "employees", "costs"} <= set(seen)
    assert employees(sim) == [0, 7, 3]
    assert firms(sim).supplied("employees", PERIOD).tolist() == [False, True, True]
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [False, True, True]
    assert firms(sim).supplied("costs", PERIOD).tolist() == [False, True, True]
    directory = tmp_path / "dump"
    simulation_dumper.dump_simulation(sim, str(directory))
    restored = simulation_dumper.restore_simulation(str(directory), FirmSystem())
    assert firms(restored).supplied("employees", PERIOD).tolist() == [
        False,
        True,
        True,
    ]
