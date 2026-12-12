import json

import numpy as np
import pandas as pd
import pytest

from policyengine_core import periods
from policyengine_core.data import Dataset
from policyengine_core.holders import Holder
from policyengine_core.periods import Period
from policyengine_core.populations import GroupPopulation
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from policyengine_core.variables import Variable


def as_period(value: str) -> Period:
    result = periods.period(value)
    assert result is not None
    return result


@pytest.mark.parametrize("existing_component", [False, True])
def test_conflicting_totals_leave_existing_simulation_unchanged(
    tax_benefit_system, existing_component
):
    january = as_period("2022-01")
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {"salary": {"2022-01": 1}}},
            "households": {"old": {"parents": ["A"]}},
        },
    )
    rent = {"2023": 12, "2024": 12, "year:2023:2": 25}
    if existing_component:
        simulation.set_input("rent", january, [10])
        rent.update({"2022-01": 11, "2022": 121})
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    original_inputs = simulation._user_input_keys.copy()
    original_roles = np.array(household.members_role, copy=True)

    with pytest.raises(ValueError, match=r"[Ii]nconsistent.*rent"):
        SimulationBuilder().build_from_dict(
            tax_benefit_system,
            {
                "persons": {"B": {"salary": {"2022-01": 9}}, "A": {}},
                "households": {
                    "new": {
                        "parents": ["A"],
                        "rent": rent,
                    },
                    "second": {"parents": ["B"]},
                },
            },
            simulation,
        )

    assert simulation.persons.ids == ["A"]
    assert household.ids == ["old"]
    assert simulation.persons.count == household.count == 1
    np.testing.assert_array_equal(household.members_entity_id, [0])
    np.testing.assert_array_equal(household.members_role, original_roles)
    np.testing.assert_array_equal(simulation.calculate("salary", january), [1])
    assert simulation._user_input_keys == original_inputs
    if existing_component:
        assert simulation.get_holder("rent").get_input_periods() == [january]
        np.testing.assert_array_equal(simulation.calculate("rent", january), [10])
    else:
        assert household.get_existing_holder("rent") is None


def test_uncovered_rows_use_formula_after_joint_inputs(
    isolated_tax_benefit_system, tmp_path
):
    system = isolated_tax_benefit_system

    def rent_plus_seven(household, period, parameters):
        return household("rent", period) + 7

    class MonthlyFormulaFlow(Variable):
        value_type = float
        entity = system.get_variable("rent").entity
        definition_period = periods.MONTH
        label = "Monthly formula flow"
        formula = rent_plus_seven

    system.add_variable(MonthlyFormulaFlow)
    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {
                    "parents": ["A"],
                    "MonthlyFormulaFlow": {"2022-01": 0, "2022": 11},
                },
                "B": {"parents": ["B"]},
            },
        },
    )

    january = as_period("2022-01")
    february = as_period("2022-02")
    np.testing.assert_array_equal(
        simulation.calculate("MonthlyFormulaFlow", january), [0, 7]
    )
    np.testing.assert_array_equal(
        simulation.calculate("MonthlyFormulaFlow", february), [1, 7]
    )
    simulation.set_input("rent", january, [5, 3])
    np.testing.assert_array_equal(
        simulation.calculate("MonthlyFormulaFlow", january), [0, 10]
    )

    dump_simulation(simulation, tmp_path)
    restored = restore_simulation(tmp_path, system)
    for rebuilt in (simulation.clone(), restored):
        np.testing.assert_array_equal(
            rebuilt.calculate("MonthlyFormulaFlow", january), [0, 10]
        )


def test_input_dict_round_trip_preserves_omitted_rows(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {"parents": ["A"], "rent": {"2022-01": 10, "2022": 120}},
                "B": {"parents": ["B"]},
            },
        },
    )
    exported = json.loads(json.dumps(simulation.to_input_dict()))
    assert exported["rent"]["2022-01"] == [10, None]

    rebuilt = SimulationBuilder().build_from_dict(tax_benefit_system, exported)
    assert rebuilt.to_input_dict() == exported
    np.testing.assert_array_equal(
        rebuilt.calculate("rent", as_period("2022-01")), [10, 0]
    )


def test_input_dataframe_round_trip_preserves_omitted_rows(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {
                    "parents": ["A"],
                    "rent": {"2022-01": 10, "2022-02": 0, "2022": 120},
                },
                "B": {"parents": ["B"]},
            },
        },
    )
    frame = simulation.to_input_dataframe()
    frame["person_id__ETERNITY"] = [0, 1]
    frame["household_id__ETERNITY"] = [0, 1]
    frame["person_household_id__ETERNITY"] = [0, 1]
    frame["person_household_role__ETERNITY"] = ["first_parent", "first_parent"]
    frame = frame.iloc[::-1].reset_index(drop=True)
    january_column = "rent__2022-01"
    february_column = "rent__2022-02"
    assert frame[january_column].isna().tolist() == [True, False]

    rebuilt = Simulation(
        tax_benefit_system=tax_benefit_system,
        dataset=Dataset.from_dataframe(frame, "2022-01"),
    )
    rents = rebuilt.to_input_dict()["rent"]
    assert rents["2022-01"] == [None, 10]
    assert rents["2022-02"] == [None, 0]
    np.testing.assert_array_equal(
        rebuilt.calculate("rent", as_period("2022-01")), [10, 0]
    )
    reexported = rebuilt.to_input_dataframe()
    assert reexported[january_column].iloc[0] is pd.NA
    assert reexported[january_column].iloc[1] == 10
    assert reexported[february_column].iloc[0] is pd.NA
    assert reexported[february_column].iloc[1] == 0
    partial_columns = reexported.attrs["policyengine_partial_input_columns"]
    assert {january_column, february_column}.issubset(partial_columns)

    frame.loc[1, january_column] = np.nan
    with pytest.raises(ValueError, match="input contains NaN values"):
        Simulation(
            tax_benefit_system=tax_benefit_system,
            dataset=Dataset.from_dataframe(frame, "2022-01"),
        )


def test_joint_allocation_stops_at_variable_end(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}},
            "households": {
                "A": {
                    "parents": ["A"],
                    "housing_allowance": {"2016-11": 0, "2016": 110},
                },
            },
        },
    )
    months = as_period("2016").get_subperiods(periods.MONTH)
    holder = simulation.get_holder("housing_allowance")
    assert set(holder.get_input_periods()) == set(months[:-1])
    assert (
        sum(np.asarray(holder.get_array(month)).item() for month in months[:-1]) == 110
    )
    assert np.asarray(simulation.calculate("housing_allowance", months[-1])).item() == 0


def test_existing_holder_subclass_keeps_declared_windows(tax_benefit_system):
    class RecordingHolder(Holder):
        def __init__(self, variable, population):
            super().__init__(variable, population)
            self.windows = []

        def set_input(
            self, period, array, branch_name="default", *, _written_periods=None
        ):
            self.windows.append(period)
            super().set_input(
                period, array, branch_name, _written_periods=_written_periods
            )

    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, {"persons": {"A": {}}}
    )
    rent = tax_benefit_system.get_variable("rent")
    household = simulation.populations["household"]
    holder = RecordingHolder(rent, household)
    household._holders[rent.name] = holder

    SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}},
            "households": {"A": {"parents": ["A"], "rent": {"2022-01": 1, "2022": 12}}},
        },
        simulation,
    )

    assert holder.windows == [as_period("2022-01"), as_period("2022")]
