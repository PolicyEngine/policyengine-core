import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.holders import Holder
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from policyengine_core.variables import Variable


def test_conflicting_totals_leave_existing_simulation_unchanged(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {"salary": {"2022-01": 1}}},
            "households": {"old": {"parents": ["A"]}},
        },
    )
    original_inputs = simulation._user_input_keys.copy()
    original_roles = simulation.household.members_role.copy()

    with pytest.raises(ValueError, match="[Ii]nconsistent.*rent"):
        SimulationBuilder().build_from_dict(
            tax_benefit_system,
            {
                "persons": {"B": {"salary": {"2022-01": 9}}, "A": {}},
                "households": {
                    "new": {
                        "parents": ["A"],
                        "rent": {"2022": 12, "2023": 12, "year:2022:2": 25},
                    },
                    "second": {"parents": ["B"]},
                },
            },
            simulation,
        )

    assert simulation.persons.ids == ["A"]
    assert simulation.household.ids == ["old"]
    assert simulation.persons.count == simulation.household.count == 1
    np.testing.assert_array_equal(simulation.household.members_entity_id, [0])
    np.testing.assert_array_equal(simulation.household.members_role, original_roles)
    np.testing.assert_array_equal(simulation.calculate("salary", "2022-01"), [1])
    assert simulation._user_input_keys == original_inputs
    assert "rent" not in simulation.household._holders


def test_uncovered_rows_use_formula_after_joint_inputs(
    isolated_tax_benefit_system, tmp_path
):
    system = isolated_tax_benefit_system

    class monthly_formula_flow(Variable):
        value_type = float
        entity = system.get_variable("rent").entity
        definition_period = periods.MONTH
        label = "Monthly formula flow"

        def formula(household, period, parameters):
            return household("rent", period) + 7

    system.add_variable(monthly_formula_flow)
    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "persons": {"A": {}, "B": {}},
            "households": {
                "A": {
                    "parents": ["A"],
                    "monthly_formula_flow": {"2022-01": 0, "2022": 11},
                },
                "B": {"parents": ["B"]},
            },
        },
    )

    np.testing.assert_array_equal(
        simulation.calculate("monthly_formula_flow", "2022-01"), [0, 7]
    )
    np.testing.assert_array_equal(
        simulation.calculate("monthly_formula_flow", "2022-02"), [1, 7]
    )
    simulation.set_input("rent", "2022-01", [5, 3])
    np.testing.assert_array_equal(
        simulation.calculate("monthly_formula_flow", "2022-01"), [0, 10]
    )

    dump_simulation(simulation, tmp_path)
    restored = restore_simulation(tmp_path, system)
    for rebuilt in (simulation.clone(), restored):
        np.testing.assert_array_equal(
            rebuilt.calculate("monthly_formula_flow", "2022-01"), [0, 10]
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
    months = periods.period("2016").get_subperiods(periods.MONTH)
    holder = simulation.get_holder("housing_allowance")
    assert set(holder.get_input_periods()) == set(months[:-1])
    assert sum(holder.get_array(month).item() for month in months[:-1]) == 110
    assert simulation.calculate("housing_allowance", "2016-12").item() == 0


def test_existing_holder_subclass_keeps_declared_windows(tax_benefit_system):
    class RecordingHolder(Holder):
        def __init__(self, variable, population):
            super().__init__(variable, population)
            self.windows = []

        def set_input(self, period, array, branch_name="default"):
            self.windows.append(period)
            return super().set_input(period, array, branch_name)

    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, {"persons": {"A": {}}}
    )
    rent = tax_benefit_system.get_variable("rent")
    holder = RecordingHolder(rent, simulation.household)
    simulation.household._holders[rent.name] = holder

    SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"A": {}},
            "households": {"A": {"parents": ["A"], "rent": {"2022-01": 1, "2022": 12}}},
        },
        simulation,
    )

    assert holder.windows == [periods.period("2022-01"), periods.period("2022")]
