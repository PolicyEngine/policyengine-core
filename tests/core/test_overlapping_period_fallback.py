import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.experimental import MemoryConfig
from policyengine_core.parameters import Parameter
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from policyengine_core.variables import Variable
from policyengine_core.warnings import MemoryConfigWarning


def _monthly_formula_flow(system, name, formula):
    system.add_variable(
        type(
            name,
            (Variable,),
            {
                "value_type": float,
                "entity": system.get_variable("rent").entity,
                "definition_period": periods.MONTH,
                "label": name,
                "formula": formula,
            },
        )
    )


def _household_inputs(variable, first, second=None):
    return {
        "persons": {"A": {}, "B": {}},
        "households": {
            "A": {"parents": ["A"], variable: first},
            "B": {"parents": ["B"], **({variable: second} if second else {})},
        },
    }


def test_input_written_during_partial_formula_wins(
    isolated_tax_benefit_system, monkeypatch
):
    def formula(household, period):
        household.simulation.set_input("writes_flow", period, [12, 34])
        return np.array([9, 9])

    system = isolated_tax_benefit_system
    _monthly_formula_flow(system, "writes_flow", formula)
    simulation = SimulationBuilder().build_from_entities(
        system, _household_inputs("writes_flow", {"2022-01": 0, "2022": 11})
    )
    cache_result = Simulation._cache_result

    def positional_cache(simulation, holder, array, period, input_state):
        return cache_result(simulation, holder, array, period, input_state)

    monkeypatch.setattr(Simulation, "_cache_result", positional_cache)
    january = periods.period("2022-01")
    assert january is not None
    for _ in range(2):
        np.testing.assert_array_equal(
            simulation.calculate("writes_flow", january), [12, 34]
        )


@pytest.mark.parametrize("storage", ["memory", "disk", "clone", "restore", "branch"])
def test_spiral_cleanup_preserves_partial_inputs(
    isolated_tax_benefit_system, tmp_path, storage
):
    def formula(household, period):
        return household("spiral_flow", period.last_month) + 7

    system = isolated_tax_benefit_system
    _monthly_formula_flow(system, "spiral_flow", formula)
    builder = SimulationBuilder()
    simulation = builder.build_default_simulation(system, count=2)
    if storage == "disk":
        with pytest.warns(MemoryConfigWarning):
            simulation.memory_config = MemoryConfig(max_memory_occupation=0)
    simulation = builder.build_from_entities(
        system,
        _household_inputs("spiral_flow", {"2022-01": 0, "2022": 11}),
        simulation,
    )
    if storage == "clone":
        simulation = simulation.clone()
    elif storage == "restore":
        dump_simulation(simulation, tmp_path)
        simulation = restore_simulation(tmp_path, system)
    elif storage == "branch":
        simulation = simulation.get_branch("variant")
    simulation.max_spiral_loops = 1

    month = periods.period("2022-01")
    assert month is not None
    holder = simulation.get_holder("spiral_flow")
    for _ in range(2):
        np.testing.assert_array_equal(
            simulation.calculate("spiral_flow", month), [0, 7]
        )
        assert month in holder.get_input_periods(simulation.branch_name)
        supplied = holder.get_array(month, simulation.branch_name)
        assert isinstance(supplied, np.ma.MaskedArray)
        assert supplied.tolist() == [0, None]
        assert holder.get_array(month.last_month, simulation.branch_name) is None


@pytest.mark.parametrize(
    ("uprate", "reverse"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["carry", "uprate", "carry-reversed", "uprate-reversed"],
)
def test_each_omitted_row_uses_its_latest_supplied_input(
    isolated_tax_benefit_system, uprate, reverse
):
    system = isolated_tax_benefit_system
    system.auto_carry_over_input_variables = not uprate
    if uprate:
        system.parameters.add_child(
            "overlap_index",
            Parameter(
                "overlap_index",
                data={"values": {"2022-02-01": 1, "2022-03-01": 2, "2022-04-01": 4}},
            ),
        )
        system.get_variable("rent").uprating = "overlap_index"
    inputs = [("2022-03", 0), ("2022", 11)]
    if reverse:
        inputs.reverse()
    simulation = SimulationBuilder().build_from_entities(
        system,
        _household_inputs("rent", dict(inputs), {"2022-02": 5}),
    )

    year = periods.period("2022")
    assert year is not None
    holder = simulation.get_holder("rent")
    stored_a = []
    for month in year.get_subperiods(periods.MONTH):
        values = holder.get_array(month, simulation.branch_name)
        assert isinstance(values, np.ndarray)
        stored_a.append(values[0])
        february = month.start.month == 2
        np.testing.assert_array_equal(np.ma.getmaskarray(values), [False, not february])
        if february:
            assert values[1] == 5
    np.testing.assert_array_equal(stored_a, [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])

    march = periods.period("2022-03")
    april = periods.period("2022-04")
    assert march is not None
    assert april is not None
    np.testing.assert_array_equal(
        simulation.calculate("rent", march), [0, 10] if uprate else [0, 5]
    )
    np.testing.assert_array_equal(
        simulation.calculate("rent", april), [1, 20] if uprate else [1, 5]
    )
