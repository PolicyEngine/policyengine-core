from types import SimpleNamespace

import numpy as np
import pytest

from policyengine_core.entities import build_entity
from policyengine_core.periods import ETERNITY, MONTH, YEAR, period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable

Person = build_entity("person", "persons", "Person", is_person=True)


def _variable(name, unit, **attributes):
    return type(
        name,
        (Variable,),
        dict(
            entity=Person,
            definition_period=unit,
            value_type=int,
            label=name,
            **attributes,
        ),
    )


def _simulation(system, **inputs):
    return SimulationBuilder().build_from_dict(system, {"persons": {"person": inputs}})


@pytest.mark.parametrize(
    ("unit", "live", "expired"),
    [(MONTH, "2024-06", "2024-07"), (YEAR, "2024", "2025")],
)
@pytest.mark.parametrize(("field", "expected"), [("adds", 5), ("subtracts", -5)])
def test_composition_respects_variable_end(unit, live, expired, field, expected):
    system = TaxBenefitSystem([Person])
    system.add_variables(
        _variable("source", unit, default_value=5),
        _variable(
            "total", unit, end="2024-06-15", default_value=-1, **{field: ["source"]}
        ),
    )
    simulation = _simulation(system)
    with simulation.count_calculations() as counts:
        np.testing.assert_array_equal(
            simulation.calculate("total", period(live)), [expected]
        )
        np.testing.assert_array_equal(
            simulation.calculate("total", period(expired)), [-1]
        )
    formula_runs = {
        row["period"]: row["formula_runs"]
        for row in counts.to_dict()["formulas"]
        if row["variable"] == "total"
    }
    assert formula_runs == {live: 1, expired: 0}

    system.auto_carry_over_input_variables = True
    simulation = _simulation(system, total={live: 12})
    np.testing.assert_array_equal(simulation.calculate("total", period(expired)), [12])


@pytest.mark.parametrize(
    ("first", "second"), [("2024-06", "2024-07"), ("2024-07", "2024-06")]
)
def test_ending_eternity_composition_respects_both_request_orders(first, second):
    system = TaxBenefitSystem([Person])
    system.auto_carry_over_input_variables = False
    system.add_variables(
        _variable("source", ETERNITY, default_value=5),
        _variable(
            "total", ETERNITY, end="2024-06-15", default_value=-1, adds=["source"]
        ),
    )
    simulation = _simulation(system)
    expected = {"2024-06": 5, "2024-07": -1, ETERNITY: 5}
    np.testing.assert_array_equal(
        simulation.calculate("total", period(first)), [expected[first]]
    )
    branch = simulation.get_branch("child")
    for request in (second, first, ETERNITY, second):
        for reader in (simulation, branch):
            np.testing.assert_array_equal(
                reader.calculate("total", period(request)), [expected[request]]
            )

    # A valid eternal input still wins over the cached result of each request.
    simulation.set_input("total", period("2024-06"), [12])
    inherited = simulation.get_branch("inherited")
    branch.set_input("total", period("2024-06"), [16])
    for request in (first, second, ETERNITY):
        for reader, value in ((simulation, 12), (inherited, 12), (branch, 16)):
            np.testing.assert_array_equal(
                reader.calculate("total", period(request)), [value]
            )


def test_expired_composed_sampling_weights_fall_back_to_dataset(monkeypatch):
    system = TaxBenefitSystem([Person])
    system.add_variables(
        _variable("source", YEAR, default_value=5),
        _variable("household_weight", YEAR, end="2023-12-31", adds=["source"]),
    )
    simulation = _simulation(system, household_weight={"2022": 12})
    monkeypatch.setattr(
        simulation, "dataset", SimpleNamespace(time_period="2022"), raising=False
    )

    assert str(simulation._subsample_weight_period("2023")) == "2023"
    assert str(simulation._subsample_weight_period("2024")) == "2022"
