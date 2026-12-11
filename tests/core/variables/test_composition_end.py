from types import SimpleNamespace

import pytest

from policyengine_core.entities import build_entity
from policyengine_core.periods import MONTH, YEAR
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
    "unit,live,expired", [(MONTH, "2024-06", "2024-07"), (YEAR, "2024", "2025")]
)
@pytest.mark.parametrize("field,expected", [("adds", 5), ("subtracts", -5)])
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
        assert simulation.calculate("total", live).item() == expected
        assert simulation.calculate("total", expired).item() == -1
    formula_runs = {
        row["period"]: row["formula_runs"]
        for row in counts.to_dict()["formulas"]
        if row["variable"] == "total"
    }
    assert formula_runs == {live: 1, expired: 0}

    system.auto_carry_over_input_variables = True
    simulation = _simulation(system, total={live: 12})
    assert simulation.calculate("total", expired).item() == 12


def test_expired_composed_sampling_weights_fall_back_to_dataset():
    system = TaxBenefitSystem([Person])
    system.add_variables(
        _variable("source", YEAR, default_value=5),
        _variable("household_weight", YEAR, end="2023-12-31", adds=["source"]),
    )
    simulation = _simulation(system, household_weight={"2022": 12})
    simulation.dataset = SimpleNamespace(time_period="2022")

    assert str(simulation._subsample_weight_period("2023")) == "2023"
    assert str(simulation._subsample_weight_period("2024")) == "2022"
