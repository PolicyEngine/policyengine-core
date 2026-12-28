"""A country with a marked price index, and simulations of two people in it.

Shared by the tests of what current law takes from a run that changes an index
(``index_parameter: true`` in a parameter's metadata).
"""

from __future__ import annotations

from typing import Any

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.country_template.entities import Person
from policyengine_core.parameters import CalculationInputs, Parameter, ParameterNode
from policyengine_core.periods import MONTH
from policyengine_core.variables import Variable

PERIOD = "2022-01"
INCOME_TAX_RATE = "taxes.income_tax_rate"
CURRENT_LAW_RATE = 0.15
PRICE_INDEX = "economy.price_index"
EARNINGS_INDEX = "economy.earnings_index"
DOUBLED_INDEX = "economy.doubled_index"
INDEXED_AMOUNT = "benefits.indexed_amount"
SALARIES = [1000.0, 3000.0]
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: SALARIES[0]}},
        "b": {"salary": {PERIOD: SALARIES[1]}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


def person_variable(name, formula):
    """Return a monthly variable of a person, calculated by ``formula``."""
    return type(
        name,
        (Variable,),
        {
            "value_type": float,
            "entity": Person,
            "definition_period": MONTH,
            "label": name,
            "formula": formula,
        },
    )


def double_the_price_index(inputs: CalculationInputs) -> dict[str, float]:
    return {entry.date: entry.value * 2 for entry in inputs.input_values(PRICE_INDEX)}


class SystemWithIndex(CountryTaxBenefitSystem):
    """The country template with a marked price index and what follows it.

    An amount grows with the index, and another index is calculated from it. The
    earnings index isn't marked.
    """

    def load_parameters(self, path_to_yaml_dir):
        super().load_parameters(path_to_yaml_dir)
        assert self.parameters is not None
        economy = ParameterNode("economy", data={})
        self.parameters.add_child("economy", economy)
        price_index = {
            "values": {"2020-01-01": 100, "2021-01-01": 110, "2022-01-01": 121},
            "metadata": {"index_parameter": True},
        }
        earnings_index = {"values": {"2020-01-01": 100, "2021-01-01": 104}}
        calculation = {
            "function": f"{__name__}:{double_the_price_index.__name__}",
            "inputs": [PRICE_INDEX],
        }
        doubled_index = {
            "values": {"2020-01-01": None},
            "metadata": {"calculated": calculation},
        }
        for path, data in {
            PRICE_INDEX: price_index,
            EARNINGS_INDEX: earnings_index,
            DOUBLED_INDEX: doubled_index,
        }.items():
            economy.add_child(
                path.removeprefix("economy."), Parameter(path, data, file_path=__file__)
            )
        benefits: Any = self.parameters.children["benefits"]
        benefits.add_child(
            "indexed_amount",
            Parameter(
                INDEXED_AMOUNT,
                {
                    "values": {"2020-01-01": 1000},
                    "metadata": {"uprating": PRICE_INDEX},
                },
            ),
        )


def index_simulation_class(formulas=None) -> Any:
    """Return a simulation class whose current law is the template with an index."""

    class SystemWithFormulas(SystemWithIndex):
        def __init__(self, reform=None):
            super().__init__(reform=reform)
            for name, formula in (formulas or {}).items():
                self.add_variable(person_variable(name, formula))

    class IndexSimulation(Simulation):
        default_tax_benefit_system = SystemWithFormulas
        default_tax_benefit_system_instance = SystemWithFormulas()

    return IndexSimulation


def index_values(parameters):
    """Return the price index, what follows it, and the income tax rate."""
    return (
        parameters.economy.price_index,
        parameters.economy.doubled_index,
        parameters.benefits.indexed_amount,
        parameters.taxes.income_tax_rate,
    )


def values_with_index(price_index, rate=CURRENT_LAW_RATE):
    """Return what ``index_values`` gives where the price index has this value."""
    return (
        price_index,
        pytest.approx(price_index * 2),
        pytest.approx(1000 * price_index / 100),
        rate,
    )
