"""A small tax-benefit system that recalculates after a reform to a built system.

``TaxBenefitSystem.recalculates_after_reforms`` is true in it. :data:`WAYS` gives a
reform to such a system in each way that there is, once it is built.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import ParameterStep, TaxBenefitSystem
from tests.fixtures.index_parameters import person_variable
from tests.fixtures.small_parameter_system import (
    ONE_PERSON,
    parameters_of,
    small_system_class,
)

if TYPE_CHECKING:
    from pathlib import Path


FILES = {
    "price_index": """
description: An index that current law takes from the run.
metadata:
  index_parameter: true
values:
  2020-01-01: 100
  2021-01-01: 120
  2022-01-01: 130
""",
    "amount": """
description: An amount that grows with the index.
metadata:
  uprating: price_index
values:
  2020-01-01: 1000
""",
    "supplement": """
description: An amount that grows with the first amount from 2023.
metadata:
  uprating:
    index:
      parameter: amount
    grow_from:
      base:
        period: 2020
        first_year: 2023
values:
  2020-01-01: 200
""",
}
MIDDLE_OF_2021 = "2021-07-01"
MONTH_OF_2021 = "2021-07"
ALLOWANCE = person_variable(
    "allowance", lambda person, period, parameters: parameters(period).amount
)


def start_in_april(system: TaxBenefitSystem, paths: list[str] | None) -> None:
    """Move each value's first day from 1 January to 6 April, when a tax year starts."""
    parameters = parameters_of(system)
    for path in list(parameters.children) if paths is None else paths:
        parameter = parameters.get_child(path)
        moved_values = [dated_value.clone() for dated_value in parameter.values_list]
        for dated_value in moved_values:
            dated_value.instant_str = dated_value.instant_str.replace(
                "-01-01", "-04-06"
            )
        parameter.values_list = moved_values


SYSTEM_SETTINGS = {
    "core's own steps": {},
    "a step that runs again": {
        "parameter_steps": (
            ParameterStep(
                "start_in_april",
                start_in_april,
                after="backdate",
                runs_again_after_changes=True,
            ),
        )
    },
    "a first date": {"first_parameter_instant": "2010-01-01"},
}


def recalculating_class(folder: Path, **settings: Any) -> Any:
    """Return a system class that declares the recalculation, with other settings."""
    small_system: Any = small_system_class(folder, FILES)

    class RecalculatingSystem(small_system):
        recalculates_after_reforms = True

        def __init__(self, reform: Any = None) -> None:
            super().__init__(reform=reform)
            self.add_variable(ALLOWANCE)

    for name, value in settings.items():
        setattr(RecalculatingSystem, name, value)
    return RecalculatingSystem


def dated_values(system: TaxBenefitSystem) -> dict[str, list[tuple[str, Any]]]:
    """Return each parameter's dates and values."""
    return {
        parameter.name: [
            (dated_value.instant_str, dated_value.value)
            for dated_value in parameter.values_list
        ]
        for parameter in parameters_of(system).get_descendants()
        if isinstance(parameter, Parameter)
    }


def amount_in(system: TaxBenefitSystem) -> float:
    """Return the amount that grows with the index, in the middle of 2021."""
    return parameters_of(system).amount(MIDDLE_OF_2021)


def apply_in_a_simulation(system: Any, reform: Any) -> Any:
    simulation: Any = Simulation(tax_benefit_system=system, situation=ONE_PERSON)
    simulation.apply_reform(reform)
    return simulation.tax_benefit_system


def apply_to_the_system(system: Any, reform: Any) -> Any:
    system.apply_reform_set(reform)
    return system


def give_a_simulation_both(system: Any, reform: Any) -> Any:
    simulation = Simulation(
        tax_benefit_system=system, reform=reform, situation=ONE_PERSON
    )
    return simulation.tax_benefit_system


def make_a_reform_system(system: Any, reform: Any) -> Any:
    for one_reform in reform if isinstance(reform, tuple) else (reform,):
        reform_class: Any = (
            Reform.from_dict(one_reform) if isinstance(one_reform, dict) else one_reform
        )
        system = reform_class(system)
    return system


WAYS = [
    apply_in_a_simulation,
    apply_to_the_system,
    give_a_simulation_both,
    make_a_reform_system,
]

THE_INDEX = {"price_index": {"2021-01-01": 240}}
THE_INDEX_AGAIN = {"price_index": {"2021-01-01": 360}}
WHAT_NOTHING_FOLLOWS = {"flat": {"2021-01-01": 7}}
AN_INDEXED_VALUE = {
    "flat": {
        "2020-01-01": {
            "value": 50,
            "indexing": {"index": {"parameter": "price_index"}},
        }
    },
}
INDEXED_AS_IN_CURRENT_LAW = {"amount": {"2020-01-01": {"value": 500, "indexing": {}}}}


def with_a_new_top_node(parameters: Any) -> ParameterNode:
    """Return another top node, which has the same members."""
    top_node = ParameterNode("", data={})
    for name, member in parameters.children.items():
        top_node.add_child(name, member)
    return top_node
