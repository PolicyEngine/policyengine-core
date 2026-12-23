"""A small system of people in households, and firms of their own.

For the root entity tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.enums import Enum
from policyengine_core.model_api import ETERNITY, YEAR, Reform, Variable
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import Period, period
from policyengine_core.simulations import Microsimulation, Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

if TYPE_CHECKING:
    from policyengine_core.populations import Population

YEAR_KEY = "2024"
_period = period(YEAR_KEY)
assert _period is not None
PERIOD: Period = _period

Person = build_entity(key="person", plural="people", label="Person", is_person=True)
Household = build_entity(
    key="household",
    plural="households",
    label="Household",
    roles=[{"key": "member", "plural": "members", "label": "Member"}],
)
Firm = build_entity(key="firm", plural="firms", label="Firm", is_root=True)


def variable(name: str, entity: Any, **attributes: Any) -> type[Variable]:
    """Return a variable class named ``name`` (a variable's name is its class's)."""
    attributes.setdefault("value_type", float)
    attributes.setdefault("definition_period", YEAR)
    attributes.setdefault("label", name)
    return type(name, (Variable,), {"entity": entity, **attributes})


class Sector(Enum):
    SERVICES = "Services"
    MANUFACTURING = "Manufacturing"


def staff_from_turnover(firm: Population, period: Period) -> np.ndarray:
    """Return one employee per 100 of turnover."""
    return (np.asarray(firm("turnover", period)) // 100).astype(int)


def quarter_of_profit(firm: Population, period: Period) -> np.ndarray:
    """Return a quarter of each firm's profit."""
    return np.asarray(firm("profit", period)) * 0.25


def eighth_of_profit(firm: Population, period: Period) -> np.ndarray:
    """Return an eighth of each firm's profit."""
    return np.asarray(firm("profit", period)) * 0.125


VARIABLES = (
    variable("salary", Person),
    variable("household_income", Household, adds=["salary"]),
    variable("household_weight", Household, default_value=1.0),
    variable("firm_id", Firm, value_type=int, definition_period=ETERNITY),
    variable("firm_weight", Firm, default_value=1.0),
    variable("turnover", Firm),
    variable("costs", Firm),
    variable("profit", Firm, adds=["turnover"], subtracts=["costs"]),
    variable("corporation_tax", Firm, formula=quarter_of_profit),
    variable("is_company", Firm, value_type=bool),
    variable("company_tax", Firm, formula=quarter_of_profit, defined_for="is_company"),
    variable(
        "sector",
        Firm,
        value_type=Enum,
        possible_values=Sector,
        default_value=Sector.SERVICES,
    ),
    variable("employees", Firm, value_type=int, formula=staff_from_turnover),
)


class FirmSystem(TaxBenefitSystem):
    """People in households, and firms of their own."""

    def __init__(self, reform: Any = None) -> None:
        """Build the system, with ``reform`` applied if given."""
        super().__init__(entities=[Person, Household, Firm])
        # An empty tree, so the system can be cloned.
        self.parameters = ParameterNode("", data={})
        for variable_class in VARIABLES:
            self.add_variable(variable_class)
        if reform is not None:
            self.apply_reform_set(reform)


class HalveCorporationTax(Reform):
    """Halve corporation tax."""

    def apply(self) -> None:
        """Tax an eighth of profit instead of a quarter."""
        self.update_variable(
            variable("corporation_tax", Firm, formula=eighth_of_profit)
        )


# ``Simulation`` and ``apply_reform`` take a ``Reform`` class (the annotations
# name an instance).
REFORM = cast("Any", HalveCorporationTax)


class FirmSimulation(Simulation):
    default_tax_benefit_system = FirmSystem
    default_tax_benefit_system_instance = FirmSystem()
    default_calculation_period = YEAR_KEY
    default_input_period = YEAR_KEY


class FirmMicrosimulation(Microsimulation):
    default_tax_benefit_system = FirmSystem
    default_tax_benefit_system_instance = FirmSystem()
    default_calculation_period = YEAR_KEY
    default_input_period = YEAR_KEY


SITUATION = {
    "people": {
        "ann": {"salary": {YEAR_KEY: 100.0}},
        "bob": {"salary": {YEAR_KEY: 50.0}},
    },
    "households": {"home": {"members": ["ann", "bob"]}},
    "firms": {
        "acme": {"turnover": {YEAR_KEY: 1_000.0}, "costs": {YEAR_KEY: 600.0}},
        "bolt": {"turnover": {YEAR_KEY: 200.0}, "costs": {YEAR_KEY: 100.0}},
        "cube": {"turnover": {YEAR_KEY: 0.0}},
    },
}


def firms(simulation: Simulation) -> Population:
    """Return ``simulation``'s firm population."""
    return simulation.populations["firm"]


def read(owner: object, name: str) -> object:
    """Return the attribute ``name`` of ``owner``, such as a projection."""
    return getattr(owner, name)


def firm_simulation(situation=SITUATION, system=None, simulation_class=FirmSimulation):
    return simulation_class(
        tax_benefit_system=system or FirmSystem(), situation=situation
    )


def firm_dataset(data, data_format=Dataset.ARRAYS):
    """Return a dataset whose ``load`` returns ``data``."""
    return type(
        "FirmDataset",
        (Dataset,),
        {
            "name": "firm_dataset",
            "label": "Firm dataset",
            "data_format": data_format,
            "file_path": "firm_dataset",
            "time_period": YEAR_KEY,
            "load": lambda self: data,
        },
    )()


def as_dataset_argument(dataset: Dataset) -> Any:
    """Return ``dataset`` for ``Simulation(dataset=...)``.

    It takes an instance, though its annotation names only a name or a class.
    """
    return dataset


DATASET_ARRAYS = {
    "person_id": np.array([0, 1, 2]),
    "household_id": np.array([10, 11]),
    "person_household_id": np.array([10, 10, 11]),
    "person_household_role": np.array(["member", "member", "member"]),
    "salary": np.array([100.0, 50.0, 30.0]),
    "firm_id": np.array([7, 8]),
    "turnover": np.array([1_000.0, 200.0]),
    "firm_weight": np.array([3.0, 5.0]),
}
