"""Firms added to core's country template, as a country package would.

Core's template has people and households. This fixture adds what a country
adds to model firms: a root entity, an uprating index parameter, an uprated
input, an input given for later years (``variable__period`` columns), and a
formula. It needs no change to core.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.entities import build_entity
from policyengine_core.enums import Enum
from policyengine_core.model_api import YEAR, Variable
from policyengine_core.parameters import ParameterNode

if TYPE_CHECKING:
    from policyengine_core.periods import Period
    from policyengine_core.populations import Population

Firm = build_entity(key="firm", plural="firms", label="Firm", is_root=True)

# The index that firm sales grow with, as a level: an input for one year
# grows to another by the ratio of their levels.
FIRM_PARAMETERS = {
    "sales_index": {
        "description": "Index of firm sales.",
        "values": {
            "2022-01-01": 100.0,
            "2023-01-01": 110.0,
            "2024-01-01": 121.0,
            "2025-01-01": 133.1,
        },
    },
    "tax_rate": {
        "description": "Tax on firm sales.",
        "values": {"2022-01-01": 0.1},
    },
}


class Sector(Enum):
    """A firm's sector."""

    RETAIL = "Retail"
    FACTORY = "Factory"


def firm_variable(name: str, **attributes: Any) -> type[Variable]:
    """Return a firm variable class named ``name``."""
    attributes.setdefault("value_type", float)
    attributes.setdefault("definition_period", YEAR)
    attributes.setdefault("label", name)
    return type(name, (Variable,), {"entity": Firm, **attributes})


def tax_on_sales(firm: Population, period: Period, parameters: Any) -> np.ndarray:
    """Return the firm's sales times the tax rate."""
    rate = parameters(period).firms.tax_rate
    return np.asarray(firm("firm_sales", period)) * rate


# No firm_id variable: a situation names its firms, and a table's firm_id
# column matches its rows to them by those names.
FIRM_VARIABLES = (
    firm_variable("firm_weight", default_value=1.0),
    # Grows from its latest earlier input with the index.
    firm_variable("firm_sales", uprating="firms.sales_index"),
    # No uprating: carried forward only where the system carries inputs.
    firm_variable("firm_staff", value_type=int),
    firm_variable(
        "firm_sector",
        value_type=Enum,
        possible_values=Sector,
        default_value=Sector.RETAIL,
    ),
    firm_variable("firm_tax", formula=tax_on_sales),
)


class TemplateWithFirms(CountryTaxBenefitSystem):
    """Core's country template, with firms."""

    entities: ClassVar[list] = [*entities.entities, Firm]

    def __init__(self, *, carry_over_inputs: bool = False) -> None:
        """Build the template and add firms.

        ``carry_over_inputs`` sets ``auto_carry_over_input_variables``, which
        the template leaves off.
        """
        super().__init__()
        self.auto_carry_over_input_variables = carry_over_inputs
        if self.parameters is None:
            message = "The template loaded no parameters."
            raise ValueError(message)
        self.parameters.add_child("firms", ParameterNode("firms", data=FIRM_PARAMETERS))
        for variable_class in FIRM_VARIABLES:
            self.add_variable(variable_class)
