"""Formula code that builds an object of its own, which is no simulation."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


@dataclass
class Bill:
    income: np.ndarray
    rate: float


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        bill = Bill(person("taxable_income", period), parameters(period).gov.tax.rate)
        return bill.income * bill.rate
