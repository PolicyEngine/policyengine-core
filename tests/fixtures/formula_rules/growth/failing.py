"""Formula code that grows a value by one parameter's values at two dates."""

from typing import Any

import policyengine_core.simulations.simulation as core_simulation
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        prices = parameters.gov.indices.prices
        grown = (
            person("wages", period.last_year)
            * prices(period)
            / prices(period.last_year)
        )
        this_year = parameters(period).gov.indices.earnings
        last_year = parameters(period.last_year).gov.indices.earnings
        ratio = this_year / last_year
        index_value = core_simulation._uprating_index_value
        return grown + ratio * index_value(prices, period.start)
