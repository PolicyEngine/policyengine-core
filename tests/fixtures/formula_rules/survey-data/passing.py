"""Formula code that reads an input saying which households to treat apart."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        uses_report = person("uses_reported_tax", period)
        return uses_report * person("reported_tax", period)
