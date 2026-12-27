"""Formula code that reads a value, however the simulation came by it."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def reported(person, period):
    return person("reported_tax", period)


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        reports_tax = person("reports_tax", period)
        return reports_tax * reported(person, period)
