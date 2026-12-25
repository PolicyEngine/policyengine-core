"""Formula code that uses pandas on values, and reads no file."""

from typing import Any

import pandas as pd

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        rents = pd.Series(person("rent", period))
        return rents.rank().to_numpy()
