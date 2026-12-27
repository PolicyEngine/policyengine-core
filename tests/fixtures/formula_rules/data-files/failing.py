"""Formula code that reads data files."""

from pathlib import Path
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
        rents = pd.read_csv("rents.csv")
        with Path("rates.txt").open() as rates_file:
            rate = float(rates_file.read())
        note = Path(__file__).with_name("note.txt").read_text()
        return rents["rent"].mean() * rate * len(note)
