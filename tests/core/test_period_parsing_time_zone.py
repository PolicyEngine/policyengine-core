"""Period strings, variable end dates and formula start dates keep their dates.

The dates are parsed with ``datetime.datetime.strptime``; giving the parsed
value a time zone must not change the year, month or day of the strings
tested here, each of which parses. The expected values were recorded before
the change.
"""

import datetime

from policyengine_core import periods
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import DAY, MONTH, YEAR, Instant, Period
from policyengine_core.variables import Variable


class MonthlyVariable(Variable):
    """A variable whose end date and formula names the test parses."""

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Monthly variable"


def test_parsed_periods_and_end_dates_keep_their_dates() -> None:
    """Each period string, end date and formula name parses as before."""
    expected_periods = {
        "2020": Period((YEAR, Instant((2020, 1, 1)), 1)),
        "2020-1": Period((MONTH, Instant((2020, 1, 1)), 1)),
        "2020-01-05": Period((DAY, Instant((2020, 1, 5)), 1)),
        "2023-1-5": Period((DAY, Instant((2023, 1, 5)), 1)),
    }
    parsed_periods = {text: periods.period(text) for text in expected_periods}

    variable = MonthlyVariable()
    end = variable.set_end("2021-12-31")
    formula_start_dates = {
        name: variable.parse_formula_name(name)
        for name in ("formula_2015", "formula_2015_06", "formula_2018_02_03")
    }

    assert parsed_periods == expected_periods
    assert (type(end), end) == (
        datetime.date,
        datetime.date(2021, 12, 31),
    )
    assert {
        name: (type(start), start) for name, start in formula_start_dates.items()
    } == {
        "formula_2015": (datetime.date, datetime.date(2015, 1, 1)),
        "formula_2015_06": (datetime.date, datetime.date(2015, 6, 1)),
        "formula_2018_02_03": (datetime.date, datetime.date(2018, 2, 3)),
    }
