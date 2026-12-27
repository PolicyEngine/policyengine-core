"""Results of ``export_current_law_values`` (``simulations.current_law_values``).

These tests fix what ``export_current_law_values`` returns for yearly,
monthly, eternal, daily, Enum and unregistered variables, the errors it
raises for each period it refuses, and the warning it logs, so that
splitting it into smaller functions keeps every result.
"""

import logging
import re
import types
from typing import cast

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, Simulation
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.periods import DAY, ETERNITY, MONTH, YEAR
from policyengine_core.reforms import Reform
from policyengine_core.simulations.current_law_values import (
    PeriodKey,
    export_current_law_values,
)
from policyengine_core.variables import Variable

VALUES_LOGGER = "policyengine_core.simulations.current_law_values"
MONTHS = [f"2022-{month:02d}" for month in range(1, 13)]


class Band(Enum):
    LOW = "Low"
    HIGH = "High"


def month_number(household, period, parameters):
    return household.filled_array(period.start.month)


def band(person, period, parameters):
    return Band.encode(np.where(person("exported_yearly", period) > 150, "HIGH", "LOW"))


def variable_class(name, **attributes):
    return type(name, (Variable,), {"label": name, **attributes})


EXPORTED_VARIABLES = (
    variable_class(
        "exported_yearly",
        value_type=float,
        entity=Person,
        definition_period=YEAR,
        current_law_read=True,
    ),
    variable_class(
        "exported_monthly",
        value_type=int,
        entity=Household,
        definition_period=MONTH,
        current_law_read=True,
        formula=month_number,
    ),
    variable_class(
        "exported_eternal",
        value_type=int,
        entity=Person,
        definition_period=ETERNITY,
        current_law_read=True,
    ),
    variable_class(
        "exported_daily",
        value_type=float,
        entity=Person,
        definition_period=DAY,
        current_law_read=True,
    ),
    variable_class(
        "exported_band",
        value_type=Enum,
        possible_values=Band,
        default_value=Band.LOW,
        entity=Person,
        definition_period=YEAR,
        current_law_read=True,
        formula=band,
    ),
    variable_class(
        "not_exported",
        value_type=float,
        entity=Person,
        definition_period=YEAR,
    ),
)

SITUATION = {
    "persons": {
        "a": {"exported_yearly": {"2022": 100.0}, "exported_eternal": {"ETERNITY": 1}},
        "b": {"exported_yearly": {"2022": 200.0}, "exported_eternal": {"ETERNITY": 2}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


def system():
    tax_benefit_system = CountryTaxBenefitSystem()
    tax_benefit_system.add_variables(*EXPORTED_VARIABLES)
    return tax_benefit_system


def simulation():
    return Simulation(tax_benefit_system=system(), situation=SITUATION)


def stored(values, variable, period):
    """Return the stored array for ``variable`` and ``period`` as a list."""
    array = values.get(variable, period)
    assert array is not None
    return array.tolist()


def expected_keys():
    return [
        ("exported_band", PeriodKey("year", "2022-01-01", 1)),
        ("exported_eternal", PeriodKey("eternity", "0001-01-01", None)),
        *(
            ("exported_monthly", PeriodKey("month", f"{month}-01", 1))
            for month in MONTHS
        ),
        ("exported_yearly", PeriodKey("year", "2022-01-01", 1)),
    ]


def test_export_gives_each_registered_variable_for_its_periods(caplog):
    with caplog.at_level(logging.WARNING, logger=VALUES_LOGGER):
        values = export_current_law_values(simulation(), "2022", source_run_id="run")

    assert list(values.arrays) == expected_keys()
    assert stored(values, "exported_yearly", "2022") == [100.0, 200.0]
    assert stored(values, "exported_eternal", "eternity") == [1, 2]
    for index, month in enumerate(MONTHS):
        assert stored(values, "exported_monthly", month) == [index + 1]
    assert stored(values, "exported_band", "2022") == [0, 1]
    assert dict(values.enum_members) == {"exported_band": ("LOW", "HIGH")}
    assert values.source_run_id == "run"
    assert {name: ids.tolist() for name, ids in values.entity_ids.items()} == {
        "person": ["a", "b"],
        "household": ["h"],
    }
    messages = [
        record.getMessage() for record in caplog.records if record.name == VALUES_LOGGER
    ]
    assert messages == [
        (
            'Current-law values leave out "exported_daily": values defined for '
            "each day are not saved, so a reform simulation calculates them."
        )
    ]


def test_export_reads_the_default_calculation_period():
    current_law = simulation()
    current_law.default_calculation_period = "2022"
    values = export_current_law_values(current_law)
    assert list(values.arrays) == expected_keys()
    assert values.source_run_id is None


@pytest.mark.parametrize(
    ("default_period", "period", "message"),
    [
        (
            None,
            None,
            (
                "export_current_law_values needs the calculation year: pass "
                "period, or give the simulation a default_calculation_period."
            ),
        ),
        (
            "2022-01",
            None,
            "export_current_law_values saves one calculation year; got 2022-01.",
        ),
        (
            "2022",
            "2022-03",
            "export_current_law_values saves one calculation year; got 2022-03.",
        ),
        (
            "2022",
            "year:2022:2",
            "export_current_law_values saves one calculation year; got year:2022:2.",
        ),
    ],
)
def test_export_refuses_a_period_that_is_not_one_year(default_period, period, message):
    current_law = simulation()
    current_law.default_calculation_period = default_period
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        export_current_law_values(current_law, period)
    assert str(error.value) == message


def test_export_refuses_a_simulation_compared_with_current_law_first():
    reform_simulation = Simulation(
        tax_benefit_system=system(),
        situation=SITUATION,
        reform=Reform.from_dict({"taxes.income_tax_rate": {"2022-01-01": 0.42}}),
    )
    message = (
        "export_current_law_values needs a simulation without a reform: this "
        "one compares with current law, so its own values are not current "
        "law's."
    )
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        export_current_law_values(reform_simulation, "2022-01")
    assert str(error.value) == message


class PopulationStandIn:
    """A population whose values are ``values_of(name, period)``."""

    def __init__(self, values_of, ids):
        self.values_of = values_of
        self.ids = ids

    def __call__(self, name, period):
        return self.values_of(name, period)


def test_export_encodes_enum_values_given_as_names():
    variable = system().variables["exported_band"]
    calls = []

    def values_of(name, period):
        calls.append((name, str(period)))
        return np.array(["HIGH", "LOW"])

    stand_in = types.SimpleNamespace(
        _current_law_source=lambda: types.SimpleNamespace(compares=False),
        default_calculation_period="2022",
        tax_benefit_system=types.SimpleNamespace(variables={"exported_band": variable}),
        populations={"person": PopulationStandIn(values_of, np.array(["a", "b"]))},
    )

    values = export_current_law_values(cast("Simulation", stand_in))

    assert calls == [("exported_band", "2022")]
    assert stored(values, "exported_band", "2022") == [1, 0]
    assert not isinstance(values.get("exported_band", "2022"), EnumArray)
    assert dict(values.enum_members) == {"exported_band": ("LOW", "HIGH")}
    assert {name: ids.tolist() for name, ids in values.entity_ids.items()} == {
        "person": ["a", "b"]
    }
