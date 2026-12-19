"""Cases that need more than one of the input fixes."""

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.periods import MONTH, Instant, Period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

JANUARY = Period((MONTH, Instant((2018, 1, 1)), 1))


class WholeAmount(Variable):
    value_type = int
    default_value = 1
    entity = entities.Household
    definition_period = MONTH
    set_input = set_input_divide_by_period
    label = "Whole amount"


class HasLease(Variable):
    value_type = bool
    default_value = True
    entity = entities.Household
    definition_period = MONTH
    label = "Has a lease"


@pytest.fixture
def system() -> CountryTaxBenefitSystem:
    system = CountryTaxBenefitSystem()
    system.add_variables(WholeAmount, HasLease)
    return system


@pytest.mark.parametrize(("annual", "monthly"), [(120, 10), (2147483652, 178956971)])
def test_an_added_household_keeps_a_wide_yearly_total(
    system: CountryTaxBenefitSystem, annual: int, monthly: int
) -> None:
    # 2,147,483,652 does not fit in the variable's 32 bits; a month's share does.
    house = {"parents": ["Alicia"], "WholeAmount": {"2018": annual}}
    simulation = SimulationBuilder().build_from_dict(
        system, {"persons": {"Alicia": {}, "Bob": {}}, "households": {"house": house}}
    )
    for month in JANUARY.this_year.get_subperiods(MONTH):
        values = simulation.get_array("WholeAmount", month)
        assert np.asarray(values).tolist() == [monthly, monthly]


def test_an_added_household_beside_one_with_text_for_a_flag(
    system: CountryTaxBenefitSystem,
) -> None:
    house = {"parents": ["Alicia"], "HasLease": {"2018-01": "false"}}
    simulation = SimulationBuilder().build_from_dict(
        system, {"persons": {"Alicia": {}, "Bob": {}}, "households": {"house": house}}
    )
    values = simulation.get_array("HasLease", JANUARY)
    assert np.asarray(values).tolist() == [False, False]
