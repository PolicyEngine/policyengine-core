"""When a simulation applies its reform to a system that may have applied it already.

``TaxBenefitSystem.apply_reform_set`` records the reforms it applied. A
simulation leaves its reform out only when the system's current parameters are
the ones that reform left.
"""

from __future__ import annotations

import copy
import pickle
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core import country_template
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from tests.fixtures.simulation_copy import load_pickle
from tests.fixtures.small_parameter_system import (
    ONE_PERSON,
    parameters_of,
    small_system_class,
)

if TYPE_CHECKING:
    from pathlib import Path

    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

SETS_ONE: Any = Reform.from_dict({"flat": {"2020-01-01": 1}})
SETS_TWO: Any = Reform.from_dict({"flat": {"2020-01-01": 2}})


@pytest.fixture
def system(tmp_path: Path) -> TaxBenefitSystem:
    return small_system_class(tmp_path)()


def flat_amount_with(system: TaxBenefitSystem, reform: Any) -> float:
    """Return the flat amount a simulation given ``system`` and ``reform`` reads."""
    simulation = Simulation(
        tax_benefit_system=system, situation=ONE_PERSON, reform=reform
    )
    return parameters_of(simulation.tax_benefit_system).flat("2020-01-01")


class DoublesTheFlatAmount(Reform):
    """Shows by the amount how many times it was applied."""

    def apply(self) -> None:
        flat = parameters_of(self).flat
        flat.update(start="2020-01-01", value=2 * flat("2020-01-01"))


class DoublesTheTaxRate(Reform):
    """Shows by the rate how many times it was applied."""

    def apply(self) -> None:
        rate = parameters_of(self).taxes.income_tax_rate
        rate.update(start="2022-01-01", value=2 * rate("2022-01-01"))


def country_system_with_reform() -> TaxBenefitSystem:
    """Return the country template's system, whose classes can be pickled."""
    changes = {"taxes.income_tax_rate": {"2022-01-01": 0.4}}
    return country_template.CountryTaxBenefitSystem(reform=Reform.from_dict(changes))


class RaisesSalaries(Reform):
    """Raises the salaries of the simulation, once there is one."""

    def apply(self) -> None:
        simulation: Any = getattr(self, "simulation", None)
        if simulation is None:
            return
        salary = simulation.calculate("salary", "2022-01")
        simulation.set_input("salary", "2022-01", salary * 1.1)


def test_reform_that_uses_the_simulation_applies_once_there_is_one():
    """The system is built before the simulation, so such a reform has to wait."""
    situation = {
        "persons": {"person": {"salary": {"2022-01": 1000}}},
        "households": {"household": {"parents": ["person"]}},
    }
    reform: Any = RaisesSalaries
    simulation = country_template.Simulation(situation=situation, reform=reform)

    assert simulation.calculate("salary", "2022-01") == pytest.approx([1100])


def test_reform_that_uses_the_simulation_applies_to_each_one():
    """A second simulation on the same system has salaries of its own to raise."""
    situation = {
        "persons": {"person": {"salary": {"2022-01": 1000}}},
        "households": {"household": {"parents": ["person"]}},
    }
    country_system = country_template.CountryTaxBenefitSystem()
    law_rate = parameters_of(country_system).taxes.income_tax_rate("2022-01-01")
    both_reforms: Any = (DoublesTheTaxRate, RaisesSalaries)
    for _ in range(2):
        simulation = Simulation(
            tax_benefit_system=country_system,
            situation=situation,
            reform=both_reforms,
        )

        assert simulation.calculate("salary", "2022-01") == pytest.approx([1100])
        # The member before the one that uses the simulation isn't applied again.
        rate = parameters_of(country_system).taxes.income_tax_rate("2022-01-01")
        assert rate == pytest.approx(2 * law_rate)


def test_reform_stays_applied_under_a_later_one(system):
    """A country's constructor can apply a reform, then one that follows from it."""
    system.apply_reform_set(DoublesTheFlatAmount)
    system.apply_reform_set(Reform.from_dict({"amount": {"2020-01-01": 3}}))

    assert flat_amount_with(system, DoublesTheFlatAmount) == 20


def test_reform_that_applies_another_counts_as_one(system):
    """The reform given is recorded, not the one its ``apply`` applies."""

    class DoublesThroughAnother(Reform):
        def apply(self) -> None:
            self.apply_reform_set(DoublesTheFlatAmount)

    given = (DoublesThroughAnother, DoublesTheFlatAmount)
    system.apply_reform_set(given)

    assert flat_amount_with(system, given) == 40
    assert flat_amount_with(system, DoublesThroughAnother) == 40


def test_reformed_system_can_be_copied_and_pickled(system):
    """A class made by ``Reform.from_dict`` can't be pickled, so it is left out."""
    system.apply_reform_set(SETS_ONE)

    copied = copy.deepcopy(system)
    unpickled = load_pickle(pickle.dumps(country_system_with_reform()))

    assert flat_amount_with(copied, SETS_ONE) == 1
    assert parameters_of(unpickled).taxes.income_tax_rate("2022-01-01") == 0.4


def test_reforms_applied_in_turn_to_one_system(system):
    """The reform given last applies, whichever the system applied before."""
    amounts = [
        flat_amount_with(system, reform) for reform in (SETS_ONE, SETS_TWO, SETS_ONE)
    ]

    assert amounts == [1, 2, 1]


def from_read_only_mapping(values: dict) -> Any:
    """Return a reform of a view of ``values``, which Python can't deep copy."""
    read_only: Any = MappingProxyType(values)
    return Reform.from_dict(read_only)


@pytest.mark.parametrize("as_reform", [dict, Reform.from_dict, from_read_only_mapping])
def test_dictionary_changed_since_it_was_applied(system, as_reform):
    """A loop can try several values in one dictionary."""
    values: dict = {"flat": {"2020-01-01": 1}}
    reform = values if as_reform is dict else as_reform(values)
    amounts = []
    for value in (1, 2, 3):
        values["flat"]["2020-01-01"] = value
        amounts.append(flat_amount_with(system, reform))

    assert amounts == [1, 2, 3]


def test_tuple_in_another_order_applies(system):
    """The later member of the tuple sets the value."""
    system.apply_reform_set((SETS_TWO, SETS_ONE))

    assert flat_amount_with(system, (SETS_ONE, SETS_TWO)) == 2


def test_reform_applies_to_parameters_put_in_place_since(system):
    """Parameters without the reform get it, though the system applied it before."""
    law = parameters_of(system).clone()
    assert flat_amount_with(system, SETS_ONE) == 1
    system.parameters = law.clone()
    assert parameters_of(system).flat("2020-01-01") == 10

    assert flat_amount_with(system, SETS_ONE) == 1


def test_copy_made_while_a_reform_applies_records_its_own_reforms(system):
    """The copy isn't in the middle of a reform, though the system it copies is."""
    copies: list[TaxBenefitSystem] = []

    class KeepsACopy(Reform):
        def apply(self) -> None:
            copies.append(self.clone())

    system.apply_reform_set(KeepsACopy)

    assert flat_amount_with(copies[0], DoublesTheFlatAmount) == 20
    assert flat_amount_with(copies[0], DoublesTheFlatAmount) == 20


def test_reform_is_still_in_a_copy_of_the_parameters(system):
    """A copy of the reformed parameters holds the reform, so it isn't applied again."""
    assert flat_amount_with(system, DoublesTheFlatAmount) == 20
    system.parameters = parameters_of(system).clone()

    assert flat_amount_with(system, DoublesTheFlatAmount) == 20


@pytest.mark.parametrize("is_reform", [False, True])
def test_simulation_set_on_a_system_can_be_deleted(system, is_reform):
    """``monkeypatch`` deletes a system's simulation to undo setting it."""
    changed_system: Any = SETS_ONE(system) if is_reform else system
    before = getattr(changed_system, "simulation", None)
    changed_system.simulation = object()

    del changed_system.simulation

    assert getattr(changed_system, "simulation", None) is before
    with pytest.raises(AttributeError, match="simulation"):
        del changed_system.simulation
