"""A group's flags land on the same groups as its numbers.

Core creates a group for each person whom no declared group lists. An input to
the declared groups then repeats across the created ones. Country tests rely on
this when they give one group without members, as in ``spm_unit: {receives_snap:
true}``. Core 3.49.19 repeated the numbers but left the flags at their default.
"""

import datetime

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import entities
from policyengine_core.holders import Holder
from policyengine_core.periods import Period
from policyengine_core.populations import GroupPopulation
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable


class GetsHelp(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = bool
    default_value = False
    label = "Household gets help"


class PaysRent(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = bool
    default_value = True
    label = "Household pays rent"


class HelpAmount(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = float
    label = "Household help amount"


def _parse(text: str) -> Period:
    period = periods.period(text)
    assert period is not None
    return period


YEAR = _parse("2026")
JANUARY = _parse("2026-01")


def _repeat_over_months(holder: Holder, _period: Period, values: np.ndarray) -> None:
    count = holder.population.count
    holder.set_input(JANUARY, np.resize(values, count))


class Settled(Variable):
    entity = entities.Household
    definition_period = periods.ETERNITY
    value_type = bool
    default_value = False
    label = "Household has settled"


class MonthlyHelp(Variable):
    entity = entities.Household
    definition_period = periods.MONTH
    value_type = bool
    set_input = _repeat_over_months
    label = "Household gets help this month"


HELP = {"GetsHelp": {"2026": True}, "HelpAmount": {"2026": 500}}
SALARY = {"name": "salary", "period": "2026-01", "min": 0, "max": 100, "count": 2}


@pytest.fixture
def system(isolated_tax_benefit_system: TaxBenefitSystem) -> TaxBenefitSystem:
    isolated_tax_benefit_system.add_variables(
        GetsHelp, PaysRent, HelpAmount, MonthlyHelp
    )
    return isolated_tax_benefit_system


def _build(
    system: TaxBenefitSystem, people: int, households: dict, *, with_axis: bool = False
) -> Simulation:
    persons = {f"person{index}": {} for index in range(people)}
    situation: dict = {"persons": persons, "households": households}
    if with_axis:
        situation["axes"] = [[SALARY]]
    return SimulationBuilder().build_from_dict(system, situation)


@pytest.mark.parametrize("with_axis", [False, True], ids=["plain", "axis"])
@pytest.mark.parametrize("flag", [True, "true"], ids=["native", "text"])
@pytest.mark.parametrize("people", [1, 3])
def test_memberless_group_gives_its_flag_to_created_groups(
    system: TaxBenefitSystem, *, people: int, flag: bool | str, with_axis: bool
) -> None:
    household = {"GetsHelp": {"2026": flag}, "HelpAmount": {"2026": 500}}
    simulation = _build(system, people, {"home": household}, with_axis=with_axis)
    groups = (people + 1) * (2 if with_axis else 1)
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", YEAR), [True] * groups
    )
    np.testing.assert_array_equal(
        simulation.get_array("HelpAmount", YEAR), [500] * groups
    )


def test_text_flag_under_a_default_period_reaches_created_groups(
    system: TaxBenefitSystem,
) -> None:
    builder = SimulationBuilder()
    builder.set_default_period("2026")
    persons = {"person0": {}, "person1": {}}
    situation = {"persons": persons, "households": {"home": {"PaysRent": "false"}}}
    simulation = builder.build_from_dict(system, situation)
    np.testing.assert_array_equal(simulation.get_array("PaysRent", YEAR), [False] * 3)


LAYOUTS = {
    "no-members": {"a": HELP},
    "named-like-a-person": {"person0": HELP},
    "one-member": {"a": {"parents": ["person0"], **HELP}},
    "everyone-listed": {"a": {"parents": ["person0", "person1"], **HELP}},
    "two-without-members": {"a": HELP, "b": {}},
    "second-of-two": {"a": {}, "b": HELP},
    "empty-second": {"a": {"parents": ["person0", "person1"]}, "b": HELP},
}


@pytest.mark.parametrize("with_axis", [False, True], ids=["plain", "axis"])
@pytest.mark.parametrize("households", LAYOUTS.values(), ids=LAYOUTS)
def test_flags_and_numbers_reach_the_same_groups(
    system: TaxBenefitSystem, households: dict, *, with_axis: bool
) -> None:
    simulation = _build(system, 2, households, with_axis=with_axis)
    flags = np.asarray(simulation.get_array("GetsHelp", YEAR))
    amounts = np.asarray(simulation.get_array("HelpAmount", YEAR))
    assert flags.any()
    np.testing.assert_array_equal(flags, amounts == 500)


@pytest.mark.parametrize("name", ["GetsHelp", "HelpAmount"])
def test_inputs_that_cannot_repeat_evenly_are_refused(
    system: TaxBenefitSystem, name: str
) -> None:
    # Two declared households and one created: neither kind of input fits.
    households = {"a": {"parents": ["person0"], name: HELP[name]}, "b": {}}
    with pytest.raises(ValueError, match=r"length is 2 while there are 3"):
        _build(system, 2, households)


@pytest.mark.parametrize("name", ["GetsHelp", "HelpAmount"])
def test_refused_rebuild_leaves_the_simulation_alone(
    system: TaxBenefitSystem, name: str
) -> None:
    households = {"a": {"parents": ["person0"]}, "b": {"parents": ["person1"]}, "c": {}}
    given = {"GetsHelp": [True, False, True], "HelpAmount": [100, 200, 300]}
    for index, household in enumerate(households.values()):
        household.update({key: {"2026": given[key][index]} for key in given})
    simulation = _build(system, 2, households)

    situation = {
        "persons": {"new0": {}, "new1": {}},
        "households": {"d": {"parents": ["new1"], name: HELP[name]}, "e": {}},
    }
    with pytest.raises(ValueError, match=r"length is 2 while there are 3"):
        SimulationBuilder().build_from_dict(system, situation, simulation)

    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    np.testing.assert_array_equal(simulation.persons.ids, ["person0", "person1"])
    np.testing.assert_array_equal(household.ids, ["a", "b", "c"])
    np.testing.assert_array_equal(household.members_entity_id, [0, 1])
    for key, values in given.items():
        np.testing.assert_array_equal(simulation.get_array(key, YEAR), values)


@pytest.mark.filterwarnings("ignore:You cannot set a value for the variable")
@pytest.mark.parametrize("name", ["PaysRent", "MonthlyHelp", "GetsHelp"])
def test_uneven_inputs_that_core_can_handle_are_not_refused(
    system: TaxBenefitSystem, name: str
) -> None:
    # Core ignores inputs after a variable ends or once it is neutralized. A
    # variable's own handler can spread two values over three households.
    system.get_variable("PaysRent").end = datetime.date(2020, 12, 31)
    system.neutralize_variable("GetsHelp")
    households = {"a": {"parents": ["person0"], name: {"2026": True}}, "b": {}}
    simulation = _build(system, 2, households)
    assert simulation.populations["household"].count == 3
    if name == "MonthlyHelp":
        np.testing.assert_array_equal(
            simulation.get_array(name, JANUARY), [True, False, True]
        )


@pytest.mark.filterwarnings("ignore:You cannot set a value for the variable")
@pytest.mark.parametrize("name", ["GetsHelp", "HelpAmount"])
@pytest.mark.parametrize("neutralized_on", ["branch", "caller"])
def test_rebuild_checks_inputs_against_the_simulations_own_system(
    system: TaxBenefitSystem, neutralized_on: str, name: str
) -> None:
    households = {"a": {"parents": ["person0"]}, "b": {"parents": ["person1"]}, "c": {}}
    branch = _build(system, 2, households).get_branch("reform", clone_system=True)
    changed = branch.tax_benefit_system if neutralized_on == "branch" else system
    changed.neutralize_variable(name)
    situation = {
        "persons": {"new0": {}, "new1": {}},
        "households": {"d": {"parents": ["new1"], name: HELP[name]}, "e": {}},
    }
    builder = SimulationBuilder()
    if neutralized_on == "branch":
        builder.build_from_dict(system, situation, branch)
    else:
        with pytest.raises(ValueError, match=r"length is 2 while there are 3"):
            builder.build_from_dict(system, situation, branch)
    rebuilt = neutralized_on == "branch"
    ids = ["new0", "new1"] if rebuilt else ["person0", "person1"]
    np.testing.assert_array_equal(branch.persons.ids, ids)


def test_inputs_are_checked_in_the_order_they_are_stored(
    system: TaxBenefitSystem,
) -> None:
    # A reused builder keeps its two flags, which can't fill three households.
    # They come before the amount, whose period is also wrong.
    people = {"person0": {}, "person1": {}}
    households: dict[str, dict] = {
        "a": {"parents": ["person0"], "GetsHelp": {"2026": True}},
        "b": {"parents": ["person1"]},
    }
    builder = SimulationBuilder()
    builder.build_from_dict(system, {"persons": people, "households": households})
    households["a"] = {"parents": ["person0"], "HelpAmount": {"ETERNITY": 500}}
    situation = {"persons": {**people, "person2": {}}, "households": households}
    with pytest.raises(ValueError, match=r"length is 2 while there are 3"):
        builder.build_from_dict(system, situation)


def _replace_on_branch(simulation: Simulation, name: str, period: str) -> Simulation:
    """Return a branch whose system gives ``name`` a definition with other storage."""
    branch = simulation.get_branch("reform", clone_system=True)
    attributes = {
        "entity": entities.Household,
        "definition_period": period,
        "value_type": bool,
        "default_value": False,
        "label": name,
    }
    branch.tax_benefit_system.replace_variable(type(name, (Variable,), attributes))
    return branch


def test_rebuild_checks_inputs_against_the_definition_its_holder_keeps(
    system: TaxBenefitSystem,
) -> None:
    # The holder keeps its eternal definition when the branch's system
    # replaces it with a yearly one, so an eternal input still fits.
    system.add_variable(Settled)
    households = {"a": {"parents": ["person0"], "Settled": {"ETERNITY": False}}}
    branch = _replace_on_branch(_build(system, 1, households), "Settled", "year")
    situation = {
        "persons": {"person0": {}},
        "households": {"a": {"parents": ["person0"], "Settled": {"ETERNITY": True}}},
    }
    SimulationBuilder().build_from_dict(system, situation, branch)
    np.testing.assert_array_equal(branch.get_array("Settled", YEAR), [True])


@pytest.mark.filterwarnings("ignore:You cannot set a value for the variable")
def test_rebuild_refuses_uneven_inputs_its_holder_would_store(
    system: TaxBenefitSystem,
) -> None:
    # The branch's system makes GetsHelp eternal and neutralized, but the
    # holder keeps its yearly definition, so two flags can't fill three groups.
    households = {
        "a": {"parents": ["person0"], "GetsHelp": {"2026": True}},
        "b": {"parents": ["person1"]},
        "c": {},
    }
    branch = _replace_on_branch(_build(system, 2, households), "GetsHelp", "eternity")
    branch.tax_benefit_system.neutralize_variable("GetsHelp")
    situation = {
        "persons": {"new0": {}, "new1": {}},
        "households": {"d": {"parents": ["new1"], "GetsHelp": {"2026": True}}, "e": {}},
    }
    with pytest.raises(ValueError, match=r"length is 2 while there are 3"):
        SimulationBuilder().build_from_dict(system, situation, branch)
    np.testing.assert_array_equal(branch.persons.ids, ["person0", "person1"])


def test_inputs_are_checked_where_finalization_reads_them(
    system: TaxBenefitSystem,
) -> None:
    # Two spellings of one year: finalization reads the canonical entry twice.
    builder = SimulationBuilder()
    builder.input_buffer["GetsHelp"] = {
        "2026": np.array([True]),
        "year:2026": np.array([False, False]),
    }
    situation = {
        "persons": {"person0": {}},
        "households": {"a": {"parents": ["person0"]}},
    }
    simulation = builder.build_from_dict(system, situation)
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", YEAR), [True])
