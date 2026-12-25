"""How the simulation builder puts people in groups.

People a situation leaves out, groups Core creates beside declared ones, a lone
group that lists nobody, role limits and ids in a sweep.
"""

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    entities,
)
from policyengine_core.country_template.variables.income import salary
from policyengine_core.entities import build_entity
from policyengine_core.errors import SituationParsingError
from policyengine_core.populations import GroupPopulation
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools import test_runner
from policyengine_core.variables import Variable


def test_check_persons_to_allocate():
    entity_plural = "familles"
    persons_plural = "individus"
    person_id = "Alicia"
    entity_id = "famille1"
    role_id = "parents"
    persons_to_allocate = ["Alicia"]
    persons_ids = ["Alicia"]
    index = 0
    result = SimulationBuilder().check_persons_to_allocate(
        persons_plural,
        entity_plural,
        persons_ids,
        person_id,
        entity_id,
        role_id,
        persons_to_allocate,
        index,
    )

    # A declared person not yet allocated passes, and the check changes nothing.
    assert result is None
    assert persons_to_allocate == ["Alicia"]


def test_allocate_undeclared_person():
    entity_plural = "familles"
    persons_plural = "individus"
    person_id = "Alicia"
    entity_id = "famille1"
    role_id = "parents"
    persons_to_allocate = ["Alicia"]
    persons_ids = []
    index = 0
    with pytest.raises(SituationParsingError) as exception:
        SimulationBuilder().check_persons_to_allocate(
            persons_plural,
            entity_plural,
            persons_ids,
            person_id,
            entity_id,
            role_id,
            persons_to_allocate,
            index,
        )
    assert exception.value.error == {
        "familles": {
            "famille1": {
                "parents": "Unexpected value: Alicia. Alicia has been declared in "
                "famille1 parents, but has not been declared in individus."
            }
        }
    }


def test_allocate_person_twice():
    entity_plural = "familles"
    persons_plural = "individus"
    person_id = "Alicia"
    entity_id = "famille1"
    role_id = "parents"
    persons_to_allocate = []
    persons_ids = ["Alicia"]
    index = 0
    with pytest.raises(SituationParsingError) as exception:
        SimulationBuilder().check_persons_to_allocate(
            persons_plural,
            entity_plural,
            persons_ids,
            person_id,
            entity_id,
            role_id,
            persons_to_allocate,
            index,
        )
    assert exception.value.error == {
        "familles": {
            "famille1": {
                "parents": "Alicia has been declared more than once in familles"
            }
        }
    }


def test_one_person_without_household(tax_benefit_system):
    simulation_dict = {"persons": {"Alicia": {}}}
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, simulation_dict
    )
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    assert household.count == 1
    parents_in_households = household.nb_persons(role=entities.Household.PARENT)
    assert np.asarray(parents_in_households).tolist() == [
        1
    ]  # household member default role is first_parent


def test_some_person_without_household(tax_benefit_system):
    input_yaml = """
        persons: {'Alicia': {}, 'Bob': {}}
        household: {'parents': ['Alicia']}
    """
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, test_runner.yaml.safe_load(input_yaml)
    )
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    assert household.count == 2
    parents_in_households = household.nb_persons(role=entities.Household.PARENT)
    assert np.asarray(parents_in_households).tolist() == [
        1,
        1,
    ]  # household member default role is first_parent


@pytest.mark.parametrize("flag", ["False", False], ids=["text", "native"])
@pytest.mark.parametrize("with_axis", [False, True], ids=["plain", "axis"])
def test_created_household_gets_the_declared_flag(
    isolated_tax_benefit_system: TaxBenefitSystem, *, flag: str | bool, with_axis: bool
) -> None:
    class PaysUtilities(Variable):
        entity = entities.Household
        definition_period = periods.YEAR
        value_type = bool
        default_value = True
        label = "Tenant pays utilities"

    isolated_tax_benefit_system.add_variable(PaysUtilities)
    year = periods.period(2026)
    assert year is not None
    home = {"parents": ["Alicia"], "PaysUtilities": {"2026": flag}}
    situation: dict = {"persons": {"Alicia": {}, "Bob": {}}, "households": {"A": home}}
    if with_axis:
        axis = {"name": "salary", "period": "2026-01", "min": 0, "max": 100, "count": 2}
        situation["axes"] = [[axis]]
    simulation = SimulationBuilder().build_from_entities(
        isolated_tax_benefit_system, situation
    )
    # As a number does: the household created for Bob repeats Alicia's input.
    expected = [False, False] * (2 if with_axis else 1)
    np.testing.assert_array_equal(simulation.get_array("PaysUtilities", year), expected)


NOVEMBER_2018 = periods.Period((periods.MONTH, periods.Instant((2018, 11, 1)), 1))


def test_a_household_core_adds_repeats_the_declared_households_inputs(
    tax_benefit_system,
):
    situation = {
        "persons": {"Alicia": {}, "Bob": {}},
        "households": {
            "house": {
                "parents": ["Alicia"],
                "rent": {"2018-11": 300},
                "housing_occupancy_status": {"2018-11": "free_lodger"},
            }
        },
    }
    simulation = SimulationBuilder().build_from_dict(tax_benefit_system, situation)
    assert simulation.get_array("rent", NOVEMBER_2018) == pytest.approx([300, 300])
    status = simulation.calculate("housing_occupancy_status", NOVEMBER_2018)
    free_lodger = 2
    assert np.asarray(status).tolist() == [free_lodger, free_lodger]


def test_a_household_core_adds_beside_two_declared_households(tax_benefit_system):
    situation = {
        "persons": {"Alicia": {}, "Bob": {}, "Cleo": {}},
        "households": {
            "house": {
                "parents": ["Alicia"],
                "rent": {"2018-11": 300},
                "housing_occupancy_status": {"2018-11": "owner"},
            },
            "flat": {"parents": ["Cleo"], "rent": {"2018-11": 500}},
        },
    }
    with pytest.raises(ValueError, match=r'variable "rent".*length is 2.*3 households'):
        SimulationBuilder().build_from_dict(tax_benefit_system, situation)


def test_households_core_adds_follow_the_order_of_the_persons(tax_benefit_system):
    names = [f"person {number}" for number in range(20)]
    situation = {
        "persons": {name: {} for name in names},
        "households": {"house": {"parents": [names[3]]}},
    }
    simulation_builder = SimulationBuilder()
    simulation_builder.build_from_dict(tax_benefit_system, situation)
    added = names[:3] + names[4:]
    assert simulation_builder.get_ids("households") == ["house", *added]
    assert simulation_builder.get_memberships("households") == [
        ["house", *added].index(name) if name != names[3] else 0 for name in names
    ]


def test_a_person_named_like_a_household_gets_their_own(tax_benefit_system):
    situation = {
        "persons": {"Alicia": {}, "Bob": {}, "Bob_": {}},
        "households": {"Bob": {"parents": ["Alicia"], "rent": {"2018-11": 300}}},
    }
    simulation_builder = SimulationBuilder()
    simulation = simulation_builder.build_from_dict(tax_benefit_system, situation)
    assert simulation_builder.get_ids("households") == ["Bob", "Bob_", "Bob__"]
    assert simulation_builder.get_memberships("households") == [0, 1, 2]
    assert simulation.get_array("rent", NOVEMBER_2018) == pytest.approx([300] * 3)


@pytest.mark.parametrize("household", [{}, {"parents": []}])
def test_a_lone_household_that_lists_nobody_has_everyone(tax_benefit_system, household):
    situation = {
        "persons": {"Alicia": {}, "Bob": {}},
        "households": {"house": {**household, "rent": {"2018-11": 300}}},
    }
    simulation_builder = SimulationBuilder()
    simulation = simulation_builder.build_from_dict(tax_benefit_system, situation)
    assert simulation_builder.get_ids("households") == ["house"]
    assert simulation_builder.get_memberships("households") == [0, 0]
    assert simulation.get_array("rent", NOVEMBER_2018) == pytest.approx([300])
    # The roles match those of a situation that gives no household.
    without_households = SimulationBuilder()
    without_households.build_from_dict(
        tax_benefit_system, {"persons": situation["persons"]}
    )
    roles = simulation_builder.get_roles("households")
    assert roles == list(without_households.get_roles("households"))


def test_lone_memberless_household_has_one_rent_and_finite_results(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    # Like policyengine-uk #3164, an empty group would have a maximum of -inf.
    january = periods.period("2022-01")
    assert january is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(january))
    situation = {
        "persons": {"adult": {"salary": 3000}},
        "households": {"home": {"rent": 2000}},
    }
    simulation = builder.build_from_dict(tax_benefit_system, situation)
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    assert household.count == 1
    np.testing.assert_array_equal(household.ids, ["home"])
    np.testing.assert_array_equal(household.members_entity_id, [0])
    np.testing.assert_array_equal(household.nb_persons(), [1])

    rent = simulation.calculate("rent", january)
    income_total = simulation.calculate("household_income", january)
    maximum = household.max(np.asarray(simulation.calculate("salary", january)))
    for result in (rent, income_total, maximum):
        assert np.isfinite(result).all()
    np.testing.assert_array_equal(rent, [2000])
    np.testing.assert_array_equal(income_total, [3000])
    np.testing.assert_array_equal(maximum, [3000])


@pytest.mark.parametrize("households", [None, {"house": {}}])
def test_one_person_at_most_is_the_first_parent(
    tax_benefit_system: CountryTaxBenefitSystem, households: dict | None
) -> None:
    situation = {"persons": {"Alicia": {}, "Bob": {}, "Cleo": {}}}
    if households is not None:
        situation["households"] = households
    simulation = SimulationBuilder().build_from_dict(tax_benefit_system, situation)
    household = simulation.populations["household"]
    salaries = np.array([100, 200, 300])
    assert household.first_parent.transform(salaries).tolist() == [100]
    assert household.second_parent.transform(salaries).tolist() == [200]
    assert household.members_role[2] is entities.Household.CHILD


@pytest.mark.parametrize("groups", [{}, {"committees": {"c": {}}}])
def test_default_delegates_must_fit_the_committee(groups: dict) -> None:
    committee = build_entity(
        "committee",
        "committees",
        "Committee",
        roles=[{"key": "delegate", "plural": "delegates", "max": 2}],
    )
    system = TaxBenefitSystem([entities.Person, committee])
    people = {"a": {}, "b": {}, "c": {}}
    group_id = "c" if groups else "committee"
    explicit = {"committees": {group_id: {"delegates": list(people)}}}
    with pytest.raises(SituationParsingError, match="at most 2 delegates") as error:
        SimulationBuilder().build_from_entities(system, {"persons": people, **explicit})
    with pytest.raises(SituationParsingError) as implicit:
        SimulationBuilder().build_from_entities(system, {"persons": people, **groups})
    assert implicit.value.error == error.value.error


def test_reused_axes_count_delegates_per_committee() -> None:
    committee = build_entity(
        "committee",
        "committees",
        "Committee",
        roles=[{"key": "delegate", "plural": "delegates", "max": 2}],
    )
    system = TaxBenefitSystem([entities.Person, committee])
    system.add_variable(salary)
    builder = SimulationBuilder()
    builder.set_default_period("2018-11")
    people = {"a": {}}
    ids = builder.add_person_entity(system.person_entity, people)
    builder.add_group_entity("persons", ids, system.group_entities[0], {"c": {}})
    builder.register_variable("salary", system.person_entity)
    builder.add_parallel_axis({"name": "salary", "count": 3, "min": 0, "max": 3000})
    builder.expand_axes()

    simulation = builder.build_from_dict(
        system, {"persons": people, "committees": {"c": {}}}
    )
    committees = simulation.populations["committee"]
    assert isinstance(committees, GroupPopulation)
    assert simulation.persons.count == committees.count == 3
    np.testing.assert_array_equal(committees.members_entity_id, [0, 1, 2])
    assert [role.key for role in np.asarray(committees.members_role)] == [
        "delegate"
    ] * 3
    np.testing.assert_array_equal(
        simulation.get_array("salary", NOVEMBER_2018), [0, 1500, 3000]
    )


def test_ids_stay_unique_in_a_sweep(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    axis = {"count": 11, "name": "salary", "min": 0, "max": 100, "period": "2018-11"}
    situation = {
        "persons": {"2": {}, "3": {}, "1": {}},
        "households": {"11": {"parents": ["2"]}, "12": {"parents": ["3"]}},
        "axes": [[axis]],
    }
    simulation_builder = SimulationBuilder()
    simulation_builder.build_from_dict(tax_benefit_system, situation)
    household_ids = simulation_builder.get_ids("households")
    assert household_ids[:4] == ["11_0", "12_0", "1_0", "11_1"]
    assert len(set(household_ids)) == 33
    # Ids that can't clash look the same as before.
    assert simulation_builder.get_ids("persons")[:4] == ["20", "30", "10", "21"]


def test_two_households_that_list_nobody_stay_empty(tax_benefit_system):
    situation = {
        "persons": {"Alicia": {}, "Bob": {}},
        "households": {"house": {"rent": {"2018-11": 300}}, "flat": {}},
    }
    simulation_builder = SimulationBuilder()
    simulation = simulation_builder.build_from_dict(tax_benefit_system, situation)
    assert simulation_builder.get_ids("households") == [
        "house",
        "flat",
        "Alicia",
        "Bob",
    ]
    assert simulation_builder.get_memberships("households") == [2, 3]
    assert simulation.get_array("rent", NOVEMBER_2018) == pytest.approx([300, 0] * 2)


def test_a_person_whose_id_is_a_number_gets_their_own_household(households):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_group_entity(
        "persons", ["Alicia", 2], households, {"house": {"parents": ["Alicia"]}}
    )
    assert simulation_builder.get_memberships("households") == [0, 1]
    assert simulation_builder.get_ids("households") == ["house", 2]
