import copy
import datetime
from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from policyengine_core import periods, tools
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    entities,
    situation_examples,
)
from policyengine_core.country_template.reforms.add_new_tax import (
    add_new_tax,
    has_car,
    new_tax,
)
from policyengine_core.country_template.variables import income
from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.enums import Enum
from policyengine_core.errors import SituationParsingError
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools import test_runner
from policyengine_core.tools.test_runner import _get_tax_benefit_system
from policyengine_core.variables import Variable


@pytest.fixture
def int_variable(persons):
    class intvar(Variable):
        definition_period = periods.ETERNITY
        value_type = int
        entity = persons
        label = "int variable"

        def __init__(self):
            super().__init__()

    return intvar()


@pytest.fixture
def date_variable(persons):
    class datevar(Variable):
        definition_period = periods.ETERNITY
        value_type = datetime.date
        entity = persons
        label = "date variable"

        def __init__(self):
            super().__init__()

    return datevar()


@pytest.fixture
def enum_variable():
    class TestEnum(Variable):
        definition_period = periods.ETERNITY
        value_type = Enum
        dtype = "O"
        default_value = "0"
        is_neutralized = False
        set_input = None
        possible_values = Enum("foo", "bar")
        name = "enum"
        label = "enum variable"

        def __init__(self):
            pass

    return TestEnum()


def test_build_default_simulation(tax_benefit_system):
    one_person_simulation = SimulationBuilder().build_default_simulation(
        tax_benefit_system, 1
    )
    assert one_person_simulation.persons.count == 1
    assert one_person_simulation.household.count == 1
    assert one_person_simulation.household.members_entity_id == [0]
    assert (
        one_person_simulation.household.members_role == entities.Household.FIRST_PARENT
    )

    several_persons_simulation = SimulationBuilder().build_default_simulation(
        tax_benefit_system, 4
    )
    assert several_persons_simulation.persons.count == 4
    assert several_persons_simulation.household.count == 4
    assert (
        several_persons_simulation.household.members_entity_id == [0, 1, 2, 3]
    ).all()
    assert (
        several_persons_simulation.household.members_role
        == entities.Household.FIRST_PARENT
    ).all()


@pytest.mark.parametrize(
    "count",
    [
        2.5,
        2.0,
        np.float64(2.0),
        np.float32(1.0),
        np.array(2.0),
        np.True_,
        "2",
        None,
        Decimal(2),
        Fraction(2),
    ],
    ids=repr,
)
def test_build_default_simulation_refuses_a_count_that_is_not_an_integer(
    tax_benefit_system, count
):
    # ``range(count)`` refused these when building. ``np.arange`` took the
    # floats, and the simulation then failed in ``sum`` or ``calculate``.
    with pytest.raises(TypeError):
        range(count)
    with pytest.raises(TypeError, match="cannot be interpreted as an integer|index"):
        SimulationBuilder().build_default_simulation(tax_benefit_system, count)


def test_build_from_dict_refuses_to_resize_a_cached_simulation(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    simulation = builder.build_from_variables(
        tax_benefit_system, {"salary": {"2022-01": [1_000] * 10}}
    )
    tax = np.asarray(simulation.calculate("income_tax", month))
    np.testing.assert_allclose(tax, [150] * 10)

    situation = {"persons": {"Alicia": {"salary": {"2022-01": 3_000}}}}
    with pytest.raises(ValueError, match=r"persons from 10 to 1.*new simulation"):
        builder.build_from_dict(tax_benefit_system, situation, simulation=simulation)

    assert simulation.persons.count == 10
    np.testing.assert_array_equal(simulation.get_array("salary", month), [1_000] * 10)
    assert simulation.calculate("income_tax", month) is tax


def test_build_from_variables_allows_resizing_only_before_the_first_input(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    simulation = builder.build_default_simulation(tax_benefit_system, count=2)
    assert not simulation.get_known_periods("salary")
    builder.build_from_variables(
        tax_benefit_system, {"salary": {"2022-01": [1_000]}}, simulation=simulation
    )
    simulation.set_input("age", month, [70])
    builder.build_from_variables(
        tax_benefit_system, {"salary": {"2022-01": [2_000]}}, simulation=simulation
    )
    np.testing.assert_array_equal(simulation.get_array("age", month), [70])

    with pytest.raises(ValueError, match=r"persons from 1 to 2.*new simulation"):
        builder.build_from_variables(
            tax_benefit_system, {"salary": {"2022-01": [0, 0]}}, simulation=simulation
        )
    assert simulation.persons.count == 1
    np.testing.assert_array_equal(simulation.get_array("salary", month), [2_000])


def test_build_from_entities_checks_households_before_writing_people(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    simulation = builder.build_default_simulation(tax_benefit_system, count=2)
    simulation.set_input("salary", month, [100, 200])
    situation = {
        "persons": {"Alicia": {"salary": {"2022-01": 300}}, "Javier": {}},
        "households": {"home": {"parents": ["Alicia", "Javier"]}},
    }
    with pytest.raises(ValueError, match=r"households from 2 to 1.*new simulation"):
        builder.build_from_entities(
            tax_benefit_system, situation, simulation=simulation
        )

    np.testing.assert_array_equal(simulation.persons.ids, [0, 1])
    np.testing.assert_array_equal(simulation.get_array("salary", month), [100, 200])
    assert simulation.populations["household"].count == 2

    retry = {
        "persons": {"Alicia": {"age": 35}, "Javier": {"age": 40}},
        "households": {
            "first": {"parents": ["Alicia"]},
            "second": {"parents": ["Javier"]},
        },
    }
    builder.build_from_entities(tax_benefit_system, retry, simulation=simulation)
    np.testing.assert_array_equal(simulation.get_array("age", month), [35, 40])
    np.testing.assert_allclose(
        np.asarray(simulation.calculate("income_tax", month)), [15, 30]
    )
    np.testing.assert_array_equal(simulation.get_array("salary", month), [100, 200])


def test_variable_inputs_cannot_split_a_household_with_a_stored_result(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    simulation = builder.build_from_entities(
        tax_benefit_system, {"persons": {"Alicia": {}, "Javier": {}}}
    )
    simulation.get_holder("rent").put_in_cache(np.array([800]), month, derived=True)

    with pytest.raises(ValueError, match=r"households from 1 to 2.*new simulation"):
        builder.build_from_dict(
            tax_benefit_system, {"salary": {"2022-01": [0, 0]}}, simulation=simulation
        )
    assert simulation.persons.ids == ["Alicia", "Javier"]
    assert simulation.populations["household"].count == 1


def test_axis_expansion_cannot_resize_a_simulation_with_only_a_cached_result(
    tax_benefit_system: TaxBenefitSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    simulation = builder.build_default_simulation(tax_benefit_system)
    # Keep the result in the fast cache alone.
    monkeypatch.setattr(tax_benefit_system, "cache_blacklist", ["salary"])
    simulation.opt_out_cache = True
    salary = simulation.calculate("salary", month)
    assert not simulation.get_known_periods("salary")

    axis = {"name": "salary", "period": "2022-01", "min": 0, "max": 100, "count": 2}
    situation = {"persons": {"Alicia": {}}, "axes": [[axis]]}
    with pytest.raises(ValueError, match=r"persons from 1 to 2.*new simulation"):
        builder.build_from_dict(tax_benefit_system, situation, simulation=simulation)
    assert simulation.calculate("salary", month) is salary

    builder.build_from_dict(
        tax_benefit_system, {"persons": {"Alicia": {}}}, simulation=simulation
    )
    assert simulation.persons.count == 1
    assert simulation.persons.ids == ["Alicia"]


@pytest.mark.parametrize("stage", ["add_person_entity", "add_variable_value"])
def test_build_keeps_staged_salary(
    tax_benefit_system: TaxBenefitSystem, stage: str
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    person = tax_benefit_system.person_entity
    situation = {"persons": {"Alicia": {"age": 35}}}
    if stage == "add_person_entity":
        builder.add_person_entity(person, {"Alicia": {"salary": 3_000}})
        simulation = builder.build_from_entities(tax_benefit_system, situation)
    else:
        builder.add_person_entity(person, {"Alicia": {}})
        salary = tax_benefit_system.get_variable("salary")
        builder.add_variable_value(person, salary, 0, "Alicia", month, 3_000)
        simulation = builder.build_from_dict(tax_benefit_system, situation)

    np.testing.assert_array_equal(simulation.get_array("salary", month), [3_000])
    np.testing.assert_array_equal(simulation.get_array("age", month), [35])
    np.testing.assert_allclose(
        np.asarray(simulation.calculate("income_tax", month)), [450]
    )


def test_build_from_dict_keeps_expanded_axes(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    person = tax_benefit_system.person_entity
    ids = builder.add_person_entity(person, {"Alicia": {}})
    builder.add_default_group_entity(ids, tax_benefit_system.group_entities[0])
    builder.register_variable("salary", person)
    builder.register_variable("pension", person)
    builder.add_parallel_axis({"name": "salary", "count": 3, "min": 0, "max": 3_000})
    builder.add_perpendicular_axis(
        {"name": "pension", "count": 2, "min": 0, "max": 2_000}
    )
    builder.expand_axes()

    simulation = builder.build_from_dict(
        tax_benefit_system, {"persons": {"Alicia": {}}}
    )

    assert simulation.persons.count == 6
    assert simulation.populations["household"].count == 6
    np.testing.assert_array_equal(
        simulation.get_array("salary", month), [0, 1_500, 3_000, 0, 1_500, 3_000]
    )
    np.testing.assert_array_equal(
        simulation.get_array("pension", month), [0, 0, 0, 2_000, 2_000, 2_000]
    )


def test_refused_resize_keeps_declared_populations(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    builder.create_entities(tax_benefit_system)
    builder.declare_person_entity("person", [77])
    household = builder.declare_entity("household", [80])
    assert isinstance(household, GroupPopulation)
    builder.join_with_persons(household, [80], np.array([0]))
    simulation = builder.build(tax_benefit_system)
    simulation.set_input("salary", month, [100])

    with pytest.raises(ValueError, match=r"persons from 1 to 2.*new simulation"):
        builder.build_from_entities(
            tax_benefit_system, {"persons": {"Alicia": {}, "Javier": {}}}, simulation
        )

    np.testing.assert_array_equal(simulation.persons.ids, [77])
    np.testing.assert_array_equal(simulation.populations["household"].ids, [80])
    np.testing.assert_array_equal(simulation.get_array("salary", month), [100])
    np.testing.assert_array_equal(builder.nb_persons("household"), [1])
    rebuilt = builder.build(tax_benefit_system)
    assert rebuilt.persons is simulation.persons
    assert rebuilt.populations["household"] is household
    np.testing.assert_array_equal(rebuilt.persons.ids, [77])
    np.testing.assert_array_equal(rebuilt.populations["household"].ids, [80])
    np.testing.assert_array_equal(rebuilt.get_array("salary", month), [100])


def test_parse_error_restores_salary_from_previous_build(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    builder.build_from_entities(
        tax_benefit_system, {"persons": {"Alicia": {"salary": 3_000}}}
    )

    with pytest.raises(SituationParsingError, match="unknown_variable"):
        builder.build_from_dict(
            tax_benefit_system,
            {"persons": {"Alicia": {"salary": 4_000, "unknown_variable": 1}}},
        )

    np.testing.assert_array_equal(builder.get_input("salary", str(month)), [3_000])
    retry = builder.build_from_entities(
        tax_benefit_system, {"persons": {"Alicia": {"age": 35}}}
    )
    np.testing.assert_array_equal(retry.get_array("salary", month), [3_000])


def test_resize_checks_the_original_simulation_after_rebuilding(
    tax_benefit_system: TaxBenefitSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    monkeypatch.setattr(tax_benefit_system, "cache_blacklist", ["salary", "income_tax"])
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    builder.create_entities(tax_benefit_system)
    builder.declare_person_entity("person", [77])
    household = builder.declare_entity("household", [80])
    assert isinstance(household, GroupPopulation)
    builder.join_with_persons(household, [80], np.array([0]))
    simulation = builder.build(tax_benefit_system)
    simulation.opt_out_cache = True
    tax = simulation.calculate("income_tax", month)
    assert not simulation.get_known_periods("salary")
    assert not simulation.get_known_periods("income_tax")

    update = {"persons": {"Alicia": {"salary": 100}, "Javier": {"salary": 200}}}
    with pytest.raises(ValueError, match=r"persons from 1 to 2.*new simulation"):
        builder.build_from_entities(tax_benefit_system, update, simulation)
    rebuilt = builder.build(tax_benefit_system)
    assert rebuilt.persons is simulation.persons
    with pytest.raises(ValueError, match=r"persons from 1 to 2.*new simulation"):
        builder.build_from_entities(tax_benefit_system, update, simulation)

    assert simulation.persons.count == 1
    np.testing.assert_array_equal(simulation.persons.ids, [77])
    assert simulation.calculate("income_tax", month) is tax
    np.testing.assert_array_equal(tax, [0])


@pytest.mark.parametrize("dated", [False, True])
def test_refused_resize_cannot_change_a_salary_from_the_builder_buffer(
    tax_benefit_system: TaxBenefitSystem, *, dated: bool
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    builder.add_person_entity(
        tax_benefit_system.person_entity, {"Alicia": {"salary": 100}}
    )
    buffered = builder.get_input("salary", str(month))
    assert isinstance(buffered, np.ndarray)
    simulation = builder.build_from_variables(
        tax_benefit_system, {"salary": {str(month): buffered} if dated else buffered}
    )
    holder = simulation.get_holder("salary")
    assert not np.shares_memory(buffered, holder.get_array(month))

    update = {"persons": {"Alicia": {"salary": 300}, "Javier": {}}}
    with pytest.raises(ValueError, match=r"persons from 1 to 2.*new simulation"):
        builder.build_from_entities(tax_benefit_system, update, simulation)
    np.testing.assert_array_equal(holder.get_array(month), [100])

    builder.build_from_variables(tax_benefit_system, {"age": [35]}, simulation)
    np.testing.assert_array_equal(simulation.get_array("age", month), [35])
    np.testing.assert_allclose(
        np.asarray(simulation.calculate("income_tax", month)), [15]
    )


def test_builder_ignores_groups_from_a_previous_system(
    tax_benefit_system: TaxBenefitSystem,
) -> None:
    month = periods.period("2022-01")
    assert month is not None
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    builder.build_from_dict(tax_benefit_system, {"persons": {"Alicia": {}}})

    people_only = TaxBenefitSystem([entities.Person])
    people_only.add_variable(income.salary)
    simulation = builder.build_from_dict(
        people_only, {"persons": {"Javier": {"salary": 3_000}}}
    )

    assert simulation.persons.ids == ["Javier"]
    np.testing.assert_array_equal(simulation.get_array("salary", month), [3_000])


def test_explicit_singular_entities(tax_benefit_system):
    assert SimulationBuilder().explicit_singular_entities(
        tax_benefit_system,
        {"persons": {"Javier": {}}, "household": {"parents": ["Javier"]}},
    ) == {
        "persons": {"Javier": {}},
        "households": {"household": {"parents": ["Javier"]}},
    }


def test_country_preprocessing_preserves_caller_input(tax_benefit_system, monkeypatch):
    seen_periods = []

    def preprocess(situation, default_period):
        seen_periods.append(default_period)
        situation.setdefault(
            "households", {"inferred": {"parents": ["Alicia", "Javier"]}}
        )
        return situation

    monkeypatch.setattr(tax_benefit_system, "preprocess_situation", preprocess)
    situation = {"persons": {"Alicia": {}, "Javier": {}}}
    original = copy.deepcopy(situation)
    builder = SimulationBuilder()
    builder.set_default_period("2024-01")
    inferred = builder.build_from_dict(tax_benefit_system, situation)
    assert list(inferred.household.ids) == ["inferred"]
    assert situation == original
    assert seen_periods == ["2024-01"]

    # Singular aliases are expanded before the hook, so it sees the caller's
    # household and keeps it.
    explicit = builder.build_from_dict(
        tax_benefit_system,
        {**situation, "household": {"parents": ["Alicia", "Javier"]}},
    )
    assert list(explicit.household.ids) == ["household"]

    # Variable-only construction does not run entity preprocessing.
    calls = len(seen_periods)
    builder.build_from_dict(tax_benefit_system, {"salary": {"2024-01": 100}})
    assert len(seen_periods) == calls


def test_country_preprocessing_receives_axes(tax_benefit_system, monkeypatch):
    seen = []

    def preprocess(situation, default_period):
        seen.append(situation.get("axes"))
        return situation

    monkeypatch.setattr(tax_benefit_system, "preprocess_situation", preprocess)
    axes = [
        [{"name": "salary", "min": 0, "max": 2_000, "count": 3, "period": "2024-01"}]
    ]
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system,
        {
            "persons": {"Alicia": {}},
            "households": {"home": {"parents": ["Alicia"]}},
            "axes": axes,
        },
    )
    assert seen == [axes]
    assert simulation.persons.count == 3


def test_datasets_do_not_run_country_preprocessing(tax_benefit_system, monkeypatch):
    calls = []

    def preprocess(situation, default_period):
        calls.append(situation)
        return situation

    monkeypatch.setattr(tax_benefit_system, "preprocess_situation", preprocess)
    dataframe = pd.DataFrame({"person_id": [0, 1, 2], "household_id": [7, 7, 9]})
    simulation = Simulation(
        tax_benefit_system=tax_benefit_system,
        dataset=Dataset.from_dataframe(dataframe, "2024"),
    )
    assert simulation.populations["household"].members_entity_id.tolist() == [
        0,
        0,
        1,
    ]
    assert calls == []


def test_country_preprocessing_applies_to_simulation_api(
    tax_benefit_system, monkeypatch
):
    def preprocess(situation, default_period):
        situation["households"] = {
            name: {"parents": [name]} for name in situation["persons"]
        }
        return situation

    monkeypatch.setattr(tax_benefit_system, "preprocess_situation", preprocess)
    simulation = Simulation(
        tax_benefit_system=tax_benefit_system,
        situation={"persons": {"Alicia": {}, "Javier": {}}},
    )
    assert simulation.household.members_entity_id.tolist() == [0, 1]


class _PreprocessingTaxBenefitSystem(CountryTaxBenefitSystem):
    def preprocess_situation(self, situation, default_period=None):
        situation.setdefault("households", {"inferred": {"parents": ["Alicia"]}})
        return situation


class _NoOpReform(Reform):
    def apply(self):
        pass


def test_reforms_run_the_country_systems_hook():
    # Reform inherits TaxBenefitSystem's no-op hook, so a reform, including
    # the one the YAML runner builds for inline parameters, must run the
    # country system's hook.
    baseline = _PreprocessingTaxBenefitSystem()
    for system in (
        _NoOpReform(baseline),
        _NoOpReform(_NoOpReform(baseline)),
        _get_tax_benefit_system(baseline, [_NoOpReform], []),
    ):
        simulation = SimulationBuilder().build_from_dict(
            system, {"persons": {"Alicia": {}}}
        )
        assert list(simulation.household.ids) == ["inferred"]


class _RateReadingTaxBenefitSystem(CountryTaxBenefitSystem):
    def preprocess_situation(self, situation, default_period=None):
        rate = self.parameters("2024-01-01").taxes.income_tax_rate
        situation.setdefault("households", {f"rate {rate}": {"parents": ["Alicia"]}})
        return situation


class _RateReform(Reform):
    def apply(self):
        def modify(parameters):
            parameters.taxes.income_tax_rate.update(
                period=periods.period("year:2015:20"), value=0.99
            )
            return parameters

        self.modify_parameters(modify)


def test_reform_runs_the_country_hook_with_the_reformed_system():
    # The hook reads parameters through the system it is given, so under a
    # reform it sees the reform's value, not the baseline's 0.15.
    baseline = _RateReadingTaxBenefitSystem()
    for system, expected in (
        (baseline, "rate 0.15"),
        (_RateReform(baseline), "rate 0.99"),
        (_get_tax_benefit_system(baseline, [_RateReform], []), "rate 0.99"),
    ):
        simulation = SimulationBuilder().build_from_dict(
            system, {"persons": {"Alicia": {}}}
        )
        assert list(simulation.household.ids) == [expected]


def test_country_preprocessing_must_return_a_dict(tax_benefit_system, monkeypatch):
    monkeypatch.setattr(
        tax_benefit_system,
        "preprocess_situation",
        lambda situation, default_period: None,
    )
    with pytest.raises(TypeError, match="preprocess_situation must return a dict"):
        SimulationBuilder().build_from_dict(
            tax_benefit_system, {"persons": {"Alicia": {}}}
        )


def test_add_person_entity(persons):
    persons_json = {"Alicia": {"salary": {}}, "Javier": {}}
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, persons_json)
    assert simulation_builder.get_count("persons") == 2
    assert simulation_builder.get_ids("persons") == ["Alicia", "Javier"]


def test_numeric_ids(persons):
    persons_json = {1: {"salary": {}}, 2: {}}
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, persons_json)
    assert simulation_builder.get_count("persons") == 2
    assert simulation_builder.get_ids("persons") == ["1", "2"]


def test_add_person_entity_with_values(persons):
    persons_json = {"Alicia": {"salary": {"2018-11": 3000}}, "Javier": {}}
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, persons_json)
    tools.assert_near(simulation_builder.get_input("salary", "2018-11"), [3000, 0])


def test_add_person_values_with_default_period(persons):
    persons_json = {"Alicia": {"salary": 3000}, "Javier": {}}
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("2018-11")
    simulation_builder.add_person_entity(persons, persons_json)
    tools.assert_near(simulation_builder.get_input("salary", "2018-11"), [3000, 0])


def test_add_person_values_with_default_period_old_syntax(persons):
    persons_json = {"Alicia": {"salary": 3000}, "Javier": {}}
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("month:2018-11")
    simulation_builder.add_person_entity(persons, persons_json)
    tools.assert_near(simulation_builder.get_input("salary", "2018-11"), [3000, 0])


def test_add_group_entity(households):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_group_entity(
        "persons",
        ["Alicia", "Javier", "Sarah", "Tom"],
        households,
        {
            "Household_1": {"parents": ["Alicia", "Javier"]},
            "Household_2": {"parents": ["Tom"], "children": ["Sarah"]},
        },
    )
    assert simulation_builder.get_count("households") == 2
    assert simulation_builder.get_ids("households") == [
        "Household_1",
        "Household_2",
    ]
    assert simulation_builder.get_memberships("households") == [0, 0, 1, 1]
    assert [role.key for role in simulation_builder.get_roles("households")] == [
        "parent",
        "parent",
        "child",
        "parent",
    ]


def test_add_group_entity_loose_syntax(households):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_group_entity(
        "persons",
        ["Alicia", "Javier", "Sarah", "1"],
        households,
        {
            "Household_1": {"parents": ["Alicia", "Javier"]},
            "Household_2": {"parents": 1, "children": "Sarah"},
        },
    )
    assert simulation_builder.get_count("households") == 2
    assert simulation_builder.get_ids("households") == [
        "Household_1",
        "Household_2",
    ]
    assert simulation_builder.get_memberships("households") == [0, 0, 1, 1]
    assert [role.key for role in simulation_builder.get_roles("households")] == [
        "parent",
        "parent",
        "child",
        "parent",
    ]


def test_add_variable_value(persons):
    salary = persons.get_variable("salary")
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    simulation_builder.add_variable_value(
        persons, salary, instance_index, "Alicia", "2018-11", 3000
    )
    input_array = simulation_builder.get_input("salary", "2018-11")
    assert input_array[instance_index] == pytest.approx(3000)


def test_add_variable_value_as_expression(persons):
    salary = persons.get_variable("salary")
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    simulation_builder.add_variable_value(
        persons, salary, instance_index, "Alicia", "2018-11", "3 * 1000"
    )
    input_array = simulation_builder.get_input("salary", "2018-11")
    assert input_array[instance_index] == pytest.approx(3000)


def test_fail_on_wrong_data(persons):
    salary = persons.get_variable("salary")
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    with pytest.raises(SituationParsingError) as excinfo:
        simulation_builder.add_variable_value(
            persons, salary, instance_index, "Alicia", "2018-11", "alicia"
        )
    assert excinfo.value.error == {
        "persons": {
            "Alicia": {
                "salary": {
                    "2018-11": "Can't deal with value: expected type number, received 'alicia'."
                }
            }
        }
    }


@pytest.mark.parametrize("dated", [True, False])
def test_a_countrys_own_step_sees_true_and_false(
    tax_benefit_system: CountryTaxBenefitSystem,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dated: bool,
) -> None:
    system = add_new_tax(tax_benefit_system)
    seen = []

    def record(situation: dict, _default_period: str | None) -> dict:
        seen.extend(person["has_car"] for person in situation["persons"].values())
        return situation

    monkeypatch.setattr(system, "preprocess_situation", record)
    people = {
        f"person {text!r}": {"has_car": {"2024-01": text} if dated else text}
        for text in ("false", b" TRUE ", "maybe")
    }
    original = copy.deepcopy(people)
    builder = SimulationBuilder()
    builder.set_default_period("2024-01")
    with pytest.raises(SituationParsingError, match="maybe"):
        builder.build_from_dict(system, {"persons": people})

    read = [False, True, "maybe"]
    assert seen == ([{"2024-01": value} for value in read] if dated else read)
    assert people == original


@pytest.mark.parametrize(
    "situation",
    [
        {"has_car": {"2024-01": ["false", "true"]}},
        {
            "persons": {
                "Alicia": {"has_car": {"2024-01": "false"}},
                "Bob": {"has_car": {"2024-01": "true"}},
            }
        },
    ],
)
def test_boolean_text_in_situations(
    tax_benefit_system: CountryTaxBenefitSystem, situation: dict
) -> None:
    january = periods.period("2024-01")
    assert january is not None
    original = copy.deepcopy(situation)
    simulation = SimulationBuilder().build_from_dict(
        add_new_tax(tax_benefit_system), situation
    )
    np.testing.assert_array_equal(
        simulation.get_array("has_car", january), [False, True]
    )
    assert situation == original


def test_flat_boolean_bytes_describe_one_person(
    tax_benefit_system: CountryTaxBenefitSystem,
) -> None:
    january = periods.period("2024-01")
    assert january is not None
    builder = SimulationBuilder()
    builder.set_default_period("2024-01")
    simulation = builder.build_from_dict(
        add_new_tax(tax_benefit_system), {"has_car": b" FaLsE "}
    )
    np.testing.assert_array_equal(simulation.get_array("has_car", january), [False])


@pytest.mark.parametrize("value", ["maybe", "", " ", b"no"])
def test_boolean_text_reports_person_and_period(
    tax_benefit_system: CountryTaxBenefitSystem, value: str | bytes
) -> None:
    situation = {"persons": {"Alicia": {"has_car": {"2024-01": value}}}}
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(add_new_tax(tax_benefit_system), situation)
    message = error.value.error["persons"]["Alicia"]["has_car"]["2024-01"]
    assert "has_car" in message
    assert "2024-01" in message
    assert repr(value) in message
    assert "true or false" in message


@pytest.mark.parametrize("dated", [True, False])
def test_flat_boolean_text_reports_period_before_storing_any_input(
    tax_benefit_system: CountryTaxBenefitSystem, *, dated: bool
) -> None:
    system = add_new_tax(tax_benefit_system)
    builder = SimulationBuilder()
    builder.set_default_period("2024-01")
    simulation = builder.build_default_simulation(system, 2)
    flags = np.array(["true", "maybe"], dtype=object)
    situation = {
        "salary": {"2024-01": [10, 20]},
        "has_car": {"2024-01": flags} if dated else flags,
    }
    with pytest.raises(SituationParsingError) as error:
        builder.build_from_dict(system, situation, simulation)
    message = error.value.error["has_car"]["2024-01"]
    assert "has_car" in message
    assert "2024-01" in message
    assert "maybe" in message
    assert "true or false" in message
    assert flags.tolist() == ["true", "maybe"]
    assert not simulation._user_input_keys
    assert simulation.start_instant is None


def test_fail_on_ill_formed_expression(persons):
    salary = persons.get_variable("salary")
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    with pytest.raises(SituationParsingError) as excinfo:
        simulation_builder.add_variable_value(
            persons, salary, instance_index, "Alicia", "2018-11", "2 * / 1000"
        )
    assert excinfo.value.error == {
        "persons": {
            "Alicia": {
                "salary": {
                    "2018-11": "I couldn't understand '2 * / 1000' as a value for 'salary'"
                }
            }
        }
    }


@pytest.mark.parametrize("amount_type", [int, float])
@pytest.mark.parametrize("expression", ["1/0", "2**64"])
def test_situation_reports_arithmetic_errors_in_numeric_expressions(
    amount_type, expression
):
    class Amount(Variable):
        entity = entities.Person
        definition_period = periods.MONTH
        value_type = amount_type
        label = "Amount"

    system = TaxBenefitSystem([entities.Person])
    system.add_variable(Amount)
    month = "2024-01"

    def situation(alicia, javier):
        return {
            "persons": {
                "Alicia": {"Amount": {month: alicia}},
                "Javier": {"Amount": {month: javier}},
            }
        }

    simulation = SimulationBuilder().build_from_dict(system, situation("3+4", 9))
    january = periods.period(month)
    assert january is not None
    np.testing.assert_array_equal(simulation.calculate("Amount", january), [7, 9])

    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(
            system, situation("2+3", expression), simulation=simulation
        )
    assert expression in error.value.error["persons"]["Javier"]["Amount"][month]
    np.testing.assert_array_equal(simulation.get_array("Amount", january), [7, 9])


def test_numeric_expression_preserves_unrelated_errors(int_variable, monkeypatch):
    failure = RuntimeError("unexpected evaluator failure")

    def fail_evaluation(expression):
        raise failure

    monkeypatch.setattr(tools, "eval_expression", fail_evaluation)
    with pytest.raises(RuntimeError, match="unexpected evaluator failure") as error:
        int_variable.check_set_value("1+1")
    assert error.value is failure


def test_fail_on_integer_overflow(persons, int_variable):
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    with pytest.raises(SituationParsingError) as excinfo:
        simulation_builder.add_variable_value(
            persons,
            int_variable,
            instance_index,
            "Alicia",
            "2018-11",
            9223372036854775808,
        )
    assert excinfo.value.error == {
        "persons": {
            "Alicia": {
                "intvar": {
                    "2018-11": "Can't deal with value: '9223372036854775808', it's too large for type 'integer'."
                }
            }
        }
    }


def test_fail_on_date_parsing(persons, date_variable):
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    with pytest.raises(SituationParsingError) as excinfo:
        simulation_builder.add_variable_value(
            persons,
            date_variable,
            instance_index,
            "Alicia",
            "2018-11",
            "2019-02-30",
        )
    assert excinfo.value.error == {
        "persons": {
            "Alicia": {"datevar": {"2018-11": "Can't deal with date: '2019-02-30'."}}
        }
    }


def test_add_unknown_enum_variable_value(persons, enum_variable):
    instance_index = 0
    simulation_builder = SimulationBuilder()
    simulation_builder.entity_counts["persons"] = 1
    with pytest.raises(SituationParsingError):
        simulation_builder.add_variable_value(
            persons, enum_variable, instance_index, "Alicia", "2018-11", "baz"
        )


def test_finalize_person_entity(persons):
    persons_json = {"Alicia": {"salary": {"2018-11": 3000}}, "Javier": {}}
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, persons_json)
    population = Population(persons)
    simulation_builder.finalize_variables_init(population)
    tools.assert_near(population.get_holder("salary").get_array("2018-11"), [3000, 0])
    assert population.count == 2
    assert population.ids == ["Alicia", "Javier"]


def test_canonicalize_period_keys(persons):
    persons_json = {"Alicia": {"salary": {"year:2018-01": 100}}}
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, persons_json)
    population = Population(persons)
    simulation_builder.finalize_variables_init(population)
    tools.assert_near(population.get_holder("salary").get_array("2018-12"), [100])


def test_finalize_households(tax_benefit_system):
    simulation = Simulation(
        tax_benefit_system, tax_benefit_system.instantiate_entities()
    )
    simulation_builder = SimulationBuilder()
    simulation_builder.add_group_entity(
        "persons",
        ["Alicia", "Javier", "Sarah", "Tom"],
        simulation.household.entity,
        {
            "Household_1": {"parents": ["Alicia", "Javier"]},
            "Household_2": {"parents": ["Tom"], "children": ["Sarah"]},
        },
    )
    simulation_builder.finalize_variables_init(simulation.household)
    tools.assert_near(simulation.household.members_entity_id, [0, 0, 1, 1])
    tools.assert_near(
        simulation.persons.has_role(entities.Household.PARENT),
        [True, True, False, True],
    )


def test_check_persons_to_allocate():
    entity_plural = "familles"
    persons_plural = "individus"
    person_id = "Alicia"
    entity_id = "famille1"
    role_id = "parents"
    persons_to_allocate = ["Alicia"]
    persons_ids = ["Alicia"]
    index = 0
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
                "parents": "Unexpected value: Alicia. Alicia has been declared in famille1 parents, but has not been declared in individus."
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
    assert simulation.household.count == 1
    parents_in_households = simulation.household.nb_persons(
        role=entities.Household.PARENT
    )
    assert parents_in_households.tolist() == [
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
    assert simulation.household.count == 2
    parents_in_households = simulation.household.nb_persons(
        role=entities.Household.PARENT
    )
    assert parents_in_households.tolist() == [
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
    maximum = household.max(simulation.calculate("salary", january))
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


def test_nb_persons_in_households(tax_benefit_system):
    persons_ids: Iterable = [2, 0, 1, 4, 3]
    households_ids: Iterable = ["c", "a", "b"]
    persons_households: Iterable = ["c", "a", "a", "b", "a"]

    simulation_builder = SimulationBuilder()
    simulation_builder.create_entities(tax_benefit_system)
    simulation_builder.declare_person_entity("person", persons_ids)
    household_instance = simulation_builder.declare_entity("household", households_ids)
    simulation_builder.join_with_persons(
        household_instance, persons_households, ["first_parent"] * 5
    )

    persons_in_households = simulation_builder.nb_persons("household")

    assert persons_in_households.tolist() == [1, 3, 1]


def test_nb_persons_no_role(tax_benefit_system):
    persons_ids: Iterable = [2, 0, 1, 4, 3]
    households_ids: Iterable = ["c", "a", "b"]
    persons_households: Iterable = ["c", "a", "a", "b", "a"]

    simulation_builder = SimulationBuilder()
    simulation_builder.create_entities(tax_benefit_system)
    simulation_builder.declare_person_entity("person", persons_ids)
    household_instance = simulation_builder.declare_entity("household", households_ids)

    simulation_builder.join_with_persons(
        household_instance, persons_households, ["first_parent"] * 5
    )
    parents_in_households = household_instance.nb_persons(
        role=entities.Household.PARENT
    )

    assert parents_in_households.tolist() == [
        1,
        3,
        1,
    ]  # household member default role is first_parent


def test_nb_persons_by_role(tax_benefit_system):
    persons_ids: Iterable = [2, 0, 1, 4, 3]
    households_ids: Iterable = ["c", "a", "b"]
    persons_households: Iterable = ["c", "a", "a", "b", "a"]
    persons_households_roles: Iterable = [
        "child",
        "first_parent",
        "second_parent",
        "first_parent",
        "child",
    ]

    simulation_builder = SimulationBuilder()
    simulation_builder.create_entities(tax_benefit_system)
    simulation_builder.declare_person_entity("person", persons_ids)
    household_instance = simulation_builder.declare_entity("household", households_ids)

    simulation_builder.join_with_persons(
        household_instance, persons_households, persons_households_roles
    )
    parents_in_households = household_instance.nb_persons(
        role=entities.Household.FIRST_PARENT
    )

    assert parents_in_households.tolist() == [0, 1, 1]


def test_integral_roles(tax_benefit_system):
    persons_ids: Iterable = [2, 0, 1, 4, 3]
    households_ids: Iterable = ["c", "a", "b"]
    persons_households: Iterable = ["c", "a", "a", "b", "a"]
    # Same roles as test_nb_persons_by_role
    persons_households_roles: Iterable = [2, 0, 1, 0, 2]

    simulation_builder = SimulationBuilder()
    simulation_builder.create_entities(tax_benefit_system)
    simulation_builder.declare_person_entity("person", persons_ids)
    household_instance = simulation_builder.declare_entity("household", households_ids)

    simulation_builder.join_with_persons(
        household_instance, persons_households, persons_households_roles
    )
    parents_in_households = household_instance.nb_persons(
        role=entities.Household.FIRST_PARENT
    )

    assert parents_in_households.tolist() == [0, 1, 1]


# Test Intégration


def test_from_person_variable_to_group(tax_benefit_system):
    persons_ids: Iterable = [2, 0, 1, 4, 3]
    households_ids: Iterable = ["c", "a", "b"]

    persons_households: Iterable = ["c", "a", "a", "b", "a"]

    persons_salaries: Iterable = [6000, 2000, 1000, 1500, 1500]
    households_rents = [1036.6667, 781.6667, 271.6667]

    period = "2018-12"

    simulation_builder = SimulationBuilder()
    simulation_builder.create_entities(tax_benefit_system)
    simulation_builder.declare_person_entity("person", persons_ids)

    household_instance = simulation_builder.declare_entity("household", households_ids)
    simulation_builder.join_with_persons(
        household_instance, persons_households, ["first_parent"] * 5
    )

    simulation = simulation_builder.build(tax_benefit_system)
    simulation.set_input("salary", period, persons_salaries)
    simulation.set_input("rent", period, households_rents)

    total_taxes = simulation.calculate("total_taxes", period)
    assert total_taxes == pytest.approx(households_rents)
    assert total_taxes / simulation.calculate("rent", period) == pytest.approx(1)


def test_simulation(tax_benefit_system):
    input_yaml = """
        salary:
            2016-10: 12000
    """

    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, test_runner.yaml.safe_load(input_yaml)
    )

    assert simulation.get_array("salary", "2016-10") == 12000
    simulation.calculate("income_tax", "2016-10")
    simulation.calculate("total_taxes", "2016-10")


MISSING_CAR = 'variable "has_car", as the input contains NaN values'
BAD_CAR = """variable "has_car": 'no' is not true, false, 1 or 0"""


@pytest.mark.parametrize(
    ("minimum", "maximum", "message"),
    [
        (0, np.nan, MISSING_CAR),
        (0, "no", BAD_CAR),
        (-np.inf, 1, MISSING_CAR),
    ],
)
def test_boolean_axis_rejects_invalid_values(
    isolated_tax_benefit_system: TaxBenefitSystem,
    minimum: float,
    maximum: float | str,
    message: str,
) -> None:
    isolated_tax_benefit_system.add_variable(has_car)
    axis = {
        "name": "has_car",
        "period": "2017-01",
        "min": minimum,
        "max": maximum,
        "count": 2,
    }
    with np.errstate(invalid="ignore"), pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_entities(
            isolated_tax_benefit_system, {"persons": {"Alex": {}}, "axes": [[axis]]}
        )
    assert message in error.value.error["axes"]["has_car"]


@pytest.mark.parametrize(
    ("flag", "message"), [("False", None), ("no", BAD_CAR), (None, MISSING_CAR)]
)
def test_boolean_axis_on_grid(
    isolated_tax_benefit_system: TaxBenefitSystem, flag: str | None, message: str | None
) -> None:
    isolated_tax_benefit_system.add_variables(has_car, new_tax)
    month = periods.period("2017-01")
    assert month is not None
    axes = [
        [{"name": "salary", "min": 1000, "max": 2000, "count": 2}],
        [{"name": "has_car", "min": flag, "max": flag, "count": 1}],
    ]
    situation = {"persons": {"Alex": {}}, "axes": axes}
    builder = SimulationBuilder()
    builder.set_default_period(str(month))
    if message:
        with pytest.raises(SituationParsingError) as error:
            builder.build_from_entities(isolated_tax_benefit_system, situation)
        assert message in error.value.error["axes"]["has_car"]
        return
    simulation = builder.build_from_entities(isolated_tax_benefit_system, situation)
    np.testing.assert_array_equal(
        simulation.get_array("has_car", month), [False, False]
    )
    np.testing.assert_array_equal(simulation.calculate("new_tax", month), [0, 0])


@pytest.mark.parametrize("spelling", ["month:2017-12:1", "2017-1", "2017-01"])
def test_boolean_axis_overrides_same_month(
    isolated_tax_benefit_system: TaxBenefitSystem, spelling: str
) -> None:
    isolated_tax_benefit_system.add_variables(has_car, new_tax)
    month = periods.period(spelling)
    assert month is not None
    alex = {"salary": {str(month): 1000}, "has_car": {str(month): True}}
    axis = {
        "name": "has_car",
        "period": spelling,
        "min": "False",
        "max": "False",
        "count": 1,
    }
    simulation = SimulationBuilder().build_from_entities(
        isolated_tax_benefit_system, {"persons": {"Alex": alex}, "axes": [[axis]]}
    )
    np.testing.assert_array_equal(simulation.get_array("has_car", month), [False])
    np.testing.assert_array_equal(simulation.calculate("new_tax", month), [0])


def test_boolean_axis_reads_boxed_text(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    isolated_tax_benefit_system.add_variable(has_car)
    month = periods.period("2017-12")
    assert month is not None
    flag = np.array("False")
    axis = {
        "name": "has_car",
        "period": str(month),
        "min": flag,
        "max": flag,
        "count": 1,
    }
    simulation = SimulationBuilder().build_from_entities(
        isolated_tax_benefit_system, {"persons": {"Alex": {}}, "axes": [[axis]]}
    )
    np.testing.assert_array_equal(simulation.get_array("has_car", month), [False])


def test_scalar_bytes_count_as_one_person(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    isolated_tax_benefit_system.add_variable(has_car)
    month = periods.period("2017-12")
    assert month is not None
    simulation = SimulationBuilder().build_from_variables(
        isolated_tax_benefit_system, {"has_car": {str(month): b"False"}}
    )
    assert simulation.persons.count == 1
    np.testing.assert_array_equal(simulation.get_array("has_car", month), [False])


def test_boolean_inputs_from_variables(isolated_tax_benefit_system):
    isolated_tax_benefit_system.add_variable(has_car)
    inputs = {
        "2017-01": [" FALSE ", "1", " 0 ", "TrUe"],
        "2017-02": [False, -3, "false", 0.5],
        "2017-03": np.array([0, -2, 0, 3]),
        "2017-04": np.array([0.0, -0.5, -0.0, 2.5]),
        "2017-05": np.array([False, True, False, True]),
    }
    simulation = SimulationBuilder().build_from_variables(
        isolated_tax_benefit_system, {"has_car": inputs}
    )
    for month in inputs:
        when = periods.period(month)
        assert when is not None
        np.testing.assert_array_equal(
            simulation.calculate("has_car", when), [False, True, False, True]
        )


def test_boolean_household_input_keeps_none_unspecified(isolated_tax_benefit_system):
    isolated_tax_benefit_system.add_variable(has_car)
    values = [None, "FaLSe", " 0 ", " true ", "1", 0, -2]
    people = {str(i): {"has_car": {"2017": value}} for i, value in enumerate(values)}
    simulation = SimulationBuilder().build_from_entities(
        isolated_tax_benefit_system, {"persons": people}
    )
    month = periods.period("2017-12")
    assert month is not None
    # The default for someone who did not give an answer is True.
    np.testing.assert_array_equal(
        simulation.calculate("has_car", month),
        [True, False, False, True, True, False, True],
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (np.nan, MISSING_CAR),
        ("no", BAD_CAR),
        ("", """variable "has_car": '' is not true, false, 1 or 0"""),
    ],
)
def test_boolean_household_error_names_input(
    isolated_tax_benefit_system, value, message
):
    isolated_tax_benefit_system.add_variable(has_car)
    situation = {"persons": {"Alex": {"has_car": {"2017-01": value}}}}
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_entities(isolated_tax_benefit_system, situation)
    detail = error.value.error["persons"]["Alex"]["has_car"]["2017-01"]
    assert message in detail


def test_vectorial_input(tax_benefit_system):
    input_yaml = """
        salary:
            2016-10: [12000, 20000]
    """

    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, test_runner.yaml.safe_load(input_yaml)
    )

    tools.assert_near(simulation.get_array("salary", "2016-10"), [12000, 20000])
    simulation.calculate("income_tax", "2016-10")
    simulation.calculate("total_taxes", "2016-10")


def test_fully_specified_entities(tax_benefit_system):
    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, situation_examples.couple
    )
    assert simulation.household.count == 1
    assert simulation.persons.count == 2


def test_single_entity_shortcut(tax_benefit_system):
    input_yaml = """
        persons:
          Alicia: {}
          Javier: {}
        household:
          parents: [Alicia, Javier]
    """

    simulation = SimulationBuilder().build_from_dict(
        tax_benefit_system, test_runner.yaml.safe_load(input_yaml)
    )
    assert simulation.household.count == 1


def test_order_preserved(tax_benefit_system):
    input_yaml = """
        persons:
          Javier: {}
          Alicia: {}
          Sarah: {}
          Tom: {}
        household:
          parents: [Alicia, Javier]
          children: [Tom, Sarah]
    """

    data = test_runner.yaml.safe_load(input_yaml)
    simulation = SimulationBuilder().build_from_dict(tax_benefit_system, data)

    assert simulation.persons.ids == ["Javier", "Alicia", "Sarah", "Tom"]


def test_inconsistent_input(tax_benefit_system):
    input_yaml = """
        salary:
            2016-10: [12000, 20000]
        income_tax:
            2016-10: [100, 200, 300]
    """
    with pytest.raises(ValueError) as error:
        SimulationBuilder().build_from_dict(
            tax_benefit_system, test_runner.yaml.safe_load(input_yaml)
        )
    assert "its length is 3 while there are 2" in error.value.args[0]
