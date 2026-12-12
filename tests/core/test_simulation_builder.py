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
from policyengine_core.data import Dataset
from policyengine_core.enums import Enum
from policyengine_core.errors import SituationParsingError
from policyengine_core.populations import Population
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


@pytest.fixture
def boolean_input_system():
    flag = type(
        "flag",
        (Variable,),
        {
            "entity": entities.Person,
            "definition_period": periods.MONTH,
            "value_type": bool,
            "label": "Flag",
        },
    )
    system = TaxBenefitSystem([entities.Person])
    system.add_variable(flag)
    return system


@pytest.mark.parametrize(
    "value",
    [
        "false",
        "False",
        b"false",
        pytest.param(["false"], id="list"),
        pytest.param(np.array("false", dtype=object), id="object-scalar"),
    ],
)
def test_situation_rejects_text_as_boolean(boolean_input_system, value):
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(
            boolean_input_system, {"persons": {"p": {"flag": {"2024-01": value}}}}
        )
    assert error.value.error == {
        "persons": {"p": {"flag": {"2024-01": "Expected a boolean for 'flag'."}}}
    }


@pytest.mark.parametrize(
    "array",
    [
        pytest.param(["false"], id="list"),
        pytest.param([b"false"], id="bytes"),
        pytest.param(np.array(["False"], dtype=object), id="object-array"),
        pytest.param(
            np.array(["false"], dtype=np.dtypes.StringDType()), id="string-dtype"
        ),
    ],
)
def test_set_input_rejects_text_as_boolean(boolean_input_system, array):
    sim = SimulationBuilder().build_from_dict(
        boolean_input_system, {"persons": {"p": {}}}
    )
    with pytest.raises(ValueError, match="Expected a boolean for 'flag'"):
        sim.set_input("flag", "2024-01", array)


def test_set_input_rejects_text_wrapped_in_an_object_array(boolean_input_system):
    simulation = SimulationBuilder().build_from_dict(
        boolean_input_system, {"persons": {"p": {}, "q": {}}}
    )
    january = periods.period("2024-01")
    assert january is not None
    values = np.empty(2, dtype=object)
    values[0] = False
    values[1] = ["false"]

    with pytest.raises(ValueError, match="Expected a boolean for 'flag'"):
        simulation.set_input("flag", january, values)


def test_set_input_ignores_masked_text_but_rejects_visible_text(boolean_input_system):
    simulation = SimulationBuilder().build_from_dict(
        boolean_input_system, {"persons": {"p": {}, "q": {}}}
    )
    january = periods.period("2024-01")
    assert january is not None
    values = np.ma.array([False, "false"], dtype=object, mask=[False, True])

    simulation.set_input("flag", january, values)

    stored = simulation.get_array("flag", january)
    assert isinstance(stored, np.ma.MaskedArray)
    assert stored.tolist() == [False, None]
    np.testing.assert_array_equal(np.ma.getmaskarray(stored), [False, True])
    assert values.data[1] == "false"

    values.mask = np.ma.nomask
    with pytest.raises(ValueError, match="Expected a boolean for 'flag'"):
        simulation.set_input("flag", january, values)


def test_flat_situation_reports_boolean_text_at_variable_and_period(
    boolean_input_system,
):
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(
            boolean_input_system, {"flag": {"2024-01": "false"}}
        )
    assert error.value.error == {"flag": {"2024-01": "Expected a boolean for 'flag'."}}


def test_rejected_boolean_input_preserves_start_and_previous_results(
    boolean_input_system,
):
    def previous_flag(person, period):
        return person("flag", period.last_month)

    class PreviousFlag(Variable):
        entity = entities.Person
        definition_period = periods.MONTH
        value_type = bool
        label = "Previous flag"
        formula = previous_flag

    boolean_input_system.add_variable(PreviousFlag)
    parent = SimulationBuilder().build_from_dict(
        boolean_input_system, {"persons": {"p": {}}}
    )
    simulation = parent.get_branch("branch")
    january = periods.period("2024-01")
    february = periods.period("2024-02")
    assert january is not None and february is not None
    simulation.set_input("flag", february, False)
    previous_result = simulation.calculate("PreviousFlag", february)
    np.testing.assert_array_equal(previous_result, [False])
    simulation.macro_cache_read = True
    input_keys = simulation._user_input_keys.copy()
    inputs_set = simulation._inputs_set

    with pytest.raises(ValueError, match="Expected a boolean for 'flag'"):
        simulation.set_input("flag", january, "false")

    assert simulation.start_instant == february.start
    np.testing.assert_array_equal(simulation.get_array("flag", february), [False])
    np.testing.assert_array_equal(
        simulation.get_array("PreviousFlag", february), previous_result
    )
    assert simulation._fast_cache["PreviousFlag", february] is previous_result
    assert simulation.macro_cache_read
    assert simulation._user_input_keys == input_keys
    assert simulation._inputs_set == inputs_set


@pytest.mark.parametrize(
    ("value", "expected"),
    [(False, False), (True, True), (np.bool_(False), False), (0.0, False), (-2, True)],
)
def test_both_input_paths_accept_boolean_and_numeric_values(
    boolean_input_system, value, expected
):
    january = periods.period("2024-01")
    assert january is not None
    sim = SimulationBuilder().build_from_dict(
        boolean_input_system, {"persons": {"p": {"flag": {"2024-01": value}}}}
    )
    np.testing.assert_array_equal(sim.calculate("flag", january), [expected])

    sim.set_input("flag", january, [not expected])
    np.testing.assert_array_equal(sim.calculate("flag", january), [not expected])
    sim.set_input("flag", january, [value])
    np.testing.assert_array_equal(sim.calculate("flag", january), [expected])


def test_boolean_literal_and_numeric_expression_use_separate_guards(
    boolean_input_system, tax_benefit_system
):
    january = periods.period("2024-01")
    assert january is not None
    flags = SimulationBuilder().build_from_dict(
        boolean_input_system, {"flag": {"2024-01": False}}
    )
    amounts = SimulationBuilder().build_from_dict(
        tax_benefit_system, {"persons": {"p": {"salary": {"2024-01": "3 * 4"}}}}
    )
    np.testing.assert_array_equal(flags.calculate("flag", january), [False])
    np.testing.assert_array_equal(amounts.calculate("salary", january), [12])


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
