"""A person-level DataFrame loads, exports and reloads without surprises."""

import logging

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import ETERNITY, YEAR
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable

Person = build_entity(key="person", plural="persons", label="Person", is_person=True)
Household = build_entity(
    key="household",
    plural="households",
    label="Household",
    roles=[{"key": "member", "plural": "members", "label": "Members"}],
)
Family = build_entity(
    key="family",
    plural="families",
    label="Family",
    roles=[{"key": "member", "plural": "members", "label": "Members"}],
)


def person_variable(name, value_type=float, period=YEAR, entity=Person, **attributes):
    return type(
        name,
        (Variable,),
        {
            "value_type": value_type,
            "entity": entity,
            "definition_period": period,
            "label": name,
            **attributes,
        },
    )


def formula_of_ages(person, period):
    return person("age", period) * 0


class Countable(TaxBenefitSystem):
    source_input_variables = frozenset({"observed_role"})


def build(data, time_period=2024, system_class=Countable):
    system = system_class([Person, Household, Family])
    system.add_variable(person_variable("household_id", int, entity=Household))
    system.add_variable(person_variable("family_id", int, entity=Family))
    system.add_variable(person_variable("person_household_id", int))
    system.add_variable(person_variable("person_family_id", int))
    system.add_variable(person_variable("age"))
    system.add_variable(person_variable("is_head", bool, ETERNITY))
    system.add_variable(
        person_variable("observed_role", bool, ETERNITY, formula=formula_of_ages)
    )
    system.add_variable(
        person_variable("saved_result", formula=formula_of_ages),
    )
    system.add_variable(
        person_variable(
            "person_id",
            int,
            formula=lambda person, period: np.arange(person.count),
        )
    )
    return Simulation(
        tax_benefit_system=system,
        dataset=Dataset.from_dataframe(data, time_period),
    )


def people():
    return pd.DataFrame(
        {
            "household_id": [1, 1, 2],
            "family_id": [1, 1, 2],
            "age": [35.0, 5.0, 60.0],
        }
    )


def test_rows_number_people_when_no_column_does():
    simulation = build(people())
    assert simulation.persons.ids.tolist() == [0, 1, 2]


def test_a_person_id_column_with_a_period_keeps_its_values():
    data = people().assign(person_id__2024=[10, 20, 30])
    assert build(data).persons.ids.tolist() == [10, 20, 30]


def test_group_ids_on_person_rows_declare_the_groups():
    simulation = build(people())
    assert simulation.populations["household"].count == 2
    assert simulation.populations["family"].count == 2


@pytest.mark.parametrize(
    "missing, named",
    [
        ("household_id", "person_household_id or household_id"),
        ("family_id", "person_family_id or family_id"),
    ],
)
def test_a_missing_group_column_names_the_fix(missing, named):
    with pytest.raises(ValueError, match=named):
        build(people().drop(columns=missing))


def test_a_column_name_with_two_separators_loads_as_an_unknown_column(caplog):
    data = people().assign(**{"survey__note__2024": ["a", "b", "c"]})
    with caplog.at_level(logging.WARNING):
        simulation = build(data)
    assert simulation.calculate("age", 2024).tolist() == [35.0, 5.0, 60.0]
    assert "survey__note__2024" in caplog.text


@pytest.mark.parametrize(
    "column", ["is_head", "is_head__2024", "is_head__ETERNITY", "is_head__2019"]
)
def test_an_all_time_variable_loads_from_any_column_spelling(column):
    simulation = build(people().assign(**{column: [True, False, True]}))
    assert simulation.calculate("is_head", 2030).tolist() == [True, False, True]


def test_an_export_spells_an_all_time_variable_eternity():
    simulation = build(people().assign(is_head=[True, False, True]))
    assert "is_head__ETERNITY" in simulation.to_input_dataframe().columns


def test_a_period_export_keeps_that_period_and_all_time_variables():
    data = people().assign(
        age__2025=[36.0, 6.0, 61.0],
        is_head=[True, False, True],
    )
    columns = set(build(data).to_input_dataframe(period=2025).columns)
    assert "age__2025" in columns
    assert "is_head__ETERNITY" in columns
    assert "age__2024" not in columns


def test_a_period_export_reloads_on_its_own():
    data = people().assign(age__2025=[36.0, 6.0, 61.0], is_head=[True, False, True])
    exported = build(data).to_input_dataframe(period=2025)
    reloaded = build(exported, time_period=2025)
    assert reloaded.calculate("age", 2025).tolist() == [36.0, 6.0, 61.0]
    assert reloaded.calculate("is_head", 2025).tolist() == [True, False, True]


class Carrying(Countable):
    auto_carry_over_input_variables = True


def test_a_period_export_holds_the_inputs_an_earlier_period_carries():
    simulation = build(people(), system_class=Carrying)
    exported = simulation.to_input_dataframe(period=2026)
    assert exported["age__2026"].tolist() == [35.0, 5.0, 60.0]
    reloaded = build(exported, time_period=2026, system_class=Carrying)
    assert reloaded.calculate("age", 2026).tolist() == [35.0, 5.0, 60.0]


def test_a_later_input_stays_out_of_an_earlier_period_export():
    data = people().drop(columns="age").assign(age__2025=[35.0, 5.0, 60.0])
    exported = build(data, system_class=Carrying).to_input_dataframe(period=2024)
    assert not any(column.startswith("age__") for column in exported)


def test_a_period_export_adds_nothing_a_system_does_not_carry():
    exported = build(people()).to_input_dataframe(period=2026)
    assert not any(column.startswith("age__") for column in exported)


def test_a_period_export_inside_a_stored_year_keeps_that_year():
    exported = build(people()).to_input_dataframe(period="2024-03")
    assert exported["age__2024"].tolist() == [35.0, 5.0, 60.0]


def test_a_month_read_after_a_stored_year_carries_within_that_month_year():
    exported = build(people(), system_class=Carrying).to_input_dataframe(
        period="2025-03"
    )
    assert exported["age__2025"].tolist() == [35.0, 5.0, 60.0]


def test_a_declared_source_input_survives_the_round_trip():
    data = people().assign(observed_role=[True, False, True])
    simulation = build(data)
    assert simulation.calculate("observed_role", 2024).tolist() == [True, False, True]
    reloaded = build(simulation.to_input_dataframe())
    assert reloaded.calculate("observed_role", 2024).tolist() == [True, False, True]
    assert "observed_role" in simulation.true_input_variables


def test_population_ids_survive_the_round_trip_when_they_have_formulas():
    data = people().assign(person_id=[10, 20, 30])
    exported = build(data).to_input_dataframe()
    assert exported["person_id__2024"].tolist() == [10, 20, 30]
    assert build(exported).persons.ids.tolist() == [10, 20, 30]


def test_an_undeclared_formula_value_stays_out_and_the_export_says_so(caplog):
    simulation = build(people().assign(saved_result=[9.0, 9.0, 9.0]))
    with caplog.at_level(logging.WARNING):
        exported = simulation.to_input_dataframe()
    assert "saved_result__2024" not in exported.columns
    assert "saved_result" in caplog.text
    assert build(exported).calculate("saved_result", 2024).tolist() == [0.0] * 3


def test_a_clean_export_warns_about_nothing(caplog):
    simulation = build(people())
    with caplog.at_level(logging.WARNING):
        simulation.to_input_dataframe()
    assert caplog.text == ""


def test_exporting_computed_variables_warns_about_nothing(caplog):
    simulation = build(people().assign(saved_result=[9.0, 9.0, 9.0]))
    with caplog.at_level(logging.WARNING):
        exported = simulation.to_input_dataframe(include_computed_variables=True)
    assert "saved_result__2024" in exported.columns
    assert caplog.text == ""


@pytest.mark.parametrize("column", ["survey__score", "survey__score__2024"])
def test_registered_variable_with_double_underscores(column):
    system = build(people()).tax_benefit_system
    system.add_variable(person_variable("survey__score"))
    data = people().assign(**{column: [1.0, 2.0, 3.0]})
    sim = Simulation(system, dataset=Dataset.from_dataframe(data, 2024))
    assert sim.calculate("survey__score", 2024).tolist() == [1.0, 2.0, 3.0]


def test_a_zero_column_frame_keeps_its_people():
    sim = Simulation(
        TaxBenefitSystem([Person]),
        dataset=Dataset.from_dataframe(pd.DataFrame(index=range(3))),
    )
    assert sim.persons.ids.tolist() == [0, 1, 2]


def reload_frame(source, frame, period):
    dataset = Dataset.from_dataframe(frame, period)
    return Simulation(source.tax_benefit_system, dataset=dataset)


def test_situation_period_export_preserves_labels_group_order_and_roles():
    source = Simulation(
        CountryTaxBenefitSystem(),
        situation={
            "persons": {"a": {"salary": {"2024-01": 100}}, "b": {}, "c": {}},
            "households": {
                "z": {"children": ["c"]},
                "h": {"parents": ["a"], "children": ["b"]},
            },
        },
    )
    reloaded = reload_frame(
        source, source.to_input_dataframe(period="2024-01"), "2024-01"
    )
    np.testing.assert_array_equal(reloaded.persons.ids, source.persons.ids)
    np.testing.assert_array_equal(reloaded.household.ids, source.household.ids)
    np.testing.assert_array_equal(
        reloaded.household.members_entity_id, source.household.members_entity_id
    )
    np.testing.assert_array_equal(
        reloaded.household.members_role, source.household.members_role
    )
    assert "person_household_role" not in reloaded.true_input_variables


def test_period_export_does_not_override_an_id_formula():
    source = build(people())
    source.tax_benefit_system.replace_variable(
        person_variable(
            "person_id",
            int,
            formula=lambda person, period: np.arange(person.count) + 100,
        )
    )
    reloaded = reload_frame(source, source.to_input_dataframe(period=2025), 2025)
    assert source.calculate("person_id", 2025).tolist() == [100, 101, 102]
    assert reloaded.calculate("person_id", 2025).tolist() == [100, 101, 102]


def test_period_export_replays_an_observation_when_its_formula_returns_none():
    system = build(people(), system_class=Carrying).tax_benefit_system
    system.source_input_variables |= {"optional_income"}
    system.add_variable(
        person_variable("optional_income", formula=lambda person, period: None)
    )
    dataset = Dataset.from_dataframe(
        people().assign(optional_income=[10, 20, 30]), 2024
    )
    source = Simulation(system, dataset=dataset)
    frame = source.to_input_dataframe(period=2025)
    reloaded = reload_frame(source, frame, 2025)
    assert source.calculate("optional_income", 2025).tolist() == [10, 20, 30]
    assert reloaded.calculate("optional_income", 2025).tolist() == [10, 20, 30]
    assert "optional_income__2024" in frame
    assert "optional_income__2025" not in frame


def test_period_export_round_trips_uprating():
    system = build(people()).tax_benefit_system
    system.parameters = ParameterNode(
        "root", data={"index": {"2024-01-01": 100, "2025-01-01": 120}}
    )
    system.add_variable(person_variable("indexed_income", uprating="index"))
    dataset = Dataset.from_dataframe(people().assign(indexed_income=[10, 20, 30]), 2024)
    source = Simulation(system, dataset=dataset)
    reloaded = reload_frame(source, source.to_input_dataframe(period=2025), 2025)
    assert source.calculate("indexed_income", 2025).tolist() == [12, 24, 36]
    assert reloaded.calculate("indexed_income", 2025).tolist() == [12, 24, 36]


def test_dict_export_warns_and_keeps_declared_formula_inputs(caplog):
    data = people().assign(observed_role=[True, False, True], saved_result=[9.0] * 3)
    exported = build(data).to_input_dict()
    assert exported["observed_role"]["ETERNITY"] == [True, False, True]
    assert "saved_result" not in exported
    assert "to_input_dict" in caplog.text and "saved_result" in caplog.text


def test_reform_inherits_declared_source_inputs():
    class NoOp(Reform):
        def apply(self):
            pass

    system = NoOp(build(people()).tax_benefit_system)
    dataset = Dataset.from_dataframe(
        people().assign(observed_role=[True, False, True]), 2024
    )
    source = Simulation(system, dataset=dataset)
    assert source.to_input_dict()["observed_role"]["ETERNITY"] == [True, False, True]


def test_formula_reading_a_prior_period_needs_that_period_exported():
    source = build(people())
    source.tax_benefit_system.add_variable(
        person_variable(
            "previous_age",
            formula=lambda person, period: person("age", period.last_year),
        )
    )
    one_period = reload_frame(source, source.to_input_dataframe(period=2025), 2025)
    all_periods = reload_frame(source, source.to_input_dataframe(), 2025)
    assert source.calculate("previous_age", 2025).tolist() == [35, 5, 60]
    assert one_period.calculate("previous_age", 2025).tolist() == [0, 0, 0]
    assert all_periods.calculate("previous_age", 2025).tolist() == [35, 5, 60]
