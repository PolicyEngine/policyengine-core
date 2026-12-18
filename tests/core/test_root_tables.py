"""Root entities in and out of a simulation.

Situations of firms alone, declaring firms from ids, tables of one entity,
flat files with root tables, and the YAML runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from policyengine_core.data import Dataset
from policyengine_core.errors import SituationParsingError, UnknownColumnWarning
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools.test_runner import run_tests
from tests.fixtures.firms import (
    PERIOD,
    YEAR_KEY,
    FirmSimulation,
    FirmSystem,
    as_dataset_argument,
    firm_simulation,
    firms,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import ArrayLike

    from policyengine_core.periods import Period
    from policyengine_core.simulations import Simulation

FIRMS_ALONE = {
    "firms": {
        "acme": {"turnover": {YEAR_KEY: 1_000.0}, "costs": {YEAR_KEY: 600.0}},
        "bolt": {"turnover": {YEAR_KEY: 200.0}},
    }
}

TABLE = pd.DataFrame(
    {
        "firm_id": [8, 7],
        "turnover": [200.0, 1_000.0],
        "costs": [100.0, 600.0],
        "sector": ["MANUFACTURING", "SERVICES"],
        "is_company": np.array([True, False], dtype=object),
        "employees": [np.nan, 3.0],
        "note": ["b", "a"],
    }
)


def firms_with_ids(ids: list[int]) -> Simulation:
    builder = SimulationBuilder()
    builder.populations = FirmSystem().instantiate_entities()
    builder.declare_person_entity("person", [])
    builder.declare_entity("household", [])
    builder.declare_root_entity("firm", ids)
    sim = FirmSimulation(tax_benefit_system=FirmSystem())
    sim.build_from_populations(builder.populations)
    return sim


# Situations


def test_a_situation_of_firms_alone_has_no_people_or_groups():
    sim = firm_simulation(FIRMS_ALONE)

    assert sim.persons.count == 0
    assert sim.populations["household"].count == 0
    assert firms(sim).count == 2
    np.testing.assert_array_equal(
        sim.calculate("corporation_tax", PERIOD), [100.0, 50.0]
    )


def test_a_situation_of_groups_without_people_raises():
    situation = {**FIRMS_ALONE, "households": {"home": {}}}

    with pytest.raises(SituationParsingError):
        firm_simulation(situation)


def test_a_situation_with_no_entities_still_raises():
    builder = SimulationBuilder()

    with pytest.raises(SituationParsingError, match="No person found"):
        builder.build_from_entities(FirmSystem(), {"firms": {}})


def test_declare_root_entity_declares_firms_and_refuses_other_entities():
    sim = firms_with_ids([7, 8])

    np.testing.assert_array_equal(firms(sim).ids, [7, 8])
    assert firms(sim).count == 2
    builder = SimulationBuilder()
    builder.populations = FirmSystem().instantiate_entities()
    with pytest.raises(ValueError, match="not a root entity"):
        builder.declare_root_entity("household", [1])


# Tables


def test_a_table_sets_inputs_by_firm_id_and_returns_skipped_columns():
    sim = firms_with_ids([7, 8])

    with pytest.warns(UnknownColumnWarning, match="note"):
        skipped = sim.set_inputs_from_table(
            "firm", TABLE, YEAR_KEY, missing="not_supplied"
        )

    assert skipped == ["note"]
    np.testing.assert_array_equal(sim.calculate("turnover", PERIOD), [1_000.0, 200.0])
    assert np.asarray(sim.calculate("sector", PERIOD, decode_enums=True)).tolist() == [
        "SERVICES",
        "MANUFACTURING",
    ]
    assert np.asarray(sim.calculate("is_company", PERIOD)).tolist() == [False, True]
    # A missing value in a variable with a formula: the formula's.
    assert np.asarray(sim.calculate("employees", PERIOD)).tolist() == [3, 2]
    np.testing.assert_array_equal(sim.calculate("firm_id", PERIOD), [7, 8])


def test_a_table_without_ids_is_taken_in_order():
    sim = firms_with_ids([7, 8])

    sim.set_inputs_from_table(
        "firm", TABLE.drop(columns="firm_id"), YEAR_KEY, missing="not_supplied"
    )

    np.testing.assert_array_equal(sim.calculate("turnover", PERIOD), [200.0, 1_000.0])


@pytest.mark.parametrize(
    ("table", "match"),
    [
        (pd.DataFrame({"firm_id": [7, 9], "turnover": [1.0, 2.0]}), "once"),
        (pd.DataFrame({"firm_id": [7, 7], "turnover": [1.0, 2.0]}), "more than once"),
        (pd.DataFrame({"turnover": [1.0]}), "row"),
        (pd.DataFrame({"firm_id": [7, 8], "salary": [1.0, 2.0]}), "other entities"),
    ],
)
def test_a_table_that_does_not_fit_raises(table: pd.DataFrame, match: str):
    sim = firms_with_ids([7, 8])

    with pytest.raises(ValueError, match=match):
        sim.set_inputs_from_table("firm", table, YEAR_KEY, missing="not_supplied")


def test_a_table_column_may_name_its_period():
    sim = firms_with_ids([7, 8])
    table = pd.DataFrame({"firm_id": [7, 8], f"turnover__{YEAR_KEY}": [5.0, 6.0]})

    sim.set_inputs_from_table("firm", table)

    np.testing.assert_array_equal(sim.calculate("turnover", PERIOD), [5.0, 6.0])


def test_an_exported_table_loads_back_into_the_same_firms():
    sim = firms_with_ids([7, 8])
    sim.set_inputs_from_table("firm", TABLE, YEAR_KEY, missing="not_supplied")

    table = sim.to_entity_dataframe("firm", YEAR_KEY)
    assert table["firm_id"].tolist() == [7, 8]
    assert table["sector"].tolist() == ["SERVICES", "MANUFACTURING"]
    assert table["employees"].isna().tolist() == [False, True]
    copy = firms_with_ids([7, 8])
    copy.set_inputs_from_table("firm", table, YEAR_KEY, missing="not_supplied")

    for name in ("turnover", "costs", "is_company", "employees", "corporation_tax"):
        np.testing.assert_array_equal(
            copy.calculate(name, PERIOD), sim.calculate(name, PERIOD)
        )
    assert copy.to_entity_dataframe("firm").equals(sim.to_entity_dataframe("firm"))


def test_a_plain_input_a_firm_did_not_supply_exports_as_missing_and_loads_back():
    sim = firms_with_ids([7, 8])
    sim.set_input("turnover", PERIOD, [np.nan, 1.0], supplied=[0, 1])

    table = sim.to_entity_dataframe("firm", YEAR_KEY)
    assert table["turnover"].isna().tolist() == [True, False]

    again = firms_with_ids([7, 8])
    again.set_inputs_from_table("firm", table, YEAR_KEY, missing="not_supplied")
    assert np.asarray(again.calculate("turnover", PERIOD)).tolist() == [0.0, 1.0]
    assert firms(again).supplied("turnover", PERIOD).tolist() == [False, True]


def test_a_table_loads_without_passing_a_mask_to_set_input():
    class OwnSetInput(FirmSimulation):
        # Like an override written before ``supplied`` existed: loading a
        # table must not need it.
        def set_input(
            self,
            variable_name: str,
            period: Period,
            value: ArrayLike,
            supplied: ArrayLike | None = None,
        ) -> None:
            if supplied is not None:
                message = "the table loader passed a supplied mask"
                raise AssertionError(message)
            super().set_input(variable_name, period, value)

    builder = SimulationBuilder()
    builder.populations = FirmSystem().instantiate_entities()
    builder.declare_person_entity("person", [])
    builder.declare_entity("household", [])
    builder.declare_root_entity("firm", [7, 8])
    sim = OwnSetInput(tax_benefit_system=FirmSystem())
    sim.build_from_populations(builder.populations)
    table = pd.DataFrame(
        {"firm_id": [7, 8], "turnover": [np.nan, 5.0], "employees": [np.nan, 3.0]}
    )

    sim.set_inputs_from_table("firm", table, YEAR_KEY, missing="not_supplied")

    assert np.asarray(sim.calculate("turnover", PERIOD)).tolist() == [0.0, 5.0]
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [False, True]
    assert firms(sim).supplied("employees", PERIOD).tolist() == [False, True]


def test_a_missing_value_in_a_neutralized_plain_column_sets_nothing():
    system = FirmSystem()
    system.neutralize_variable("turnover")
    builder = SimulationBuilder()
    builder.populations = system.instantiate_entities()
    builder.declare_person_entity("person", [])
    builder.declare_entity("household", [])
    builder.declare_root_entity("firm", [7, 8])
    sim = FirmSimulation(tax_benefit_system=system)
    sim.build_from_populations(builder.populations)

    with pytest.warns(Warning, match="neutralized"):
        sim.set_inputs_from_table(
            "firm",
            pd.DataFrame({"firm_id": [7, 8], "turnover": [np.nan, 5.0]}),
            YEAR_KEY,
            missing="not_supplied",
        )

    assert np.asarray(sim.calculate("turnover", PERIOD)).tolist() == [0.0, 0.0]


def test_an_exported_table_names_each_column_s_period_by_default():
    sim = firm_simulation(FIRMS_ALONE)

    table = sim.to_entity_dataframe("firm")

    assert set(table.columns) == {
        "firm_id",
        f"turnover__{YEAR_KEY}",
        f"costs__{YEAR_KEY}",
    }


def test_a_flat_file_takes_root_tables_beside_its_people():
    people = pd.DataFrame(
        {
            "person_id": [0, 1],
            "person_household_id": [0, 0],
            "person_household_role": ["member", "member"],
            "salary": [10.0, 20.0],
        }
    )
    dataset = Dataset.from_dataframe(
        people, YEAR_KEY, root_tables={"firm": TABLE}, missing="not_supplied"
    )

    sim = FirmSimulation(dataset=as_dataset_argument(dataset))

    # The firms in the table's order.
    assert sim.persons.count == 2
    np.testing.assert_array_equal(firms(sim).ids, [8, 7])
    np.testing.assert_array_equal(sim.calculate("turnover", PERIOD), [200.0, 1_000.0])
    np.testing.assert_array_equal(sim.calculate("employees", PERIOD), [2, 3])


# The YAML runner

YAML_TESTS = f"""
- name: Firms alone
  period: {YEAR_KEY}
  input:
    firms:
      acme:
        turnover: 1000
        costs: 600
  output:
    corporation_tax: [100]
- name: A firm that leaves employees to the formula
  period: {YEAR_KEY}
  input:
    people:
      ann: {{}}
    firms:
      acme:
        turnover: 1000
        employees: null
      bolt:
        turnover: 200
        employees: 7
  output:
    employees: [10, 7]
"""


def test_the_yaml_runner_runs_firms_alone_and_null_inputs(tmp_path: Path):
    path = tmp_path / "firm_tests.yaml"
    path.write_text(YAML_TESTS)

    assert run_tests(FirmSystem(), [str(path)], options={}) == 0


def test_a_missing_value_in_a_table_raises_unless_the_caller_opts_in():
    # It may be a fault in the data: a firm's turnover lost on the way would
    # otherwise become 0, and its employees the formula's.
    sim = firms_with_ids([7, 8])
    table = pd.DataFrame(
        {"firm_id": [7, 8], "turnover": [np.nan, 5.0], "employees": [4, np.nan]}
    )

    with pytest.raises(ValueError, match=r"turnover \(1\), employees \(1\)"):
        sim.set_inputs_from_table("firm", table, YEAR_KEY)
    assert sim.input_variables == []
    with pytest.raises(ValueError, match="missing must be one of"):
        sim.set_inputs_from_table("firm", table, YEAR_KEY, missing="formula")

    sim.set_inputs_from_table("firm", table, YEAR_KEY, missing="not_supplied")
    assert np.asarray(sim.calculate("turnover", PERIOD)).tolist() == [0.0, 5.0]
    assert np.asarray(sim.calculate("employees", PERIOD)).tolist() == [4, 0]
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [False, True]


def test_a_flat_file_s_missing_root_value_raises_by_default():
    people = pd.DataFrame(
        {
            "person_id": [0],
            "person_household_id": [0],
            "person_household_role": ["member"],
        }
    )
    table = pd.DataFrame({"firm_id": [7, 8], "turnover": [np.nan, 5.0]})
    dataset = Dataset.from_dataframe(people, YEAR_KEY, root_tables={"firm": table})

    with pytest.raises(ValueError, match="missing values in turnover"):
        FirmSimulation(dataset=as_dataset_argument(dataset))


def test_a_misspelt_column_warns():
    sim = firms_with_ids([7, 8])
    table = pd.DataFrame({"firm_id": [7, 8], "turnvoer": [1.0, 5.0]})

    with pytest.warns(UnknownColumnWarning, match="turnvoer"):
        skipped = sim.set_inputs_from_table("firm", table, YEAR_KEY)
    assert skipped == ["turnvoer"]


@pytest.mark.parametrize("missing", ["error", "not_supplied"])
def test_a_stored_dataset_s_missing_root_value_follows_dataset_missing(
    tmp_path: Path, missing: str
):
    class Firms(Dataset):
        name = f"firms_{missing}"
        label = "Firms"
        file_path = tmp_path / f"firms_{missing}.h5"
        data_format = Dataset.ARRAYS
        time_period = YEAR_KEY

        def generate(self) -> None:
            self.save_dataset(
                {
                    "person_id": np.array([0]),
                    "household_id": np.array([0]),
                    "person_household_id": np.array([0]),
                    "firm_id": np.array([7, 8]),
                    "turnover": np.array([np.nan, 5.0]),
                }
            )

    Firms.missing = missing
    if missing == "error":
        with pytest.raises(ValueError, match="turnover has 1 missing value"):
            FirmSimulation(dataset=Firms)
        return
    sim = FirmSimulation(dataset=Firms)
    assert np.asarray(sim.calculate("turnover", PERIOD)).tolist() == [0.0, 5.0]
    assert firms(sim).supplied("turnover", PERIOD).tolist() == [False, True]
