"""Root entities: populations of their own, with no members.

A root entity (``build_entity(..., is_root=True)``) is neither the person
entity nor a group of persons. Its population (``RootPopulation``) has its own
count, ids and inputs, and is kept through clones, branches and reforms.
Values do not project, map or aggregate between it and any other population.
A firm, with its own records and weights, is one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.data import Dataset
from policyengine_core.entities import RootEntity, build_entity
from policyengine_core.errors import SituationParsingError
from policyengine_core.model_api import ETERNITY, YEAR, Reform, Variable
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import Period, period
from policyengine_core.populations import GroupPopulation, Population, RootPopulation
from policyengine_core.simulations import (
    Microsimulation,
    Simulation,
    SimulationBuilder,
)
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools import simulation_dumper

if TYPE_CHECKING:
    from pathlib import Path

YEAR_KEY = "2024"
_period = period(YEAR_KEY)
assert _period is not None
PERIOD: Period = _period

Person = build_entity(key="person", plural="people", label="Person", is_person=True)
Household = build_entity(
    key="household",
    plural="households",
    label="Household",
    roles=[{"key": "member", "plural": "members", "label": "Member"}],
)
Firm = build_entity(key="firm", plural="firms", label="Firm", is_root=True)


def variable(name: str, entity: Any, **attributes: Any) -> type[Variable]:
    """Return a variable class named ``name`` (a variable's name is its class's)."""
    attributes.setdefault("value_type", float)
    attributes.setdefault("definition_period", YEAR)
    attributes.setdefault("label", name)
    return type(name, (Variable,), {"entity": entity, **attributes})


def quarter_of_profit(firm: Population, period: Period) -> np.ndarray:
    """Return a quarter of each firm's profit."""
    return np.asarray(firm("profit", period)) * 0.25


def eighth_of_profit(firm: Population, period: Period) -> np.ndarray:
    """Return an eighth of each firm's profit."""
    return np.asarray(firm("profit", period)) * 0.125


VARIABLES = (
    variable("salary", Person),
    variable("household_income", Household, adds=["salary"]),
    variable("household_weight", Household, default_value=1.0),
    variable("firm_id", Firm, value_type=int, definition_period=ETERNITY),
    variable("firm_weight", Firm, default_value=1.0),
    variable("turnover", Firm),
    variable("costs", Firm),
    variable("profit", Firm, adds=["turnover"], subtracts=["costs"]),
    variable("corporation_tax", Firm, formula=quarter_of_profit),
    variable("is_company", Firm, value_type=bool),
    variable("company_tax", Firm, formula=quarter_of_profit, defined_for="is_company"),
)


class FirmSystem(TaxBenefitSystem):
    """People in households, and firms of their own."""

    def __init__(self, reform: Any = None) -> None:
        """Build the system, with ``reform`` applied if given."""
        super().__init__(entities=[Person, Household, Firm])
        # An empty tree, so the system can be cloned.
        self.parameters = ParameterNode("", data={})
        for variable_class in VARIABLES:
            self.add_variable(variable_class)
        if reform is not None:
            self.apply_reform_set(reform)


class HalveCorporationTax(Reform):
    """Halve corporation tax."""

    def apply(self) -> None:
        """Tax an eighth of profit instead of a quarter."""
        self.update_variable(
            variable("corporation_tax", Firm, formula=eighth_of_profit)
        )


# ``Simulation`` and ``apply_reform`` take a ``Reform`` class (the annotations
# name an instance).
REFORM = cast("Any", HalveCorporationTax)


class FirmSimulation(Simulation):
    default_tax_benefit_system = FirmSystem
    default_tax_benefit_system_instance = FirmSystem()
    default_calculation_period = YEAR_KEY
    default_input_period = YEAR_KEY


class FirmMicrosimulation(Microsimulation):
    default_tax_benefit_system = FirmSystem
    default_tax_benefit_system_instance = FirmSystem()
    default_calculation_period = YEAR_KEY
    default_input_period = YEAR_KEY


SITUATION = {
    "people": {
        "ann": {"salary": {YEAR_KEY: 100.0}},
        "bob": {"salary": {YEAR_KEY: 50.0}},
    },
    "households": {"home": {"members": ["ann", "bob"]}},
    "firms": {
        "acme": {"turnover": {YEAR_KEY: 1_000.0}, "costs": {YEAR_KEY: 600.0}},
        "bolt": {"turnover": {YEAR_KEY: 200.0}, "costs": {YEAR_KEY: 100.0}},
        "cube": {"turnover": {YEAR_KEY: 0.0}},
    },
}


def firms(simulation: Simulation) -> Population:
    """Return ``simulation``'s firm population."""
    return simulation.populations["firm"]


def read(owner: object, name: str) -> object:
    """Return the attribute ``name`` of ``owner``, such as a projection."""
    return getattr(owner, name)


def firm_simulation(situation=SITUATION, system=None, simulation_class=FirmSimulation):
    return simulation_class(
        tax_benefit_system=system or FirmSystem(), situation=situation
    )


def firm_dataset(data, data_format=Dataset.ARRAYS):
    """Return a dataset whose ``load`` returns ``data``."""
    return type(
        "FirmDataset",
        (Dataset,),
        {
            "name": "firm_dataset",
            "label": "Firm dataset",
            "data_format": data_format,
            "file_path": "firm_dataset",
            "time_period": YEAR_KEY,
            "load": lambda self: data,
        },
    )()


def as_dataset_argument(dataset: Dataset) -> Any:
    """Return ``dataset`` for ``Simulation(dataset=...)``.

    It takes an instance, though its annotation names only a name or a class.
    """
    return dataset


DATASET_ARRAYS = {
    "person_id": np.array([0, 1, 2]),
    "household_id": np.array([10, 11]),
    "person_household_id": np.array([10, 10, 11]),
    "person_household_role": np.array(["member", "member", "member"]),
    "salary": np.array([100.0, 50.0, 30.0]),
    "firm_id": np.array([7, 8]),
    "turnover": np.array([1_000.0, 200.0]),
    "firm_weight": np.array([3.0, 5.0]),
}


# Entities


def test_build_entity_with_is_root_gives_a_root_entity():
    assert isinstance(Firm, RootEntity)
    assert Firm.is_root is True
    assert Firm.is_person is False
    assert Person.is_root is False
    assert Household.is_root is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"is_person": True},
        {"roles": [{"key": "member"}]},
        {"containing_entities": ["household"]},
    ],
)
def test_root_entity_takes_no_person_flag_roles_or_containing_entities(kwargs):
    with pytest.raises(ValueError, match="root entity"):
        build_entity(key="firm", plural="firms", label="Firm", is_root=True, **kwargs)


def test_system_lists_roots_apart_from_the_person_and_groups():
    system = FirmSystem()

    assert system.person_entity.key == "person"
    assert system.group_entity_keys == ["household"]
    assert system.root_entity_keys == ["firm"]
    assert [entity.key for entity in system.root_entities] == ["firm"]


def test_system_clone_binds_its_own_root_entities():
    system = FirmSystem()

    clone = system.clone()

    root = clone.root_entities[0]
    assert root is not system.root_entities[0]
    assert root in clone.entities
    assert root._tax_benefit_system is clone
    assert clone.root_entity_keys == ["firm"]


def test_instantiate_entities_gives_an_empty_root_population():
    populations = FirmSystem().instantiate_entities()

    assert isinstance(populations["firm"], RootPopulation)
    assert populations["firm"].count == 0
    assert isinstance(populations["household"], GroupPopulation)
    assert type(populations["person"]) is Population


def test_a_system_without_roots_is_unchanged():
    system = CountryTaxBenefitSystem()

    assert system.root_entities == []
    assert system.root_entity_keys == []
    assert [entity.key for entity in system.group_entities] == [
        entity.key for entity in system.entities if not entity.is_person
    ]
    populations = system.instantiate_entities()
    assert set(populations) == {entity.key for entity in system.entities}
    assert not any(isinstance(p, RootPopulation) for p in populations.values())

    simulation = TemplateSimulation(
        situation={"persons": {"a": {"salary": {"2022-01": 10}}}}
    )
    clone = simulation.clone()
    assert set(clone.populations) == set(simulation.populations)
    assert type(clone.populations["household"]) is GroupPopulation


# Situations


def test_situation_with_a_firms_block_calculates_firms_and_households():
    simulation = firm_simulation()

    assert firms(simulation).count == 3
    assert list(firms(simulation).ids) == ["acme", "bolt", "cube"]
    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )
    np.testing.assert_array_equal(
        simulation.calculate("household_income", PERIOD), [150.0]
    )


def test_same_entity_adds_and_subtracts_work_for_a_root():
    np.testing.assert_array_equal(
        firm_simulation().calculate("profit", PERIOD), [400.0, 100.0, 0.0]
    )


def test_firm_variable_defined_for_a_firm_condition():
    situation = dict(SITUATION)
    situation["firms"] = {
        "acme": {"turnover": {YEAR_KEY: 1_000.0}, "is_company": {YEAR_KEY: True}},
        "bolt": {"turnover": {YEAR_KEY: 200.0}, "is_company": {YEAR_KEY: False}},
    }

    np.testing.assert_array_equal(
        firm_simulation(situation).calculate("company_tax", PERIOD), [250.0, 0.0]
    )


def test_situation_without_a_firms_block_has_no_firms():
    situation = {key: value for key, value in SITUATION.items() if key != "firms"}

    simulation = firm_simulation(situation)

    assert firms(simulation).count == 0
    assert np.asarray(simulation.calculate("corporation_tax", PERIOD)).tolist() == []
    np.testing.assert_array_equal(
        simulation.calculate("household_income", PERIOD), [150.0]
    )


def test_axes_do_not_replicate_firms():
    situation = dict(SITUATION)
    situation["axes"] = [[{"name": "salary", "count": 3, "min": 0, "max": 200}]]

    simulation = firm_simulation(situation)

    assert simulation.persons.count == 6
    assert firms(simulation).count == 3
    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


def test_axis_on_a_firm_variable_raises():
    situation = dict(SITUATION)
    situation["axes"] = [[{"name": "turnover", "count": 2, "min": 0, "max": 1}]]

    with pytest.raises(SituationParsingError, match="axis"):
        firm_simulation(situation)


def test_firm_variable_in_a_person_block_raises():
    situation = {"people": {"ann": {"turnover": {YEAR_KEY: 1.0}}}}

    with pytest.raises(SituationParsingError):
        firm_simulation(situation)


def test_period_mismatch_in_a_firms_block_names_the_firm():
    situation = dict(SITUATION)
    situation["firms"] = {"acme": {"turnover": {"ETERNITY": 1.0}}}

    with pytest.raises(SituationParsingError) as error:
        firm_simulation(situation)

    assert "firms" in str(error.value.error)


def test_default_simulation_gives_roots_count_records_without_members():
    simulation = SimulationBuilder().build_default_simulation(FirmSystem(), count=2)

    assert simulation.persons.count == 2
    assert simulation.populations["household"].count == 2
    assert firms(simulation).count == 2
    assert np.asarray(firms(simulation).ids).tolist() == [0, 1]
    assert "members_entity_id" not in vars(firms(simulation))


def test_situation_of_variables_alone_sizes_firms_like_groups():
    simulation = SimulationBuilder().build_from_variables(
        FirmSystem(), {"turnover": {YEAR_KEY: [10.0, 20.0, 30.0]}}
    )

    assert firms(simulation).count == 3
    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [2.5, 5.0, 7.5]
    )


# The YAML test runner, which country packages' firm tests go through. A test
# of variables alone gives every population, the firms' included, one record
# per value.
YAML_TESTS = """
- name: One firm, from variables alone.
  period: 2024
  input:
    turnover: 1_000
    costs: 600
  output:
    profit: 400
    corporation_tax: 100

- name: Three firms, one value each.
  period: 2024
  input:
    turnover: [1_000, 200, 0]
    costs: [600, 100, 0]
  output:
    turnover: [1_000, 200, 0]
    corporation_tax: [100, 25, 0]

- name: People alone.
  period: 2024
  input:
    salary: [10, 20]
  output:
    salary: [10, 20]
    corporation_tax: [0, 0]

- name: Firms in their own block, beside people.
  period: 2024
  input:
    people:
      ann:
        salary: 100
    households:
      home:
        members: [ann]
    firms:
      acme:
        turnover: 1_000
        costs: 600
      bolt:
        turnover: 200
  output:
    household_income: 100
    corporation_tax: [100, 50]
"""


def test_yaml_runner_runs_firm_tests(tmp_path: Path):
    from policyengine_core.tools.test_runner import run_tests

    path = tmp_path / "firm_tests.yaml"
    path.write_text(YAML_TESTS)

    assert run_tests(FirmSystem(), str(path)) == 0


def test_yaml_runner_fails_a_wrong_firm_value(tmp_path: Path):
    from policyengine_core.tools.test_runner import run_tests

    path = tmp_path / "firm_tests.yaml"
    path.write_text(
        YAML_TESTS.replace(
            "corporation_tax: [100, 25, 0]", "corporation_tax: [100, 26, 0]"
        )
    )

    assert run_tests(FirmSystem(), str(path)) == 1


# Projections, mappings and aggregations


def test_firm_values_do_not_project_to_or_from_people():
    simulation = firm_simulation()

    households = simulation.populations["household"]

    with pytest.raises(AttributeError, match="no members"):
        read(firms(simulation), "household")
    with pytest.raises(AttributeError, match="no members"):
        read(simulation.persons, "firm")
    with pytest.raises(AttributeError):
        read(households, "firm")
    with pytest.raises(AttributeError):
        read(firms(simulation), "first_person")


def test_firm_formulas_cannot_read_other_entities():
    simulation = firm_simulation()

    with pytest.raises(ValueError, match="defined for"):
        firms(simulation)("salary", PERIOD)
    with pytest.raises(ValueError, match="defined for"):
        simulation.populations["household"]("turnover", PERIOD)
    with pytest.raises(ValueError, match="defined for"):
        simulation.persons("turnover", PERIOD)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("firm", "person"),
        ("person", "firm"),
        ("firm", "household"),
        ("household", "firm"),
    ],
)
def test_map_result_refuses_to_map_across_a_root(source, target):
    simulation = firm_simulation()
    values = np.zeros(simulation.populations[source].count)

    with pytest.raises(ValueError, match="no members"):
        simulation.map_result(values, source, target)


def test_map_result_from_a_root_to_itself_returns_the_values():
    simulation = firm_simulation()
    values = np.array([1.0, 2.0, 3.0])

    assert simulation.map_result(values, "firm", "firm") is values


def test_calculate_mapped_to_people_refuses_a_firm_variable():
    with pytest.raises(ValueError, match="no members"):
        firm_simulation().calculate("turnover", PERIOD, map_to="person")


def test_aggregating_across_a_root_raises():
    from policyengine_core.commons.formulas import for_each_variable

    simulation = firm_simulation()

    with pytest.raises(ValueError, match="root entity"):
        for_each_variable(simulation.populations["household"], PERIOD, ["turnover"])
    with pytest.raises(ValueError, match="root entity"):
        for_each_variable(firms(simulation), PERIOD, ["salary"])


# Clones, branches and reforms


def test_clone_keeps_its_own_firm_population():
    simulation = firm_simulation()
    simulation.calculate("corporation_tax", PERIOD)

    clone = simulation.clone()

    assert isinstance(firms(clone), RootPopulation)
    assert read(clone, "firm") is firms(clone)
    assert firms(clone) is not firms(simulation)
    assert firms(clone).simulation is clone
    assert firms(clone).entity in clone.tax_benefit_system.entities
    assert list(firms(clone).ids) == ["acme", "bolt", "cube"]
    np.testing.assert_array_equal(
        clone.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


def test_clone_inputs_do_not_reach_the_original():
    simulation = firm_simulation()

    clone = simulation.clone()
    clone.set_input("turnover", PERIOD, np.array([2_000.0, 200.0, 0.0]))

    np.testing.assert_array_equal(
        clone.calculate("corporation_tax", PERIOD), [350.0, 25.0, 0.0]
    )
    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


def test_clone_without_cloning_the_system_keeps_firms():
    simulation = firm_simulation()

    clone = simulation.clone(clone_tax_benefit_system=False)

    assert firms(clone) is not firms(simulation)
    assert firms(clone).simulation is clone
    np.testing.assert_array_equal(
        clone.calculate("profit", PERIOD), [400.0, 100.0, 0.0]
    )


def test_branch_keeps_firms_and_leaves_the_parent_alone():
    simulation = firm_simulation()
    simulation.calculate("corporation_tax", PERIOD)

    branch = simulation.get_branch("lower_costs")
    branch.set_input("costs", PERIOD, np.array([0.0, 0.0, 0.0]))

    assert isinstance(firms(branch), RootPopulation)
    assert firms(branch).simulation is branch
    np.testing.assert_array_equal(
        branch.calculate("corporation_tax", PERIOD), [250.0, 50.0, 0.0]
    )
    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


def test_branch_with_its_own_system_keeps_firms():
    simulation = firm_simulation()

    branch = simulation.get_branch("own_system", clone_system=True)

    assert firms(branch).entity in branch.tax_benefit_system.entities
    np.testing.assert_array_equal(
        branch.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


def test_reform_applied_in_place_rebinds_firms():
    simulation = firm_simulation()
    simulation.calculate("corporation_tax", PERIOD)

    simulation.apply_reform(REFORM)

    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [50.0, 12.5, 0.0]
    )
    np.testing.assert_array_equal(
        simulation.calculate("turnover", PERIOD), [1_000.0, 200.0, 0.0]
    )


def test_reformed_system_keeps_its_root_entities():
    reformed = HalveCorporationTax(FirmSystem())

    assert reformed.root_entity_keys == ["firm"]
    simulation = firm_simulation(system=reformed)
    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [50.0, 12.5, 0.0]
    )


def test_reform_simulation_current_law_copy_has_firms():
    simulation = FirmSimulation(situation=SITUATION, reform=REFORM)

    np.testing.assert_array_equal(
        simulation.calculate("corporation_tax", PERIOD), [50.0, 12.5, 0.0]
    )
    current_law = simulation.current_law_simulation()
    assert isinstance(firms(current_law), RootPopulation)
    assert firms(current_law).simulation is current_law
    assert firms(current_law).entity in current_law.tax_benefit_system.entities
    np.testing.assert_array_equal(
        current_law.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


def test_binding_drops_firm_holders_the_system_lacks():
    simulation = firm_simulation()
    simulation.calculate("corporation_tax", PERIOD)
    system = FirmSystem()
    del system.variables["corporation_tax"]

    simulation.tax_benefit_system = system
    simulation._bind_to_tax_benefit_system()

    assert "corporation_tax" not in firms(simulation)._holders
    assert firms(simulation).entity is system.root_entities[0]
    np.testing.assert_array_equal(
        simulation.calculate("profit", PERIOD), [400.0, 100.0, 0.0]
    )


# Exports and datasets


def test_person_level_exports_leave_out_firm_variables():
    simulation = firm_simulation()

    exported = simulation.to_input_dict()
    frame = simulation.to_input_dataframe()

    assert "salary" in exported
    assert "turnover" not in exported
    assert "costs" not in exported
    assert not any(column.startswith(("turnover", "costs")) for column in frame)
    assert any(column.startswith("salary") for column in frame)


def test_extract_person_leaves_out_firms():
    situation = firm_simulation().extract_person(0)

    assert "firms" not in situation
    assert set(situation["households"]["household"]["members"]) == {
        "person_1",
        "person_2",
    }


def test_dataset_of_arrays_loads_firms_from_their_ids():
    simulation = FirmSimulation(
        dataset=as_dataset_argument(firm_dataset(DATASET_ARRAYS))
    )

    assert firms(simulation).count == 2
    assert list(firms(simulation).ids) == [7, 8]
    np.testing.assert_array_equal(
        simulation.calculate("profit", PERIOD), [1_000.0, 200.0]
    )
    assert simulation.persons.count == 3


def test_dataset_without_firm_ids_has_no_firms():
    data = {
        key: value
        for key, value in DATASET_ARRAYS.items()
        if key not in ("firm_id", "turnover", "firm_weight")
    }

    simulation = FirmSimulation(dataset=as_dataset_argument(firm_dataset(data)))

    assert firms(simulation).count == 0


def test_dataset_with_firm_values_but_no_firm_ids_raises():
    data = {key: value for key, value in DATASET_ARRAYS.items() if key != "firm_id"}

    with pytest.raises(ValueError, match="firm_id"):
        FirmSimulation(dataset=as_dataset_argument(firm_dataset(data)))


def test_flat_file_with_firm_columns_raises():
    frame = pd.DataFrame(
        {
            "person_id__2024": [0, 1],
            "person_household_id__2024": [0, 0],
            "salary__2024": [1.0, 2.0],
            "turnover__2024": [3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match="flat file"):
        FirmSimulation(
            dataset=as_dataset_argument(Dataset.from_dataframe(frame, YEAR_KEY))
        )


def test_subsample_refuses_a_simulation_with_firms():
    simulation = FirmSimulation(
        dataset=as_dataset_argument(firm_dataset(DATASET_ARRAYS))
    )

    with pytest.raises(ValueError, match="root populations"):
        simulation.subsample(n=1)


def test_dump_and_restore_keep_firms(tmp_path):
    simulation = firm_simulation()
    simulation.calculate("corporation_tax", PERIOD)
    directory = tmp_path / "dump"

    simulation_dumper.dump_simulation(simulation, str(directory))
    restored = simulation_dumper.restore_simulation(str(directory), FirmSystem())

    assert firms(restored).count == 3
    np.testing.assert_array_equal(
        restored.calculate("corporation_tax", PERIOD), [100.0, 25.0, 0.0]
    )


# Weights


def test_microsimulation_weights_firms_by_their_own_weight():
    simulation = FirmMicrosimulation(
        dataset=as_dataset_argument(firm_dataset(DATASET_ARRAYS))
    )

    np.testing.assert_array_equal(
        simulation.get_weights("turnover", PERIOD), [3.0, 5.0]
    )
    assert simulation.calculate("turnover", PERIOD).sum() == 4_000.0
    np.testing.assert_array_equal(
        simulation.get_weights("salary", PERIOD), [1.0, 1.0, 1.0]
    )
