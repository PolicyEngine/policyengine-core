"""``subsample`` keeps the roles members were loaded with.

The rebuild reads each member's role from a ``person_<entity>_role`` column.
That column used to be carried only when the system defined a variable of
that name, so a system without one rebuilt every member with the default
role: silently on master, and as a capacity error once implicit defaults
are capacity-checked (review P3-1 on PolicyEngine/policyengine-core#595).
Person and membership IDs had the same gap.
"""

import logging
from copy import copy

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template.entities import Person
from policyengine_core.country_template.variables.ids import (
    person_household_id,
    person_id,
)
from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.periods import ETERNITY, YEAR
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable
from tests.fixtures.subsample_roles import (
    DATASET_YEAR,
    NO_ROLE,
    ROLE,
    UNKNOWN_COLUMN_WARNING,
    assert_roles_kept,
    dataframe,
    integer_role,
    load,
    load_dataframe,
    role_counts,
    role_keys,
    role_system,
    roles_by_person,
    source_roles,
)

HOUSEHOLDS = [
    ["first_parent", "second_parent", "child", "child"],
    ["first_parent", "child"],
    ["first_parent", "lodger"],
    ["second_parent", "first_parent", "child", "parent"],
    ["child"],
]
# Shuffled so that a household's members are not adjacent rows.
ORDER = [7, 0, 12, 3, 9, 1, 5, 10, 2, 8, 11, 4, 6]


def test_review_reproduction_keeps_explicit_roles():
    """The reviewed case: no role variable and a bounded default role."""
    data = pd.DataFrame(
        {
            f"person_id__{DATASET_YEAR}": [0, 1, 2, 3],
            f"person_household_id__{DATASET_YEAR}": [0, 0, 0, 1],
            f"{ROLE}__{DATASET_YEAR}": [
                "first_parent",
                "child",
                "child",
                "first_parent",
            ],
            f"household_weight__{DATASET_YEAR}": [1.0, 1.0, 1.0, 1.0],
        }
    )
    simulation = load_dataframe(data, default_role="first_parent")
    assert role_counts(simulation) == {
        "first_parent": [1, 1],
        "second_parent": [0, 0],
        "child": [2, 0],
    }

    simulation.subsample(n=2, seed=0)

    # Master rebuilt everyone as first_parent: first_parent [3, 1], child [0, 0].
    assert simulation.household.count == 2
    assert role_counts(simulation) == {
        "first_parent": [1, 1],
        "second_parent": [0, 0],
        "child": [2, 0],
    }
    assert roles_by_person(simulation) == {
        0: "first_parent",
        1: "child",
        2: "child",
        3: "first_parent",
    }


@pytest.mark.parametrize("role_variable", ["absent", "string"])
@pytest.mark.parametrize("role_column", [ROLE, "role"])
@pytest.mark.parametrize("default_role", ["first_parent", "child", "parent", None])
def test_explicit_roles_survive_subsample(role_variable, role_column, default_role):
    simulation = load(
        HOUSEHOLDS,
        role_variable=role_variable,
        role_column=role_column,
        default_role=default_role,
        order=ORDER,
    )
    assert_roles_kept(simulation, HOUSEHOLDS)
    assert simulation.household.count == len(HOUSEHOLDS)

    simulation.subsample(n=8, seed="roles", time_period=DATASET_YEAR)

    assert simulation.household.count >= 2
    assert_roles_kept(simulation, HOUSEHOLDS)


def test_roles_survive_repeated_subsamples():
    simulation = load(HOUSEHOLDS, order=ORDER, default_role="child")
    for n, seed in [(8, "first"), (3, "second"), (2, "third")]:
        simulation.subsample(n=n, seed=seed, time_period=DATASET_YEAR)
        assert_roles_kept(simulation, HOUSEHOLDS)


def test_rebuilt_dataset_carries_role_keys():
    simulation = load(HOUSEHOLDS, order=ORDER)
    simulation.subsample(n=8, seed="roles", time_period=DATASET_YEAR)

    data = simulation.dataset.load()
    [role_column] = [column for column in data if column.split("__")[0] == ROLE]
    [id_column] = [column for column in data if column.split("__")[0] == "person_id"]
    assert role_column == f"{ROLE}__{ETERNITY}"
    expected = source_roles(HOUSEHOLDS)
    people = data[id_column].tolist()
    assert dict(zip(people, data[role_column].tolist())) == {
        person: expected[person] for person in people
    }


@pytest.mark.parametrize("missing", ["person_id", "person_household_id"])
def test_structural_ids_without_variables_survive_subsample(missing):
    """Master raised: ``KeyError`` mid-rebuild, or ``IndexError``."""
    system = role_system("absent")
    del system.variables[missing]
    simulation = load(HOUSEHOLDS, order=ORDER, system=system)
    source_ids = sorted(simulation.persons.ids.tolist())

    simulation.subsample(n=8, seed="roles", time_period=DATASET_YEAR)

    assert set(simulation.persons.ids.tolist()) <= set(source_ids)
    assert_roles_kept(simulation, HOUSEHOLDS)


@pytest.mark.parametrize("unmatched", ["lodger", "parent"])
def test_integer_role_variable_rejects_roleless_members_before_changing_anything(
    unmatched,
):
    """An integer role column cannot say "no role"; master wrote role 0."""
    households = [["first_parent", "child"], ["first_parent", unmatched]]
    simulation = load(households, role_variable="integer", role_column="role")
    dataset = simulation.dataset
    persons = simulation.persons.ids.tolist()
    roles = role_keys(simulation).tolist()
    weights = simulation.calculate("household_weight", DATASET_YEAR).tolist()

    with pytest.raises(ValueError, match="integer role variable.*no role"):
        simulation.subsample(n=2, seed="roles", time_period=DATASET_YEAR)

    assert simulation.dataset is dataset
    assert simulation.persons.ids.tolist() == persons
    assert role_keys(simulation).tolist() == roles
    assert simulation.calculate("household_weight", DATASET_YEAR).tolist() == weights


@pytest.mark.parametrize("detach_role", [False, True], ids=["canonical", "detached"])
def test_integer_role_variable_carries_flattened_roles(detach_role):
    households = [["first_parent", "second_parent", "child"], ["child", "first_parent"]]
    simulation = load(households, role_variable="integer", role_column="role")
    if detach_role:
        roles = simulation.household.members_role
        second_parent = roles[1]
        roles[1] = copy(second_parent)
        assert roles[1] is not second_parent
        assert roles[1].key == second_parent.key == "second_parent"

    simulation.subsample(n=4, seed="roles", time_period=DATASET_YEAR)

    assert_roles_kept(simulation, households)


def system_with_role_keys(keys):
    household = build_entity(
        "household", "households", "Household", roles=[{"key": key} for key in keys]
    )

    class household_weight(Variable):
        entity = household
        value_type = float
        definition_period = YEAR
        label = "Household weight"

    system = TaxBenefitSystem([Person, household])
    system.add_variables(person_id, person_household_id, household_weight)
    return system


def test_integer_role_indices_keep_distinct_slots_with_the_same_key():
    system = system_with_role_keys(["adult", "adult", "child"])
    system.add_variable(integer_role)
    simulation = load([[0, 1]], role_column="role", system=system)

    def counts_by_slot():
        household = simulation.household
        return [
            household.nb_persons(role).tolist()
            for role in household.entity.flattened_roles
        ]

    assert counts_by_slot() == [[1], [1], [0]]
    simulation.subsample(n=1, seed=0)
    assert counts_by_slot() == [[1], [1], [0]]


def test_unmatched_role_stays_unmatched_when_empty_key_is_a_role():
    simulation = load(
        [["unknown", "child"]],
        role_column="role",
        system=system_with_role_keys(["", "child"]),
    )
    assert simulation.household.members_role.tolist() == [
        0,
        simulation.household.entity.CHILD,
    ]

    simulation.subsample(n=1, seed=0)

    assert simulation.household.members_role.tolist() == [
        0,
        simulation.household.entity.CHILD,
    ]


def test_recorded_role_input_takes_precedence_over_loaded_roles():
    simulation = load(
        [["first_parent", "child"]], role_variable="integer", role_column="role"
    )
    assert roles_by_person(simulation) == {100: "first_parent", 101: "child"}
    simulation.set_input(ROLE, ETERNITY, [2, 0])

    assert simulation.subsample(n=1, seed=0) is simulation

    assert roles_by_person(simulation) == {100: "child", 101: "first_parent"}


def test_recorded_membership_can_change_the_sampled_household_partition():
    simulation = load([["first_parent", "child"]])
    assert simulation.persons.ids.tolist() == [100, 101]
    assert simulation.household.members_entity_id.tolist() == [0, 0]
    simulation.set_input("person_household_id", ETERNITY, [10, 20])

    simulation.subsample(n=1, seed=0)

    assert simulation.persons.ids.tolist() == [100]


def test_recorded_annual_roles_reload_in_period_order():
    class person_household_role(Variable):
        value_type = str
        entity = Person
        definition_period = YEAR
        label = "Annual household role"

    system = role_system("string")
    system.replace_variable(person_household_role)
    system.load_extension("policyengine_core.extension_template")
    data = dataframe([["first_parent", "child"]], role_column=None)
    data[f"{ROLE}__2025"] = ["first_parent", "child"]
    data[f"{ROLE}__2024"] = ["child", "child"]
    data["age__2024"] = [30, 7]
    data["salary__2024"] = [0, 0]
    simulation = load_dataframe(data, system=system)
    assert role_keys(simulation).tolist() == ["first_parent", "child"]
    assert simulation.calculate("parenting_allowance", "2024-01").tolist() == [600]
    assert simulation.calculate("local_town_child_allowance", "2024-01").tolist() == [
        100
    ]

    simulation.subsample(n=1, seed=0)

    assert role_keys(simulation).tolist() == ["child", "child"]
    assert simulation.calculate("parenting_allowance", "2024-01").tolist() == [0]
    assert simulation.calculate("local_town_child_allowance", "2024-01").tolist() == [
        200
    ]


def unknown_column_warnings(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if UNKNOWN_COLUMN_WARNING in record.getMessage()
    ]


@pytest.mark.parametrize("role_column", [ROLE, "role"])
def test_structural_columns_are_not_reported_as_ignored(caplog, role_column):
    """The loader reads these columns, though no variable has their name."""
    system = role_system("absent")
    del system.variables["person_household_id"]
    with caplog.at_level(logging.WARNING):
        simulation = load(HOUSEHOLDS, role_column=role_column, system=system)

    assert unknown_column_warnings(caplog) == []
    assert_roles_kept(simulation, HOUSEHOLDS)


@pytest.mark.parametrize("role_column", [ROLE, "role", None])
def test_carried_role_columns_are_not_reported_as_ignored(caplog, role_column):
    """Like a system with no role variables (policyengine-us, for instance),
    whose subsample now carries a role column per group entity."""
    households = HOUSEHOLDS if role_column else [["child"] * 3, ["child"], ["child"]]
    simulation = load(households, role_column=role_column, default_role="child")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        simulation.subsample(n=8, seed="roles", time_period=DATASET_YEAR)

    assert unknown_column_warnings(caplog) == []
    assert_roles_kept(simulation, households)


def test_unknown_columns_are_still_reported_beside_structural_ones(caplog):
    data = load(HOUSEHOLDS).dataset.load()
    data[f"a_removed_input__{DATASET_YEAR}"] = 1.0
    with caplog.at_level(logging.WARNING):
        load_dataframe(data)

    [warning] = unknown_column_warnings(caplog)
    assert "1 column(s)" in warning
    assert f"a_removed_input__{DATASET_YEAR}" in warning
    assert ROLE not in warning


def test_unused_period_role_column_is_reported(caplog):
    households = [["first_parent", "child"]]
    data = dataframe(households)
    loaded_column = f"{ROLE}__{DATASET_YEAR}"
    unused_column = f"{ROLE}__2025"
    data[unused_column] = ["child", "first_parent"]

    with caplog.at_level(logging.WARNING):
        simulation = load_dataframe(data)

    [warning] = unknown_column_warnings(caplog)
    assert "1 column(s)" in warning
    assert unused_column in warning
    assert loaded_column not in warning
    assert_roles_kept(simulation, households)


def role_arrays(data, data_format):
    if data_format == Dataset.TIME_PERIOD_ARRAYS:
        data = {
            name: {DATASET_YEAR if name == "household_weight" else ETERNITY: values}
            for name, values in data.items()
        }
    return type(
        "RoleArrays",
        (Dataset,),
        {
            "name": "role_arrays",
            "label": "Role arrays",
            "data_format": data_format,
            "file_path": "dataframe",
            "time_period": DATASET_YEAR,
            "load": lambda self: data,
        },
    )()


@pytest.mark.parametrize("data_format", [Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS])
def test_array_role_column_is_used_and_not_reported(caplog, data_format):
    frame = load(HOUSEHOLDS).dataset.load()
    data = {column.split("__")[0]: frame[column].values for column in frame}
    data["household_id"] = [10, 20, 30, 40, 50]
    data["household_weight"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    dataset = role_arrays(data, data_format)
    simulation_class = type(load(HOUSEHOLDS))
    with caplog.at_level(logging.WARNING):
        simulation = simulation_class(
            tax_benefit_system=role_system("absent"), dataset=dataset
        )

    assert unknown_column_warnings(caplog) == []
    assert_roles_kept(simulation, HOUSEHOLDS)
    assert NO_ROLE in role_keys(simulation).tolist()


@pytest.mark.parametrize("data_format", [Dataset.ARRAYS, Dataset.TIME_PERIOD_ARRAYS])
def test_repeated_sampling_keeps_unbacked_membership_ids(data_format):
    system = role_system("absent")
    for name in ("person_id", "person_household_id", "household_id"):
        del system.variables[name]
    data = {
        "person_id": np.array([100, 101, 102]),
        "household_id": np.array([10, 20]),
        "person_household_id": np.array([10, 10, 20]),
        ROLE: np.array(["first_parent", "child", "first_parent"]),
        "household_weight": np.array([1.0, 1.0]),
    }
    simulation = Simulation(
        tax_benefit_system=system, dataset=role_arrays(data, data_format)
    )

    def assert_loaded_ids(simulation):
        assert simulation.persons.ids.tolist() == [100, 101, 102]
        household = simulation.household
        assert household.ids[household.members_entity_id].tolist() == [10, 10, 20]
        assert role_keys(simulation).tolist() == [
            "first_parent",
            "child",
            "first_parent",
        ]

    assert_loaded_ids(simulation)
    for _ in range(2):
        simulation.subsample(n=2, seed=0)
        assert simulation.dataset.data_format == Dataset.FLAT_FILE
        assert_loaded_ids(simulation)
        frame = simulation.dataset.load()
        assert frame[f"person_household_id__{ETERNITY}"].tolist() == [10, 10, 20]

    assert_loaded_ids(Simulation(tax_benefit_system=system, dataset=simulation.dataset))
