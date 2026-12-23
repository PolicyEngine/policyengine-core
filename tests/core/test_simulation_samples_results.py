"""What ``Simulation.extract_person`` and ``Simulation.subsample`` return and change.

Each test reaches one path of the two methods (written before they were split
into smaller methods) and checks its result: the situation ``extract_person``
returns, and the data, branches and current-law record ``subsample`` leaves.
The sampled households are those numpy's global generator draws for the seed
given, as they were when the tests were written.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.data import Dataset
from policyengine_core.entities import build_entity
from policyengine_core.errors import ReadOnlySimulationError
from policyengine_core.periods import ETERNITY, YEAR
from policyengine_core.simulations import Simulation
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable
from tests.fixtures import subsample_inputs

DATASET_YEAR = "2022"
REFORM: Any = {"taxes.income_tax_rate": {"2022-01-01": 0.42}}


def calculated(simulation: Any, variable: str, period: str) -> list[Any]:
    """Return the values ``simulation`` calculates for ``variable`` in ``period``."""
    return np.asarray(simulation.calculate(variable, period)).tolist()


def as_list(values: Any) -> list[Any]:
    """Return an array's values as a list of Python values."""
    return np.asarray(values).tolist()


Person = build_entity(key="person", plural="persons", label="Person", is_person=True)
Household = build_entity(
    key="household",
    plural="households",
    label="Household",
    roles=[{"key": "adult", "plural": "adults", "label": "Adults"}],
)
Family = build_entity(
    key="family",
    plural="families",
    label="Family",
    roles=[
        {"key": "head", "plural": "heads", "label": "Heads", "max": 1},
        {"key": "member", "plural": "members", "label": "Members"},
    ],
)

#: (name, entity, definition period, value type) of each variable of the
#: three-entity system.
THREE_ENTITY_VARIABLES = [
    ("person_id", Person, ETERNITY, int),
    ("person_household_id", Person, ETERNITY, int),
    ("person_family_id", Person, ETERNITY, int),
    ("household_id", Household, ETERNITY, int),
    ("family_id", Family, ETERNITY, int),
    ("household_weight", Household, YEAR, float),
    ("person_weight", Person, YEAR, float),
    ("family_weight", Family, YEAR, float),
    ("person_family_role", Person, YEAR, int),
    ("income", Person, YEAR, float),
]


def three_entity_system(*, family_role_variable: bool = True) -> TaxBenefitSystem:
    """Build a system of persons, households and families, without formulas."""
    system = TaxBenefitSystem([Person, Household, Family])
    for name, entity, definition_period, value_type in THREE_ENTITY_VARIABLES:
        if name == "person_family_role" and not family_role_variable:
            continue
        system.add_variable(
            type(
                name,
                (Variable,),
                {
                    "value_type": value_type,
                    "entity": entity,
                    "definition_period": definition_period,
                    "label": name,
                },
            )
        )
    return system


def three_entity_data(person_weights: list[float] | None = None) -> pd.DataFrame:
    """Return six people in three households and three families."""
    return pd.DataFrame(
        {
            "person_id__ETERNITY": [11, 12, 13, 14, 15, 16],
            "household_id__ETERNITY": [1, 1, 2, 2, 3, 3],
            "person_household_id__ETERNITY": [1, 1, 2, 2, 3, 3],
            "person_family_id__ETERNITY": [7, 8, 8, 9, 9, 9],
            "household_weight__2022": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
            "person_weight__2022": person_weights or [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "family_weight__2022": [0.0] * 6,
            "income__2022": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )


def three_entity_simulation(
    *, family_role_variable: bool = True, person_weights: list[float] | None = None
) -> Simulation:
    """Build the three-entity simulation from ``three_entity_data``.

    It holds no stored person and household IDs, and its family roles
    alternate between head and member.
    """
    simulation = Simulation(
        tax_benefit_system=three_entity_system(
            family_role_variable=family_role_variable
        ),
        dataset=Dataset.from_dataframe(three_entity_data(person_weights), DATASET_YEAR),
    )
    simulation.delete_arrays("person_id")
    simulation.delete_arrays("household_id")
    family_entity: Any = Family
    head, member = family_entity.flattened_roles
    families: Any = simulation.populations["family"]
    families.members_role = np.array(
        [head, head, member, head, member, member], dtype=object
    )
    return simulation


def sampled_data(simulation: Simulation) -> dict[str, list[Any]]:
    """Return the data ``subsample`` rebuilt the simulation from, by column."""
    dataset: Any = simulation.dataset
    frame = dataset.load()
    assert frame.attrs == {"policyengine_preserve_group_ids": True}
    return frame.to_dict(orient="list")


def template_data() -> pd.DataFrame:
    """Return five people in three households of the country template."""
    return pd.DataFrame(
        {
            "person_id__ETERNITY": [1, 2, 3, 4, 5],
            "household_id__ETERNITY": [1, 1, 2, 3, 3],
            "person_household_id__ETERNITY": [1, 1, 2, 3, 3],
            "household_weight__2022": [10.0, 10.0, 20.0, 30.0, 30.0],
            "salary__2022-01": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
        }
    )


def template_simulation(reform: Any = None) -> TemplateSimulation:
    return TemplateSimulation(
        dataset=Dataset.from_dataframe(template_data(), DATASET_YEAR), reform=reform
    )


# ----- extract_person ----- #

TEMPLATE_SITUATION = {
    "persons": {
        "a": {"salary": {"2022-01": 4000.0}, "age": {"2022-01": 40}},
        "b": {"salary": {"2022-01": 2500.0}},
        "c": {"salary": {"2022-01": 100.0}},
    },
    "households": {
        "h": {"parents": ["a", "b"], "accommodation_size": {"2022-01": 80.0}},
        "g": {"parents": ["c"]},
    },
}


def test_extract_person_gives_the_household_and_its_members_inputs():
    simulation = TemplateSimulation(situation=TEMPLATE_SITUATION)

    assert simulation.extract_person(0) == {
        "households": {
            "household": {
                "members": ["person_1", "person_2"],
                "accommodation_size": {"2022-01": 80.0},
            }
        },
        "persons": {
            "person_1": {"salary": {"2022-01": 4000.0}, "age": {"2022-01": 40}},
            "person_2": {"salary": {"2022-01": 2500.0}, "age": {"2022-01": 0}},
        },
    }
    assert simulation.extract_person(2) == {
        "households": {
            "household": {
                "members": ["person_3"],
                "accommodation_size": {"2022-01": 0.0},
            }
        },
        "persons": {
            "person_3": {"salary": {"2022-01": 100.0}, "age": {"2022-01": 0}},
        },
    }


def test_extract_person_leaves_out_excluded_entities_and_their_members():
    simulation = TemplateSimulation(situation=TEMPLATE_SITUATION)

    assert simulation.extract_person(1, exclude_entities=("household",)) == {
        "persons": {}
    }


def test_extract_person_skips_inputs_without_a_stored_period():
    simulation = TemplateSimulation(situation=TEMPLATE_SITUATION)
    simulation.delete_arrays("salary")
    simulation.delete_arrays("accommodation_size")

    assert simulation.extract_person(0) == {
        "households": {"household": {"members": ["person_1", "person_2"]}},
        "persons": {
            "person_1": {"age": {"2022-01": 40}},
            "person_2": {"age": {"2022-01": 0}},
        },
    }


def test_extract_person_joins_the_members_of_every_group():
    simulation = Simulation(
        tax_benefit_system=three_entity_system(),
        dataset=Dataset.from_dataframe(three_entity_data(), DATASET_YEAR),
    )
    person_inputs = {
        "person_2": {
            "person_id": {"ETERNITY": 12},
            "person_household_id": {"ETERNITY": 1},
            "person_family_id": {"ETERNITY": 8},
            "person_weight": {"2022": 2.0},
            "income": {"2022": 200.0},
        },
        "person_3": {
            "person_id": {"ETERNITY": 13},
            "person_household_id": {"ETERNITY": 2},
            "person_family_id": {"ETERNITY": 8},
            "person_weight": {"2022": 3.0},
            "income": {"2022": 300.0},
        },
        "person_4": {
            "person_id": {"ETERNITY": 14},
            "person_household_id": {"ETERNITY": 2},
            "person_family_id": {"ETERNITY": 9},
            "person_weight": {"2022": 4.0},
            "income": {"2022": 400.0},
        },
    }

    extracted = simulation.extract_person(2)

    assert extracted == {
        "households": {
            "household": {
                "members": ["person_3", "person_4"],
                "household_id": {"ETERNITY": 2},
                "household_weight": {"2022": 20.0},
            }
        },
        "families": {
            "family": {
                "members": ["person_2", "person_3"],
                "family_weight": {"2022": 0.0},
            }
        },
        "persons": person_inputs,
    }
    assert list(extracted["persons"]) == ["person_2", "person_3", "person_4"]
    # JSON values: numpy numbers come back as Python numbers.
    assert type(extracted["persons"]["person_2"]["person_id"]["ETERNITY"]) is int
    assert type(extracted["persons"]["person_2"]["income"]["2022"]) is float
    assert simulation.extract_person(2, exclude_entities=("family",)) == {
        "households": {
            "household": {
                "members": ["person_3", "person_4"],
                "household_id": {"ETERNITY": 2},
                "household_weight": {"2022": 20.0},
            }
        },
        "persons": {name: person_inputs[name] for name in ("person_3", "person_4")},
    }


# ----- subsample: the sampled data ----- #


def test_subsample_draws_households_by_weight_and_returns_the_simulation():
    simulation = subsample_inputs.build()
    calculation_period = simulation.default_calculation_period
    store_history = simulation._store_history
    user_input_keys = simulation._user_input_keys

    result = simulation.subsample(n=4, seed=1, time_period="2022")

    assert result is simulation
    assert sampled_data(simulation) == {
        "person_id__ETERNITY": [6, 7, 8, 10],
        "household_id__ETERNITY": [3, 4, 4, 6],
        "household_weight__2022": [525.0, 525.0, 525.0, 1050.0],
        "person_household_id__ETERNITY": [3, 4, 4, 6],
        "base__2022": [60.0, 70.0, 80.0, 100.0],
        "overridden__2022": [5.0, 6.0, 7.0, 9.0],
        "person_household_role__eternity": ["", "", "", ""],
    }
    assert simulation.default_calculation_period == calculation_period
    assert simulation._store_history is not store_history
    assert simulation._user_input_keys is not user_input_keys
    assert calculated(simulation, "base", "2022") == [60.0, 70.0, 80.0, 100.0]
    assert simulation.branches == {}


def test_subsample_without_quantizing_scales_each_households_weight():
    simulation = subsample_inputs.build()

    simulation.subsample(n=4, seed=1, time_period="2022", quantize_weights=False)

    assert sampled_data(simulation) == {
        "person_id__ETERNITY": [1, 2, 3, 4, 5, 6, 10],
        "household_id__ETERNITY": [1, 1, 2, 2, 2, 3, 6],
        "household_weight__2022": [175.0, 175.0, 350.0, 350.0, 350.0, 525.0, 1050.0],
        "person_household_id__ETERNITY": [1, 1, 2, 2, 2, 3, 6],
        "base__2022": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 100.0],
        "overridden__2022": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0],
        "person_household_role__eternity": ["", "", "", "", "", "", ""],
    }


def test_subsample_takes_a_fraction_of_the_households():
    simulation = subsample_inputs.build()

    simulation.subsample(frac=0.5, seed="abc")

    assert sampled_data(simulation) == {
        "person_id__ETERNITY": [7, 8, 9, 10],
        "household_id__ETERNITY": [4, 4, 5, 6],
        "household_weight__2022": [700.0, 700.0, 700.0, 700.0],
        "person_household_id__ETERNITY": [4, 4, 5, 6],
        "base__2022": [70.0, 80.0, 90.0, 100.0],
        "overridden__2022": [6.0, 7.0, 8.0, 9.0],
        "person_household_role__eternity": ["", "", "", ""],
    }


def test_subsample_seeds_with_the_dataset_name_by_default():
    simulation = subsample_inputs.build()

    simulation.subsample(n=3)

    assert sampled_data(simulation) == {
        "person_id__ETERNITY": [3, 4, 5, 6, 9],
        "household_id__ETERNITY": [2, 2, 2, 3, 5],
        "household_weight__2022": [700.0, 700.0, 700.0, 700.0, 700.0],
        "person_household_id__ETERNITY": [2, 2, 2, 3, 5],
        "base__2022": [30.0, 40.0, 50.0, 60.0, 90.0],
        "overridden__2022": [2.0, 3.0, 4.0, 5.0, 8.0],
        "person_household_role__eternity": ["", "", "", "", ""],
    }


def test_subsample_needs_a_count_or_a_fraction():
    simulation = subsample_inputs.build()

    with pytest.raises(ValueError, match=r"^Either n or frac must be provided\.$"):
        simulation.subsample(seed=1, time_period="2022")


def test_subsample_refuses_a_read_only_simulation():
    simulation = subsample_inputs.build()
    simulation.make_read_only()

    with pytest.raises(ReadOnlySimulationError, match="subsample"):
        simulation.subsample(n=2, seed=1, time_period="2022")


def test_subsample_keeps_structure_no_input_holds_and_rescales_each_weight():
    simulation = three_entity_simulation()

    simulation.subsample(n=2, seed="s", time_period="2022")

    assert sampled_data(simulation) == {
        "person_household_id__ETERNITY": [1, 1, 2, 2],
        "person_family_id__ETERNITY": [7, 8, 8, 9],
        "household_weight__2022": [30.0, 30.0, 30.0, 30.0],
        "person_weight__2022": [5.25, 5.25, 5.25, 5.25],
        "family_weight__2022": [0.0, 0.0, 0.0, 0.0],
        "income__2022": [100.0, 200.0, 300.0, 400.0],
        "person_id__eternity": [11, 12, 13, 14],
        "person_household_role__eternity": ["", "", "", ""],
        "person_family_role__2022": [0, 0, 1, 0],
    }


def test_subsample_keeps_role_keys_without_a_role_variable():
    simulation = three_entity_simulation(family_role_variable=False)

    simulation.subsample(n=2, seed="s", time_period="2022", quantize_weights=False)

    assert sampled_data(simulation) == {
        "person_household_id__ETERNITY": [1, 1, 3, 3],
        "person_family_id__ETERNITY": [7, 8, 9, 9],
        "household_weight__2022": [15.0, 15.0, 45.0, 45.0],
        "person_weight__2022": [1.5, 3.0, 7.5, 9.0],
        "family_weight__2022": [0.0, 0.0, 0.0, 0.0],
        "income__2022": [100.0, 200.0, 500.0, 600.0],
        "person_id__eternity": [11, 12, 15, 16],
        "person_household_role__eternity": ["", "", "", ""],
        "person_family_role__eternity": ["head", "head", "member", "member"],
    }


def test_subsample_refuses_a_weight_total_the_sample_cannot_keep():
    simulation = three_entity_simulation(person_weights=[0.0, 0.0, 3.0, 4.0, 0.0, 0.0])

    with pytest.raises(
        ValueError,
        match=(
            r"^Cannot preserve person_weight__2022 total: the retained entities "
            r"have zero weight\. Use quantize_weights=True or a different sample\.$"
        ),
    ):
        simulation.subsample(n=2, seed="s", time_period="2022", quantize_weights=False)


# ----- subsample: branches and the current-law copy ----- #


def test_subsample_builds_a_built_current_law_copy_again_from_the_sample():
    simulation = template_simulation(REFORM)
    record = simulation._current_law_source()
    copy = simulation.baseline
    simulation.get_branch("other")

    simulation.subsample(n=2, seed="b", time_period="2022")

    assert sorted(simulation.branches) == ["baseline"]
    rebuilt = simulation.branches["baseline"]
    assert rebuilt is not copy
    new_record = simulation._current_law_source()
    assert new_record is not record
    assert new_record.simulation is rebuilt
    assert new_record.owner is simulation
    assert new_record.compares
    assert not new_record.assigned
    assert rebuilt.tax_benefit_system is simulation.default_tax_benefit_system_instance
    assert rebuilt.parent_branch is simulation
    assert rebuilt.branch_name == "baseline"
    assert as_list(simulation.persons.ids) == [1, 2, 4, 5]
    assert rebuilt.persons.count == 4
    assert calculated(simulation, "income_tax", "2022-01") == [
        420.0,
        840.0,
        1680.0,
        2100.0,
    ]
    assert calculated(rebuilt, "income_tax", "2022-01") == [
        150.0,
        300.0,
        600.0,
        750.0,
    ]


def test_subsample_leaves_a_current_law_copy_not_built_yet():
    simulation = template_simulation(REFORM)
    record = simulation._current_law_source()

    simulation.subsample(n=2, seed="b", time_period="2022")

    assert simulation.branches == {}
    assert simulation._current_law_source() is record
    assert record.simulation is None


def test_subsample_rebuilds_a_registered_baseline_branch_with_its_system():
    simulation = template_simulation()
    record = simulation._current_law_source()
    registered = simulation.get_branch("baseline", clone_system=True)

    simulation.subsample(n=2, seed="b", time_period="2022")

    assert sorted(simulation.branches) == ["baseline"]
    rebuilt = simulation.branches["baseline"]
    assert rebuilt is not registered
    assert rebuilt.tax_benefit_system is registered.tax_benefit_system
    assert rebuilt.parent_branch is simulation
    assert rebuilt.persons.count == 4
    assert simulation._current_law_source() is record


def test_subsample_rebuilds_an_assigned_baseline_in_a_new_record():
    simulation = template_simulation()
    registered = simulation.get_branch("baseline", clone_system=True)
    simulation.baseline = registered
    record = simulation._current_law_source()

    simulation.subsample(n=2, seed="b", time_period="2022")

    rebuilt = simulation.branches["baseline"]
    assert rebuilt is not registered
    assert rebuilt.tax_benefit_system is registered.tax_benefit_system
    new_record = simulation._current_law_source()
    assert new_record is not record
    assert new_record.simulation is rebuilt
    assert new_record.owner is simulation
    assert new_record.compares
    assert new_record.assigned
