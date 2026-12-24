"""What ``SimulationBuilder.build_from_entities`` and ``expand_axes`` build.

Written before the two methods were split into smaller methods: each test
reaches one of their paths and checks the simulation built, the builder's
entities and inputs, and the errors raised. ``init_variable_values``, whose
loop variable was renamed, is reached through ``build_from_entities``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template.reforms.add_new_tax import add_new_tax
from policyengine_core.errors import ReadOnlySimulationError, SituationParsingError
from policyengine_core.simulations import Simulation, SimulationBuilder

PERIOD = "2022-01"
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: 10.0}},
        "b": {"has_car": {PERIOD: "false"}},
        "c": {"salary": 30.0},
    },
    "households": {
        "h1": {"parents": ["a", "b"], "rent": {PERIOD: 500.0}},
        "h2": {"parents": ["c"]},
    },
}


def calculated(simulation: Any, variable: str, period: str) -> list[Any]:
    """Return the values ``simulation`` calculates for ``variable`` in ``period``."""
    return np.asarray(simulation.calculate(variable, period)).tolist()


def as_list(values: Any) -> list[Any]:
    """Return an array's values as a list of Python values."""
    return np.asarray(values).tolist()


class _ListSystem(CountryTaxBenefitSystem):
    """Its situation preprocessing returns a list."""

    def preprocess_situation(self, situation: Any, default_period: Any = None) -> Any:
        return [situation]


@pytest.fixture(scope="module")
def system():
    return add_new_tax(CountryTaxBenefitSystem())


def _builder() -> SimulationBuilder:
    builder = SimulationBuilder()
    builder.set_default_period(PERIOD)
    return builder


def _rows(builder: SimulationBuilder) -> dict[str, dict[str, list[int]]]:
    """List the rows whose own values each buffered input holds, by period."""
    return {
        name: {key: sorted(rows) for key, (_array, rows) in noted.items()}
        for name, noted in builder.input_rows.items()
    }


# ----- build_from_entities ----- #


def test_build_from_entities_builds_a_new_simulation(system):
    builder = _builder()
    situation: Any = {
        name: {key: dict(value) for key, value in group.items()}
        for name, group in SITUATION.items()
    }

    simulation = builder.build_from_entities(system, situation)

    assert isinstance(simulation, Simulation)
    assert simulation.tax_benefit_system is system
    assert list(simulation.persons.ids) == ["a", "b", "c"]
    assert calculated(simulation, "salary", PERIOD) == [10.0, 0.0, 30.0]
    assert calculated(simulation, "has_car", PERIOD) == [True, False, True]
    assert calculated(simulation, "rent", PERIOD) == [500.0, 0.0]
    assert as_list(simulation.populations["household"].members_entity_id) == [
        0,
        0,
        1,
    ]
    assert simulation.input_variables == []
    assert builder.persons_plural == "persons"
    assert builder.entity_ids == {
        "persons": ["a", "b", "c"],
        "households": ["h1", "h2"],
    }
    assert builder.variable_entities["rent"].key == "household"
    assert builder.variable_entities["salary"].key == "person"
    assert builder.has_axes is False
    # The situation given is copied before its text flags are read.
    assert situation["persons"]["b"]["has_car"] == {PERIOD: "false"}


def test_build_from_entities_builds_into_a_simulation_given(system):
    simulation = Simulation(
        tax_benefit_system=system, populations=system.instantiate_entities()
    )

    built = _builder().build_from_entities(system, SITUATION, simulation)

    assert built is simulation
    assert calculated(simulation, "salary", PERIOD) == [10.0, 0.0, 30.0]


def test_build_from_entities_puts_people_without_a_group_in_one(system):
    builder = _builder()

    simulation = builder.build_from_entities(system, {"persons": {"a": {}, "b": {}}})

    assert builder.entity_ids == {"persons": ["a", "b"], "households": ["household"]}
    assert simulation.populations["household"].count == 1
    assert [role.key for role in as_list(builder.roles["households"])] == [
        "first_parent",
        "second_parent",
    ]


def test_build_from_entities_expands_the_situations_axes(system):
    builder = _builder()
    situation = dict(
        SITUATION,
        axes=[[{"name": "salary", "count": 2, "min": 0, "max": 100, "index": 2}]],
    )

    simulation = builder.build_from_entities(system, situation)

    assert builder.has_axes is True
    assert builder.axes == situation["axes"]
    assert simulation.persons.count == 6
    assert calculated(simulation, "salary", PERIOD) == [
        10.0,
        0.0,
        0.0,
        10.0,
        0.0,
        100.0,
    ]
    assert "axes" in situation


def test_build_from_entities_refuses_a_read_only_simulation(system):
    simulation = Simulation(
        tax_benefit_system=system, populations=system.instantiate_entities()
    )
    simulation.make_read_only()

    with pytest.raises(
        ReadOnlySimulationError, match=r"SimulationBuilder\.build_from_entities"
    ):
        _builder().build_from_entities(system, SITUATION, simulation)


def test_build_from_entities_refuses_a_situation_that_is_not_a_dict(system):
    not_a_dict: Any = [1]

    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(system, not_a_dict)

    assert error.value.error == {
        "error": "Invalid type: must be of type 'Object'. You passed [1], "
        "of type <class 'list'>."
    }


def test_build_from_entities_refuses_preprocessing_that_is_not_a_dict():
    with pytest.raises(
        TypeError,
        match=r"^_ListSystem\.preprocess_situation must return a dict, not list\.$",
    ):
        _builder().build_from_entities(_ListSystem(), SITUATION)


def test_build_from_entities_refuses_entities_the_system_lacks(system):
    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(
            system, {"persons": {"a": {}}, "companies": {}, "firms": {}}
        )

    # The defined entities come from a set, so their order varies by process.
    assert error.value.error in [
        {
            "companies": "Some entities in the situation are not defined in the "
            "loaded tax and benefit system.These entities are not found: "
            f"companies, firms.The defined entities are: {defined}."
        }
        for defined in ("persons, households", "households, persons")
    ]


def test_build_from_entities_needs_a_person(system):
    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(system, {"persons": {}})

    assert error.value.error == {
        "persons": "No person found. At least one person must be defined to "
        "run a simulation."
    }


def test_build_from_entities_keeps_the_count_of_a_simulation_with_inputs(system):
    simulation = _builder().build_from_entities(system, SITUATION)

    with pytest.raises(
        ValueError,
        match=(
            r"^Cannot change the number of persons from 3 to 1 in a simulation "
            r"with inputs or results\. Build a new simulation instead\.$"
        ),
    ):
        _builder().build_from_entities(
            system,
            {"persons": {"z": {}}, "households": {"h": {"parents": ["z"]}}},
            simulation,
        )


def test_build_from_entities_names_the_input_of_a_period_mismatch(system):
    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(
            system,
            {
                "persons": {"a": {}, "b": {"salary": {"ETERNITY": 100}}},
                "households": {"h": {"parents": ["a", "b"]}},
            },
        )

    assert error.value.error == {
        "persons": {
            "b": {
                "salary": {
                    "ETERNITY": "Unable to set a value for variable salary for "
                    "periods.ETERNITY. salary is only defined for months. "
                    "Please adapt your input."
                }
            }
        }
    }


def test_init_variable_values_reports_where_an_input_is_wrong(system):
    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(
            system,
            {
                "persons": {"a": {"rent": {PERIOD: 1.0}}},
                "households": {"h": {"parents": ["a"]}},
            },
        )
    assert list(error.value.error) == ["persons"]
    assert list(error.value.error["persons"]["a"]) == ["rent"]

    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(
            system, {"persons": {"a": {"no_such_variable": {PERIOD: 1.0}}}}
        )
    assert error.value.code == 404

    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().add_person_entity(
            system.person_entity, {"a": {"salary": 1.0}}
        )
    assert error.value.error == {
        "persons": {
            "a": {
                "salary": "Can't deal with type: expected object. Input variables "
                "should be set for specific periods. For instance: {'salary': "
                "{'2017-01': 2000, '2017-02': 2500}}, or {'birth_date': "
                "{'ETERNITY': '1980-01-01'}}."
            }
        }
    }

    with pytest.raises(SituationParsingError) as error:
        _builder().build_from_entities(
            system, {"persons": {"a": {"salary": {"not a period": 1.0}}}}
        )
    assert list(error.value.error["persons"]["a"]) == ["salary"]


def test_init_variable_values_buffers_each_period_given(system):
    builder = _builder()

    builder.add_person_entity(
        system.person_entity,
        {"a": {"salary": 1.0}, "b": {"salary": {PERIOD: 2.0, "2022-02": None}}},
    )

    assert {
        name: {key: as_list(array) for key, array in by_period.items()}
        for name, by_period in builder.input_buffer.items()
    } == {"salary": {PERIOD: [1.0, 2.0]}}
    assert _rows(builder) == {"salary": {PERIOD: [0, 1]}}


# ----- expand_axes ----- #


def _axes_builder(system: Any) -> SimulationBuilder:
    """Three people in two households, with a salary and a rent given."""
    entities = {entity.key: entity for entity in system.entities}
    builder = _builder()
    builder.add_person_entity(
        entities["person"], {"a": {"salary": {PERIOD: 10.0}}, "b": {}, "c": {}}
    )
    builder.add_group_entity(
        "persons",
        ["a", "b", "c"],
        entities["household"],
        {
            "h1": {"parents": ["a", "b"], "rent": {PERIOD: 500.0}},
            "h2": {"parents": ["c"]},
        },
    )
    for name in ("salary", "rent", "has_car"):
        builder.register_variable(name, entities[system.get_variable(name).entity.key])
    return builder


def test_expand_axes_moves_parallel_axes_together(system):
    builder = _axes_builder(system)
    builder.add_parallel_axis(
        {"name": "salary", "count": 3, "min": 0, "max": 200, "index": 1}
    )
    builder.add_parallel_axis(
        {
            "name": "rent",
            "count": 3,
            "min": 100,
            "max": 300,
            "period": PERIOD,
            "index": 1,
        }
    )

    builder.expand_axes()

    assert as_list(builder.get_input("salary", PERIOD)) == [
        10.0,
        0.0,
        0.0,
        10.0,
        100.0,
        0.0,
        10.0,
        200.0,
        0.0,
    ]
    assert as_list(builder.get_input("rent", PERIOD)) == [
        500.0,
        100.0,
        500.0,
        200.0,
        500.0,
        300.0,
    ]
    assert builder.axes_entity_counts == {"persons": 9, "households": 6}
    assert builder.axes_entity_ids == {
        "persons": ["a0", "b0", "c0", "a1", "b1", "c1", "a2", "b2", "c2"],
        "households": ["h10", "h20", "h11", "h21", "h12", "h22"],
    }
    assert builder.axes_roles["persons"] == []
    assert [role.key for role in as_list(builder.axes_roles["households"])] == [
        "first_parent",
        "second_parent",
        "first_parent",
    ] * 3
    assert builder.axes_memberships == {"households": [0, 0, 1, 2, 2, 3, 4, 4, 5]}
    assert _rows(builder) == {"salary": {PERIOD: [0, 1]}, "rent": {PERIOD: [0, 1]}}
    assert builder.has_axes is True


def test_expand_axes_spans_a_grid_of_perpendicular_axes(system):
    builder = _axes_builder(system)
    builder.add_parallel_axis({"name": "salary", "count": 2, "min": 0, "max": 100})
    builder.add_perpendicular_axis({"name": "rent", "count": 3, "min": 0, "max": 300})
    builder.add_parallel_axis(
        {"name": "has_car", "count": 2, "min": "false", "max": "true"}
    )
    axes_before = [[dict(axis) for axis in group] for group in builder.axes]

    builder.expand_axes()

    assert as_list(builder.get_input("salary", PERIOD)) == [
        0.0,
        0.0,
        0.0,
        100.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        100.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        100.0,
        0.0,
        0.0,
    ]
    assert as_list(builder.get_input("rent", PERIOD)) == [
        0.0,
        0.0,
        0.0,
        0.0,
        150.0,
        0.0,
        150.0,
        0.0,
        300.0,
        0.0,
        300.0,
        0.0,
    ]
    assert as_list(builder.get_input("has_car", PERIOD)) == [
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
    ]
    assert builder.axes_entity_counts == {"persons": 18, "households": 12}
    assert builder.axes_memberships == {
        "households": [0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11]
    }
    # The axes keep their text bounds: expansion works on copies.
    assert builder.axes == axes_before
    assert _rows(builder) == {
        "salary": {PERIOD: [0]},
        "rent": {PERIOD: [0]},
        "has_car": {PERIOD: [0]},
    }
    assert builder.has_axes is True


def test_expand_axes_refuses_two_axes_on_one_input(system):
    builder = _axes_builder(system)
    builder.add_parallel_axis({"name": "salary", "count": 2, "min": 0, "max": 100})
    builder.add_parallel_axis(
        {"name": "salary", "count": 2, "min": 0, "max": 100, "period": PERIOD}
    )

    with pytest.raises(
        ValueError,
        match=(
            r"^Duplicate axes for salary, period 2022-01, index 0 at group 0, "
            r"position 0 and group 0, position 1\.$"
        ),
    ):
        builder.expand_axes()
    assert builder.axes_entity_counts == {}
    assert builder.has_axes is False


def test_expand_axes_refuses_a_flag_bound_it_cannot_read(system):
    builder = _axes_builder(system)
    builder.add_parallel_axis(
        {"name": "has_car", "count": 2, "min": "maybe", "max": "true"}
    )

    with pytest.raises(SituationParsingError) as error:
        builder.expand_axes()

    assert error.value.error == {
        "axes": {
            "has_car": "min in 2022-01: Unable to set value for variable "
            "\"has_car\": 'maybe' is not true, false, 1 or 0. Use true or false."
        }
    }
    assert builder.axes_entity_counts == {}
