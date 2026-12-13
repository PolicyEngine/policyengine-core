import pytest

from policyengine_core.entities import Entity
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools import test_runner

# With periods


def test_add_axis_without_period(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("2018-11")
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 3000}
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000]
    )


def test_parallel_axis_with_none_period_uses_default(persons: Entity) -> None:
    builder = SimulationBuilder()
    builder.set_default_period("2018-11")
    builder.add_person_entity(persons, {"Alicia": {}})
    builder.register_variable("salary", persons)
    builder.add_parallel_axis(
        {"count": 2, "name": "salary", "min": 0, "max": 3000, "period": None}
    )
    builder.expand_axes()
    assert builder.get_input("salary", "2018-11") == pytest.approx([0, 3000])


# With variables


def test_add_axis_on_a_non_existing_variable(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "ubi", "min": 0, "max": 3000, "period": "2018-11"}
    )

    with pytest.raises(KeyError):
        simulation_builder.expand_axes()


def test_add_axis_on_an_existing_variable_with_input(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(
        persons, {"Alicia": {"salary": {"2018-11": 1000}}}
    )
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000]
    )
    assert simulation_builder.get_count("persons") == 3
    assert simulation_builder.get_ids("persons") == [
        "Alicia0",
        "Alicia1",
        "Alicia2",
    ]


# With entities


def test_add_axis_on_persons(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000]
    )
    assert simulation_builder.get_count("persons") == 3
    assert simulation_builder.get_ids("persons") == [
        "Alicia0",
        "Alicia1",
        "Alicia2",
    ]


def test_add_two_axes(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "pension",
            "min": 0,
            "max": 2000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000]
    )
    assert simulation_builder.get_input("pension", "2018-11") == pytest.approx(
        [0, 1000, 2000]
    )


def test_add_axis_with_group(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, {"Alicia": {}, "Javier": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {
            "count": 2,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.add_parallel_axis(
        {
            "count": 2,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
            "index": 1,
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_count("persons") == 4
    assert simulation_builder.get_ids("persons") == [
        "Alicia0",
        "Javier0",
        "Alicia1",
        "Javier1",
    ]
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 0, 3000, 3000]
    )


def test_add_axis_with_group_int_period(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, {"Alicia": {}, "Javier": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {"count": 2, "name": "salary", "min": 0, "max": 3000, "period": 2018}
    )
    simulation_builder.add_parallel_axis(
        {
            "count": 2,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": 2018,
            "index": 1,
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018") == pytest.approx(
        [0, 0, 3000, 3000]
    )


def test_add_axis_on_households(persons, households):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(
        persons, {"Alicia": {}, "Javier": {}, "Tom": {}}
    )
    simulation_builder.add_group_entity(
        "persons",
        ["Alicia", "Javier", "Tom"],
        households,
        {
            "housea": {"parents": ["Alicia", "Javier"]},
            "houseb": {"parents": ["Tom"]},
        },
    )
    simulation_builder.register_variable("rent", households)
    simulation_builder.add_parallel_axis(
        {
            "count": 2,
            "name": "rent",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_count("households") == 4
    assert simulation_builder.get_ids("households") == [
        "housea0",
        "houseb0",
        "housea1",
        "houseb1",
    ]
    assert simulation_builder.get_input("rent", "2018-11") == pytest.approx(
        [0, 0, 3000, 0]
    )


def test_axis_on_group_expands_persons(persons, households):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(
        persons, {"Alicia": {}, "Javier": {}, "Tom": {}}
    )
    simulation_builder.add_group_entity(
        "persons",
        ["Alicia", "Javier", "Tom"],
        households,
        {
            "housea": {"parents": ["Alicia", "Javier"]},
            "houseb": {"parents": ["Tom"]},
        },
    )
    simulation_builder.register_variable("rent", households)
    simulation_builder.add_parallel_axis(
        {
            "count": 2,
            "name": "rent",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_count("persons") == 6


def test_add_perpendicular_axes(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.register_variable("pension", persons)
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.add_perpendicular_axis(
        {
            "count": 2,
            "name": "pension",
            "min": 0,
            "max": 2000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000, 0, 1500, 3000]
    )
    assert simulation_builder.get_input("pension", "2018-11") == pytest.approx(
        [0, 0, 0, 2000, 2000, 2000]
    )


def test_add_perpendicular_axis_on_an_existing_variable_with_input(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.add_person_entity(
        persons,
        {
            "Alicia": {
                "salary": {"2018-11": 1000},
                "pension": {"2018-11": 1000},
            },
        },
    )
    simulation_builder.register_variable("salary", persons)
    simulation_builder.register_variable("pension", persons)
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "salary",
            "min": 0,
            "max": 3000,
            "period": "2018-11",
        }
    )
    simulation_builder.add_perpendicular_axis(
        {
            "count": 2,
            "name": "pension",
            "min": 0,
            "max": 2000,
            "period": "2018-11",
        }
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000, 0, 1500, 3000]
    )
    assert simulation_builder.get_input("pension", "2018-11") == pytest.approx(
        [0, 0, 0, 2000, 2000, 2000]
    )


# Integration test


def test_simulation_with_axes(tax_benefit_system):
    input_yaml = """
        persons:
          Alicia: {salary: {2018-11: 0}}
          Javier: {}
          Tom: {}
        households:
          housea:
            parents: [Alicia, Javier]
          houseb:
            parents: [Tom]
        axes:
            -
                - count: 2
                  name: rent
                  min: 0
                  max: 3000
                  period: 2018-11
    """
    data = test_runner.yaml.safe_load(input_yaml)
    simulation = SimulationBuilder().build_from_dict(tax_benefit_system, data)
    assert simulation.get_array("salary", "2018-11") == pytest.approx(
        [0, 0, 0, 0, 0, 0]
    )
    assert simulation.get_array("rent", "2018-11") == pytest.approx([0, 0, 3000, 0])


# Two axes on the same input, person and period


def test_parallel_axes_on_the_same_input_raise(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("2018-11")
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 3000}
    )
    # Index 0 and the default period are what the first axis left out.
    simulation_builder.add_parallel_axis(
        {
            "count": 3,
            "name": "salary",
            "min": 0,
            "max": 6000,
            "index": 0,
            "period": "2018-11",
        }
    )
    with pytest.raises(ValueError, match="salary"):
        simulation_builder.expand_axes()


def test_perpendicular_axes_on_the_same_input_raise(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("2018-11")
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 3000}
    )
    simulation_builder.add_perpendicular_axis(
        {"count": 2, "name": "salary", "min": 0, "max": 6000}
    )
    with pytest.raises(ValueError, match="salary"):
        simulation_builder.expand_axes()


@pytest.mark.parametrize("period", [None, 2018])
def test_duplicate_axis_reports_both_locations_before_expansion(
    persons: Entity, period: int | None
) -> None:
    builder = SimulationBuilder()
    builder.set_default_period("2018")
    builder.add_person_entity(persons, {"Alicia": {}, "Javier": {}})
    builder.register_variable("pension", persons)
    builder.register_variable("salary", persons)
    builder.add_parallel_axis({"count": 2, "name": "pension", "min": 0, "max": 100})
    axis = {"count": 2, "name": "salary", "min": 0, "max": 3000, "index": 1}
    builder.add_parallel_axis({**axis, "period": period})
    builder.add_perpendicular_axis({**axis, "period": "2018"})

    with pytest.raises(
        ValueError,
        match=r"salary.*2018.*index 1.*group 0, position 1.*group 1, position 0",
    ):
        builder.expand_axes()

    assert not builder.input_buffer
    assert not builder.axes_entity_counts
    assert not builder.axes_entity_ids
    assert not builder.axes_roles
    assert not builder.axes_memberships
    assert not builder.has_axes


def test_axes_on_the_same_input_for_different_people(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("2018-11")
    simulation_builder.add_person_entity(persons, {"Alicia": {}, "Javier": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 3000}
    )
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 300, "index": 1}
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 0, 1500, 150, 3000, 300]
    )


def test_axes_on_the_same_input_in_different_periods(persons):
    simulation_builder = SimulationBuilder()
    simulation_builder.set_default_period("2018-11")
    simulation_builder.add_person_entity(persons, {"Alicia": {}})
    simulation_builder.register_variable("salary", persons)
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 3000}
    )
    simulation_builder.add_parallel_axis(
        {"count": 3, "name": "salary", "min": 0, "max": 600, "period": "2018-12"}
    )
    simulation_builder.expand_axes()
    assert simulation_builder.get_input("salary", "2018-11") == pytest.approx(
        [0, 1500, 3000]
    )
    assert simulation_builder.get_input("salary", "2018-12") == pytest.approx(
        [0, 300, 600]
    )
