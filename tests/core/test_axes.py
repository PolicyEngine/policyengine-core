import numpy as np
import pytest

from policyengine_core.country_template import entities
from policyengine_core.errors import SituationParsingError
from policyengine_core.periods import MONTH, period
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools import test_runner
from policyengine_core.variables import Variable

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


def test_single_point_boolean_axis_rejects_text(isolated_tax_benefit_system):
    flag = type(
        "flag",
        (Variable,),
        {
            "value_type": bool,
            "entity": entities.Person,
            "definition_period": MONTH,
            "label": "Flag",
        },
    )
    isolated_tax_benefit_system.add_variable(flag)
    input_period = "2024-01"
    january = period(input_period)
    assert january is not None
    flag_axis = {
        "name": "flag",
        "count": 1,
        "min": "false",
        "max": 1,
        "period": input_period,
    }
    situation = {
        "persons": {"p": {}},
        "axes": [
            [flag_axis],
            [
                {
                    "name": "salary",
                    "count": 2,
                    "min": 0,
                    "max": 1,
                    "period": input_period,
                }
            ],
        ],
    }

    with pytest.raises(SituationParsingError, match="Expected a boolean for 'flag'"):
        SimulationBuilder().build_from_dict(isolated_tax_benefit_system, situation)

    flag_axis["min"] = False
    simulation = SimulationBuilder().build_from_dict(
        isolated_tax_benefit_system, situation
    )
    np.testing.assert_array_equal(simulation.get_array("flag", january), [False, False])
    np.testing.assert_array_equal(simulation.get_array("salary", january), [0, 1])
