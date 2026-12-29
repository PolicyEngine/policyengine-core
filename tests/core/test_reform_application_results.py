"""Results of ``Simulation._invalidate_all_caches`` and ``_bind_to_tax_benefit_system``.

Recorded before the two methods are split: each test takes one path through
them and checks the state they leave in the simulation, its holders, their
storages and its branches.
"""

from __future__ import annotations

import types
import warnings
from typing import Any

import numpy as np

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.enums import Enum
from policyengine_core.experimental import MemoryConfig
from policyengine_core.holders import Holder
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations._frames import _calculation_frames
from policyengine_core.variables import Variable

# Typed ``Any``: ``periods.period`` may return ``None`` for other arguments.
JANUARY: Any = periods.period("2020-01")
FEBRUARY: Any = periods.period("2020-02")
MARCH: Any = periods.period("2020-03")
COUNT = 2


class Colour(Enum):
    red = "Red"
    blue = "Blue"


def _variable(
    name: str,
    definition_period: str,
    entity: object = entities.Person,
    **attributes: object,
) -> type:
    """Return a variable class named ``name``."""
    return type(
        name,
        (Variable,),
        {
            "value_type": float,
            "entity": entity,
            "definition_period": definition_period,
            "label": name,
            **attributes,
        },
    )


def _doubled(person, period, parameters):
    return person("source_m", period) * 2


def _system() -> CountryTaxBenefitSystem:
    system = CountryTaxBenefitSystem()
    system.add_variables(
        _variable("source_m", periods.MONTH),
        _variable("doubled_m", periods.MONTH, formula=_doubled),
        _variable(
            "colour_m",
            periods.MONTH,
            value_type=Enum,
            possible_values=Colour,
            default_value=Colour.red,
        ),
    )
    return system


def _simulation(
    system: CountryTaxBenefitSystem | None = None, *, on_disk: bool = False
) -> Any:
    simulation = SimulationBuilder().build_default_simulation(
        system or _system(), count=COUNT
    )
    if on_disk:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            simulation.memory_config = MemoryConfig(max_memory_occupation=0)
        # Holders take their storage when created: drop the ones made so far.
        for population in simulation.populations.values():
            population._holders = {}
    return simulation


def _known(simulation: Any, name: str) -> list:
    holder = simulation.get_holder(name)
    return sorted(
        (branch, str(period)) for branch, period in holder.get_known_branch_periods()
    )


# _invalidate_all_caches


def test_invalidating_keeps_memory_inputs_and_drops_everything_else():
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    simulation.set_input("source_m", FEBRUARY, [3.0, 4.0])
    assert simulation.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    holder = simulation.get_holder("source_m")
    # A cache write replacing an input does not make it an input.
    holder._set(FEBRUARY, np.array([9.0, 9.0]), derived=True)
    # A recorded input whose value is gone.
    simulation._user_input_keys.add(("source_m", "default", MARCH))
    simulation.invalidated_caches = {("doubled_m", JANUARY)}
    number = holder._memory_storage._sequence_numbers["default:2020-01"]

    simulation._invalidate_all_caches()

    assert simulation._user_input_keys == {("source_m", "default", JANUARY)}
    assert simulation.invalidated_caches == set()
    assert _known(simulation, "source_m") == [("default", "2020-01")]
    assert _known(simulation, "doubled_m") == []
    assert holder.get_array(JANUARY).tolist() == [1.0, 2.0]
    assert holder._memory_storage._inputs == {"default:2020-01"}
    assert holder._user_input_storage == {
        ("default", "2020-01"): (JANUARY, frozenset({"memory"}))
    }
    new_number = holder._memory_storage._sequence_numbers["default:2020-01"]
    assert new_number > number
    assert simulation._get_store_history()._first_stored == {
        "source_m": {JANUARY: new_number}
    }
    assert not hasattr(simulation.get_holder("doubled_m"), "_user_input_storage")
    assert simulation.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]


def test_invalidating_keeps_disk_inputs_with_their_files_and_enums():
    simulation = _simulation(on_disk=True)
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    simulation.set_input("source_m", FEBRUARY, [3.0, 4.0])
    simulation.set_input("source_m", MARCH, [5.0, 6.0])
    simulation.set_input("colour_m", JANUARY, np.array(["blue", "red"]))
    assert simulation.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    source = simulation.get_holder("source_m")._disk_storage
    colour = simulation.get_holder("colour_m")._disk_storage
    calculated = simulation.get_holder("doubled_m")._disk_storage
    # An input whose file is gone, and one marked as calculated.
    del source._files["default_2020-02"]
    source._derived.add("default_2020-03")
    source_file = source._files["default_2020-01"]
    colour_file = colour._files["default_2020-01"]
    source_number = source._sequence_numbers["default_2020-01"]
    colour_number = colour._sequence_numbers["default_2020-01"]

    simulation._invalidate_all_caches()

    assert simulation._user_input_keys == {
        ("source_m", "default", JANUARY),
        ("colour_m", "default", JANUARY),
    }
    assert source._files == {"default_2020-01": source_file}
    assert colour._files == {"default_2020-01": colour_file}
    assert source._derived == set()
    assert source._sequence_numbers["default_2020-01"] > source_number
    assert colour._sequence_numbers["default_2020-01"] > colour_number
    assert colour._enums == {colour_file: Colour}
    assert calculated._files == {}
    assert calculated._derived == set()
    assert simulation.get_holder("source_m")._user_input_storage == {
        ("default", "2020-01"): (JANUARY, frozenset({"disk"}))
    }
    assert simulation.get_holder("source_m")._memory_storage._arrays == {}
    assert simulation.get_holder("source_m").get_array(JANUARY).tolist() == [1.0, 2.0]
    assert simulation.get_holder("colour_m").get_array(
        JANUARY
    ).decode_to_str().tolist() == [
        "blue",
        "red",
    ]
    assert simulation._get_store_history()._first_stored == {
        "source_m": {JANUARY: source._sequence_numbers["default_2020-01"]},
        "colour_m": {JANUARY: colour._sequence_numbers["default_2020-01"]},
    }


def test_invalidating_clears_each_branch_and_keeps_its_inputs():
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    branch = simulation.get_branch("what_if")
    branch.set_input("source_m", FEBRUARY, [3.0, 4.0])
    assert branch.calculate("doubled_m", FEBRUARY).tolist() == [6.0, 8.0]

    simulation._invalidate_all_caches()

    assert _known(branch, "doubled_m") == []
    assert _known(branch, "source_m") == [
        ("default", "2020-01"),
        ("what_if", "2020-02"),
    ]
    assert branch.calculate("doubled_m", FEBRUARY).tolist() == [6.0, 8.0]


def test_invalidating_a_read_only_simulation_clears_only_its_branches():
    simulation = _simulation()
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    branch = simulation.get_branch("what_if")
    assert branch.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    assert simulation.calculate("doubled_m", JANUARY).tolist() == [2.0, 4.0]
    simulation.make_read_only()
    keys = simulation._user_input_keys

    simulation._invalidate_all_caches()

    assert _known(simulation, "doubled_m") == [("default", "2020-01")]
    assert _known(branch, "doubled_m") == []
    assert simulation._user_input_keys is keys


def test_invalidating_marks_the_running_calculations_as_changed():
    simulation = _simulation()
    frame = types.SimpleNamespace(untracked_changes=False, drop_epochs={})
    token = _calculation_frames.set((frame,))
    try:
        simulation._invalidate_all_caches()
    finally:
        _calculation_frames.reset(token)

    assert frame.untracked_changes is True
    drops = {track.simulation(): epochs for track, epochs in frame.drop_epochs.items()}
    assert drops == {simulation: {simulation._input_epoch}}


# _bind_to_tax_benefit_system


def _reformed_system() -> CountryTaxBenefitSystem:
    system = CountryTaxBenefitSystem()
    system.add_variables(
        _variable("kept_m", periods.MONTH),
        _variable("added_m", periods.MONTH),
        _variable("moved_m", periods.MONTH),
        _variable("stored_e", periods.ETERNITY),
    )
    return system


def _baseline_system() -> CountryTaxBenefitSystem:
    """Return a system that changes three of the reformed system's variables.

    It has no ``added_m``, and has ``moved_m`` for households and ``stored_e``
    for months.
    """
    system = CountryTaxBenefitSystem()
    system.add_variables(
        _variable("kept_m", periods.MONTH),
        _variable("moved_m", periods.MONTH, entities.Household),
        _variable("stored_e", periods.MONTH),
    )
    return system


def _reformed_simulation() -> Any:
    simulation = _simulation(_reformed_system())
    for name, period in (
        ("kept_m", "2020-01"),
        ("added_m", "2020-01"),
        ("moved_m", "2020-01"),
        ("stored_e", "2020"),
    ):
        simulation.set_input(name, period, [1.0, 2.0])
    simulation.input_variables = ["kept_m", "added_m", "moved_m", "stored_e"]
    return simulation


def test_binding_drops_the_holders_and_records_the_system_does_not_fit():
    simulation = _reformed_simulation()
    holder = simulation.get_holder("kept_m")
    baseline = _baseline_system()
    simulation.tax_benefit_system = baseline

    simulation._bind_to_tax_benefit_system()

    assert sorted(simulation.persons._holders) == ["kept_m"]
    assert simulation.household._holders == {}
    assert simulation.persons._holders["kept_m"] is holder
    assert holder.variable is baseline.variables["kept_m"]
    assert holder.get_array(JANUARY).tolist() == [1.0, 2.0]
    assert simulation.persons.entity is baseline.person_entity
    assert simulation.household.entity is baseline.group_entities[0]
    assert simulation._user_input_keys == {("kept_m", "default", JANUARY)}
    assert simulation.input_variables == ["kept_m"]


def test_binding_keeps_the_records_when_it_drops_nothing():
    simulation = _reformed_simulation()
    keys = simulation._user_input_keys
    input_variables = simulation.input_variables
    system = _reformed_system()
    simulation.tax_benefit_system = system

    simulation._bind_to_tax_benefit_system()

    assert sorted(simulation.persons._holders) == [
        "added_m",
        "kept_m",
        "moved_m",
        "stored_e",
    ]
    assert simulation._user_input_keys is keys
    assert simulation.input_variables is input_variables
    assert simulation.get_holder("moved_m").variable is system.variables["moved_m"]


def test_binding_keeps_the_records_of_a_variable_its_new_population_holds():
    simulation = _reformed_simulation()
    baseline = _baseline_system()
    moved = Holder(baseline.variables["moved_m"], simulation.household)
    simulation.household._holders["moved_m"] = moved
    simulation.tax_benefit_system = baseline

    simulation._bind_to_tax_benefit_system()

    assert sorted(simulation.persons._holders) == ["kept_m"]
    assert simulation.household._holders == {"moved_m": moved}
    assert simulation._user_input_keys == {
        ("kept_m", "default", JANUARY),
        ("moved_m", "default", JANUARY),
    }
    assert simulation.input_variables == ["kept_m", "moved_m"]


def test_binding_also_binds_each_branch_to_its_own_system():
    simulation = _reformed_simulation()
    branch = simulation.get_branch("what_if")
    branch.tax_benefit_system = _baseline_system()

    simulation._bind_to_tax_benefit_system()

    assert sorted(simulation.persons._holders) == [
        "added_m",
        "kept_m",
        "moved_m",
        "stored_e",
    ]
    assert sorted(branch.persons._holders) == ["kept_m"]


def test_binding_without_a_system_changes_nothing():
    simulation = _reformed_simulation()
    keys = simulation._user_input_keys
    entity = simulation.persons.entity
    branch = simulation.get_branch("what_if")
    branch.tax_benefit_system = _baseline_system()
    vars(simulation)["tax_benefit_system"] = None

    simulation._bind_to_tax_benefit_system()

    assert len(simulation.persons._holders) == 4
    assert simulation.persons.entity is entity
    assert simulation._user_input_keys is keys
    assert len(branch.persons._holders) == 4


def test_binding_a_read_only_simulation_binds_only_its_branches():
    simulation = _reformed_simulation()
    branch = simulation.get_branch("what_if")
    branch.tax_benefit_system = _baseline_system()
    simulation.tax_benefit_system = _baseline_system()
    simulation.make_read_only()

    simulation._bind_to_tax_benefit_system()

    assert len(simulation.persons._holders) == 4
    assert sorted(branch.persons._holders) == ["kept_m"]
