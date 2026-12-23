"""Results of ``Simulation.clone``, recorded before it is split.

Each test takes one path through ``_Branches.clone`` and checks the copy it
returns and what it leaves in the simulation it copies.
"""

from __future__ import annotations

import os
from typing import Any

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations._simulation_branches import (
    _branch_clone,
    _BranchClone,
)
from policyengine_core.variables import Variable

# Typed ``Any``: ``periods.period`` may return ``None`` for other arguments.
JANUARY: Any = periods.period("2020-01")
COUNT = 2


class _Owner:
    def method(self) -> str:
        return "owner"


def _system() -> CountryTaxBenefitSystem:
    system = CountryTaxBenefitSystem()
    system.add_variable(
        type(
            "source_m",
            (Variable,),
            {
                "value_type": float,
                "entity": entities.Person,
                "definition_period": periods.MONTH,
                "label": "source_m",
            },
        )
    )
    return system


def _simulation() -> Any:
    simulation = SimulationBuilder().build_default_simulation(_system(), count=COUNT)
    simulation.set_input("source_m", JANUARY, [1.0, 2.0])
    return simulation


def test_clone_copies_attributes_and_binds_method_aliases_to_the_copy():
    simulation = _simulation()
    marker = object()
    owner = _Owner()
    vars(simulation)["custom"] = marker
    vars(simulation)["other_method"] = owner.method
    vars(simulation)["own_alias"] = simulation.calculate
    vars(simulation)["_calculation_counts"] = marker
    vars(simulation)["_dependency_recorder"] = marker
    simulation._fast_cache[("source_m", JANUARY)] = marker

    copy = simulation.clone()

    assert vars(copy)["custom"] is marker
    assert copy.other_method.__self__ is owner
    assert copy.own_alias.__self__ is copy
    assert copy.own_alias.__func__ is simulation.own_alias.__func__
    assert copy.calc.__self__ is copy
    assert copy.df.__self__ is copy
    assert simulation.calc.__self__ is simulation
    assert "_calculation_counts" not in vars(copy)
    assert "_dependency_recorder" not in vars(copy)
    assert copy._fast_cache == {}
    assert copy.branches == {}
    assert copy.debug is False
    assert copy.trace is False
    assert copy.branch_name == simulation.branch_name


def test_clone_is_traced_and_debugged_as_asked():
    simulation = _simulation()

    copy = simulation.clone(debug=True, trace=True)

    assert copy.debug is True
    assert copy.trace is True
    assert copy.tracer is not simulation.tracer
    assert simulation.trace is False


def test_clone_of_a_read_only_simulation_is_not_read_only():
    simulation = _simulation()
    simulation.make_read_only()

    copy = simulation.clone()

    assert simulation.read_only is True
    assert copy.read_only is False
    assert "_read_only" not in vars(copy)
    assert "_read_only_parameters" not in vars(copy)


def test_clone_of_a_simulation_without_a_folder_makes_none():
    simulation = _simulation()

    copy = simulation.clone()

    assert vars(copy)["_data_storage_dir"] is None
    assert copy._storage_directory is None
    assert copy._storage_dir_parent is None
    assert copy._storage_dir_keeper is None


def test_clone_makes_its_folder_in_a_folder_the_simulation_was_given(tmp_path):
    simulation = _simulation()
    simulation._data_storage_dir = str(tmp_path)

    copy = simulation.clone()

    assert copy._storage_dir_parent == str(tmp_path)
    assert vars(copy)["_data_storage_dir"] is None
    assert copy._storage_directory is None
    assert copy._storage_dir_keeper is None
    assert simulation._data_storage_dir == str(tmp_path)


def test_clone_does_not_use_the_folder_the_simulation_made():
    simulation = _simulation()
    folder = simulation.data_storage_dir

    copy = simulation.clone()

    assert copy._storage_dir_parent is None
    assert vars(copy)["_data_storage_dir"] is None
    assert copy._storage_directory is None
    assert copy._storage_dir_keeper is None
    assert simulation.data_storage_dir == folder


def test_clone_in_a_forked_process_makes_its_folder_in_the_inherited_one():
    simulation = _simulation()
    folder = simulation.data_storage_dir
    simulation._storage_dir_pid = os.getpid() + 1

    copy = simulation.clone()
    copy_of_copy = copy.clone()

    assert copy._storage_dir_parent == folder
    assert copy._storage_dir_keeper is simulation._storage_directory
    assert vars(copy)["_data_storage_dir"] is None
    assert copy_of_copy._storage_dir_parent == folder
    assert copy_of_copy._storage_dir_keeper is simulation._storage_directory


def test_clone_copies_the_records_of_inputs_and_invalidations():
    simulation = _simulation()
    simulation.invalidated_caches = {("source_m", JANUARY)}

    copy = simulation.clone()

    assert copy._user_input_keys == {("source_m", "default", JANUARY)}
    assert copy._user_input_keys is not simulation._user_input_keys
    assert copy.invalidated_caches == {("source_m", JANUARY)}
    assert copy.invalidated_caches is not simulation.invalidated_caches


def test_clone_of_a_simulation_without_records_has_none():
    simulation = _simulation()
    del simulation._user_input_keys
    simulation.invalidated_caches = None

    copy = simulation.clone()

    assert "_user_input_keys" not in vars(copy)
    assert copy.invalidated_caches is None


def test_clone_copies_the_populations_and_the_system():
    simulation = _simulation()

    copy = simulation.clone()

    system = copy.tax_benefit_system
    assert system is not simulation.tax_benefit_system
    assert system.simulation is copy
    assert copy.persons is not simulation.persons
    assert copy.persons.simulation is copy
    assert copy.populations == {"person": copy.persons, "household": copy.household}
    assert copy.person is copy.persons
    assert copy.persons.entity is system.person_entity
    assert copy.household.entity is system.group_entities[0]
    assert copy.get_holder("source_m").get_array(JANUARY).tolist() == [1.0, 2.0]


def test_clone_can_share_the_system():
    simulation = _simulation()

    copy = simulation.clone(clone_tax_benefit_system=False)

    assert copy.tax_benefit_system is simulation.tax_benefit_system
    assert copy.persons.entity is simulation.persons.entity


def test_clone_starts_its_own_running_state():
    simulation = _simulation()
    simulation._user_input_contexts = ["what_if"]
    simulation._calculations_in_flight = 3
    simulation._open_frames = {object()}
    simulation._fixed_point_branch = True

    copy = simulation.clone()

    assert copy._store_history is not simulation._store_history
    assert copy._store_history._first_stored == simulation._store_history._first_stored
    assert copy._requested_variables == simulation._get_requested_variables()
    assert copy._requested_variables is not simulation._requested_variables
    assert copy._calculations_in_flight == 0
    assert copy._open_frames == set()
    assert copy._fixed_point_branch is False
    assert copy._user_input_contexts == []
    assert simulation._user_input_contexts == ["what_if"]


def test_clone_gets_its_own_record_of_current_law():
    simulation = _simulation()
    record = simulation._current_law_source()
    marker = object()
    vars(simulation)["_supplied_current_law"] = marker

    copy = simulation.clone()

    copy_record = vars(copy)["_current_law"]
    assert copy_record is not record
    assert copy_record.owner is copy
    assert copy_record.simulation is None
    assert vars(copy)["_supplied_current_law"] is None
    assert vars(simulation)["_supplied_current_law"] is marker


def test_clone_keeps_the_supplied_values_with_an_assigned_baseline():
    simulation = _simulation()
    baseline = _simulation()
    simulation.baseline = baseline
    marker = object()
    vars(simulation)["_supplied_current_law"] = marker

    copy = simulation.clone()

    copy_record = vars(copy)["_current_law"]
    assert copy_record is not vars(simulation)["_current_law"]
    assert copy_record.owner is copy
    assert copy_record.simulation is baseline
    assert vars(copy)["_supplied_current_law"] is marker


def test_clone_of_a_branch_shares_its_parent_record():
    simulation = _simulation()
    record = simulation._current_law_source()
    branch = simulation.get_branch("what_if")
    marker = object()
    vars(branch)["_supplied_current_law"] = marker

    copy = branch.clone()

    assert vars(copy)["_current_law"] is record
    assert vars(copy)["_supplied_current_law"] is marker


def test_clones_announced_as_a_branch_get_records_of_their_own():
    simulation = _simulation()
    record = simulation._current_law_source()
    request = _BranchClone(simulation)
    token = _branch_clone.set(request)
    try:
        first = simulation.clone()
        second = simulation.clone()
    finally:
        _branch_clone.reset(token)

    assert request.pending is False
    for copy in (first, second):
        copy_record = vars(copy)["_current_law"]
        assert copy_record is not record
        assert copy_record.owner is copy
        assert vars(copy)["_supplied_current_law"] is None
    # Only the first shares the arrays until it reads them.
    assert first.get_holder("source_m")._memory_storage._shared == {"default:2020-01"}
    assert not second.get_holder("source_m")._memory_storage._shared


def test_clone_announced_for_another_simulation_copies_as_usual():
    simulation = _simulation()
    record = simulation._current_law_source()
    request = _BranchClone(_simulation())
    token = _branch_clone.set(request)
    try:
        copy = simulation.clone()
    finally:
        _branch_clone.reset(token)

    assert request.pending is True
    assert vars(copy)["_current_law"] is not record
    assert vars(copy)["_current_law"].owner is copy
    assert not copy.get_holder("source_m")._memory_storage._shared
