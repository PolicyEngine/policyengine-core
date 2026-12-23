import operator
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from policyengine_core import periods
from policyengine_core.data_storage import OnDiskStorage
from policyengine_core.data_storage.on_disk_storage import encode_array, load_array
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.periods import ETERNITY
from policyengine_core.simulations import Simulation

if TYPE_CHECKING:
    from policyengine_core.holders import Holder
    from policyengine_core.populations import Population

# Next to each variable's arrays: the periods, one per line, whose dumped
# value the simulation calculated (see ``Holder.is_derived``). The file is
# left out when there are none. ``restore_simulation`` restores these values
# as calculated ones, which auto-carry-over and uprating never read and
# ``apply_reform`` drops, and every other value as an input.
DERIVED_PERIODS_FILE = "derived_periods.txt"
# Partial inputs (see ``policyengine_core.holders.partial_inputs``): for each
# period, the supplied mask and values, and the longer period the input was
# spread from, if it was.
PARTIAL_INPUTS_FILE = "partial_inputs.npz"

# In ``__entities__``, written last by every dump: it says the dump lists
# every calculated value in ``DERIVED_PERIODS_FILE``, so a variable without
# that file has none. Dumps written before policyengine-core 3.32.16 list no
# calculated value, whatever they hold, and those written before this file
# existed have no marker. (``restore_simulation`` reads only named files in
# ``__entities__``, so earlier versions restore a dump with the marker.)
DUMP_FORMAT_FILE = "dump_format.txt"
DUMP_FORMAT_VERSION = 1

# In each population's directory in ``__entities__``: its count as an int64
# scalar, which its ids and memberships do not always give (a group with no
# members holds no membership, and some simulations never set ids).
# ``restore_simulation`` infers the count of a population whose dump lacks
# this file (see ``_restore_count``), as for a count that is not an integer;
# earlier versions ignore the file.
COUNT_FILE = "count.npy"


def _has_no_members(population: "Population") -> bool:
    # Whether the population is the people or a root population (see
    # ``RootPopulation``), which have no members, rather than a group.
    return population.entity.is_person or getattr(population.entity, "is_root", False)


def dump_simulation(simulation, directory):
    """Write simulation data to directory, so that it can be restored later.

    Writes each population's ids and count and each group's memberships,
    positions and roles; the simulation's branch values, including inherited
    values; and the periods it calculated (see ``restore_simulation``).
    """
    parent_directory = os.path.abspath(os.path.join(directory, os.pardir))
    if not os.path.isdir(parent_directory):  # To deal with reforms
        os.mkdir(parent_directory)
    if not os.path.isdir(directory):
        os.mkdir(directory)

    if os.listdir(directory):
        raise ValueError(f"Directory '{directory}' is not empty")

    entities_dump_dir = os.path.join(directory, "__entities__")
    os.mkdir(entities_dump_dir)

    for entity in simulation.populations.values():
        # Dump entity structure
        _dump_entity(entity, entities_dump_dir)

        # Dump variable values
        for holder in entity._holders.values():
            _dump_holder(holder, directory)

    with open(os.path.join(entities_dump_dir, DUMP_FORMAT_FILE), "w") as file:
        file.write(f"{DUMP_FORMAT_VERSION}\n")


def restore_simulation(directory, tax_benefit_system, **kwargs):
    """Restore simulation from directory

    Each value is restored as the dumped simulation stored it: one it
    calculated (listed in the variable's ``derived_periods.txt``) as a
    calculated value, and every other value as an input, recorded in
    ``_user_input_keys`` as ``set_input`` records one, so ``apply_reform``
    keeps the inputs and drops the calculated values, as it would have in
    the dumped simulation.

    A dump lists which values were calculated, not where an input came
    from: a value the dumped simulation stored with ``put_in_cache``
    without ``derived=True`` (an input to auto-carry-over and uprating that
    ``set_input`` did not record, so that ``apply_reform`` dropped it there)
    is restored as a recorded input too.

    A dump written before policyengine-core 3.32.16 lists no calculated
    value, so every value in it is restored as an input. A dump without a
    format marker that lists none may be one of those, so restoring it
    warns: ``apply_reform`` then keeps any calculated value in it as dumped
    instead of recalculating it.

    Each population gets the count the dump records, which may be zero. A
    dump written before counts were recorded gives each count as the
    smallest its ids and memberships allow: that is the count when the ids
    are set, one per instance, as ``SimulationBuilder`` sets them.
    """
    simulation = Simulation(
        tax_benefit_system, tax_benefit_system.instantiate_entities()
    )

    entities_dump_dir = os.path.join(directory, "__entities__")
    for population in simulation.populations.values():
        _restore_entity(population, entities_dump_dir)
    groups = [
        population
        for population in simulation.populations.values()
        if not _has_no_members(population)
    ]
    for population in simulation.populations.values():
        _restore_count(population, entities_dump_dir, groups)

    variables_to_restore = [
        variable for variable in os.listdir(directory) if variable != "__entities__"
    ]
    lists_calculated_values = os.path.exists(
        os.path.join(entities_dump_dir, DUMP_FORMAT_FILE)
    )
    # Inputs first, then every calculated value under one later number. The
    # dump does not say what each value was calculated from (nor what was read
    # without being kept), so an input set for any variable on a branch of the
    # restored simulation drops them all.
    for variable in variables_to_restore:
        _restore_holder(simulation, variable, directory, inputs=True)
    calculated_number = next_sequence_number()
    restored = sum(
        _restore_holder(
            simulation, variable, directory, calculated_number=calculated_number
        )
        for variable in variables_to_restore
    )
    if restored:
        simulation._get_store_history().record_unknown_sources(calculated_number)
        lists_calculated_values = True
    if variables_to_restore and not lists_calculated_values:
        warnings.warn(
            f"The simulation dump in {directory} does not say which of its "
            f"values were calculated: it has no {DUMP_FORMAT_FILE} and lists "
            "no calculated value, as dumps written by policyengine-core "
            "before 3.32.16 never do. Every value in it is restored as an "
            "input, so apply_reform keeps any calculated value in it as "
            "dumped instead of recalculating it. Dump the simulation again "
            "to record which values were calculated.",
            stacklevel=2,
        )

    return simulation


def _dump_holder(holder, directory):
    disk_storage = holder.create_disk_storage(directory, preserve=True)
    # Dump what the simulation reads: on a branch, its own value, else its
    # nearest ancestor's or the default one. A value stored only under a
    # branch the simulation cannot read is left out: read here, it would be
    # ``None``, saved as an array ``restore_simulation`` cannot load.
    branch_name = holder.simulation.branch_name
    derived_periods = set()
    input_masks = {}
    for period in holder.get_known_periods(branch_name):
        # What the simulation itself reads: on a branch, its own value, else
        # its nearest ancestor's or the default one.
        stored_on = holder._branch_storing(period, branch_name)
        if stored_on is None:
            continue
        disk_storage.put(holder._get_array_from_storage(period, stored_on), period)
        # Read the mark of exactly the value dumped: the same period on the
        # same branch.
        if holder.is_derived(period, branch_name):
            derived_periods.add(str(period))
            continue
        # Records that did not supply an input without a formula.
        mask = holder.get_input_mask(period, branch_name)
        if mask is not None:
            input_masks[f"{period}|input_mask"] = mask
    if derived_periods:
        path = os.path.join(disk_storage.storage_dir, DERIVED_PERIODS_FILE)
        with open(path, "w") as file:
            file.write("\n".join(sorted(derived_periods)) + "\n")
    partials = dict(input_masks)
    for period in holder.get_partial_input_periods(branch_name):
        partial = holder.get_partial_input(period, branch_name)
        if partial is not None:
            partials[f"{period}|mask"] = partial[0]
            partials[f"{period}|values"] = partial[1]
            source = holder.spread_source(period, branch_name)
            if source is not None:
                partials[f"{period}|spread_from"] = np.array(str(source))
    if partials:
        np.savez(Path(disk_storage.storage_dir) / PARTIAL_INPUTS_FILE, **partials)


def _dump_entity(population, directory):
    path = os.path.join(directory, population.entity.key)
    os.mkdir(path)
    ids = encode_array(population.ids, f"{population.entity.key} IDs")
    np.save(os.path.join(path, "id.npy"), ids, allow_pickle=False)
    try:
        # Any integer, such as a NumPy one or a 0-d or masked array, as int64.
        count = np.int64(operator.index(population.count))
    except TypeError:
        # A count that is not an integer can only be set by hand: restore
        # infers it, as it does for an older dump.
        count = None
    if count is not None:
        np.save(os.path.join(path, COUNT_FILE), count, allow_pickle=False)

    if _has_no_members(population):
        return

    positions = population.members_position
    np.save(os.path.join(path, "members_position.npy"), positions, allow_pickle=False)
    np.save(
        os.path.join(path, "members_entity_id.npy"),
        population.members_entity_id,
        allow_pickle=False,
    )

    flattened_roles = population.entity.flattened_roles
    if len(flattened_roles) == 0:
        encoded_roles = np.int64(0)
    else:
        encoded_roles = np.select(
            [population.members_role == role for role in flattened_roles],
            [str(role.key) for role in flattened_roles],
            default="unknown",
        )
    np.save(os.path.join(path, "members_role.npy"), encoded_roles, allow_pickle=False)


def _restore_entity(population, directory):
    path = os.path.join(directory, population.entity.key)

    population.ids = load_array(os.path.join(path, "id.npy"))

    if _has_no_members(population):
        return

    population.members_position = np.load(os.path.join(path, "members_position.npy"))
    population.members_entity_id = np.load(os.path.join(path, "members_entity_id.npy"))
    encoded_roles = np.load(os.path.join(path, "members_role.npy"))

    flattened_roles = population.entity.flattened_roles
    if len(flattened_roles) == 0:
        population.members_role = np.int64(0)
    else:
        population.members_role = np.select(
            [encoded_roles == role.key for role in flattened_roles],
            [role for role in flattened_roles],
        )


def _restore_count(population, directory, groups):
    """Set ``population.count`` from its dump, after every structure is restored.

    A dump without ``COUNT_FILE`` gives the smallest count its arrays allow:
    one per id and, for a group, one past its highest member index (none
    with no members); for persons, as many as any group has members.
    """
    count_path = os.path.join(directory, population.entity.key, COUNT_FILE)
    if os.path.exists(count_path):
        population.count = np.load(count_path).item()
        return
    counts = [len(population.ids)]
    if population.entity.is_person:
        counts += [len(group.members_entity_id) for group in groups]
    elif not getattr(population.entity, "is_root", False) and len(
        population.members_entity_id
    ):
        counts.append(int(np.max(population.members_entity_id)) + 1)
    population.count = max(counts)


def _restore_holder(
    simulation, variable, directory, inputs=False, calculated_number=None
):
    """Restore one variable's inputs or calculated values and return the count.

    Inputs are registered as supplied values; calculated values share the
    later ``calculated_number`` because a dump does not keep their sources.
    """
    storage_dir = os.path.join(directory, variable)
    is_variable_eternal = (
        simulation.tax_benefit_system.get_variable(variable).definition_period
        == ETERNITY
    )
    disk_storage = OnDiskStorage(
        storage_dir, is_eternal=is_variable_eternal, preserve_storage_dir=True
    )
    disk_storage.restore()

    holder = simulation.get_holder(variable)
    # Dumped before derived values were recorded, there is no such file and
    # every value counts as an input, as it did then.
    derived_periods_path = os.path.join(storage_dir, DERIVED_PERIODS_FILE)
    derived_periods = set()
    # Legacy dumps have no provenance record; their calculated values may restore as inputs.
    if os.path.exists(derived_periods_path):
        with open(derived_periods_path) as file:
            derived_periods = set(file.read().split())

    restored = 0
    input_masks = {}
    partials_path = Path(storage_dir) / PARTIAL_INPUTS_FILE
    if inputs and partials_path.exists():
        with np.load(partials_path, allow_pickle=False) as partials:
            for key in partials.files:
                period_string, _, part = key.rpartition("|")
                if part == "input_mask":
                    input_masks[periods.period(period_string)] = partials[key]
                if part != "mask":
                    continue
                when = periods.period(period_string)
                # The input, then its mask: a package may replace
                # ``Holder.set_input`` with one that takes no mask.
                holder.set_input(
                    when, partials[f"{period_string}|values"], simulation.branch_name
                )
                holder.mark_supplied(when, partials[key], simulation.branch_name)
                _restore_spread(holder, partials, when, period_string, simulation)
                restored += 1
    for period in disk_storage.get_known_periods():
        derived = str(period) in derived_periods
        if derived == inputs:
            continue
        restored += 1
        value = disk_storage.get(period)
        if derived:
            holder._set(
                period,
                value,
                derived=True,
                sequence_number=calculated_number,
            )
        else:
            _restore_input(simulation, holder, period, value)
            if period in input_masks:
                holder.set_input_mask(
                    period, input_masks[period], simulation.branch_name
                )
    return restored


def _restore_spread(
    holder: "Holder",
    partials: "np.lib.npyio.NpzFile",
    when: periods.Period | None,
    period_string: str,
    simulation: Simulation,
) -> None:
    """Note the period a restored partial input was spread from, if dumped."""
    key = f"{period_string}|spread_from"
    source = periods.period(str(partials[key])) if key in partials.files else None
    if when is not None and source is not None:
        holder.note_spread(when, source, simulation.branch_name)


def _restore_input(simulation, holder, period, value):
    """Store ``value`` as an input, recorded as ``set_input`` records one.

    ``Holder.set_input`` would also run the variable's ``set_input`` helper,
    but a dump holds values already split into the variable's own periods.
    """
    if not hasattr(simulation, "_user_input_contexts"):
        simulation._user_input_contexts = []
    simulation._user_input_contexts.append(simulation.branch_name)
    try:
        holder._set(period, value, simulation.branch_name)
    finally:
        simulation._user_input_contexts.pop()
