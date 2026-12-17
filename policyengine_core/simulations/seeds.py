"""Seeded reform runs: a baseline run's saved values seed a paired reform run.

A simulation without a reform records what each value it stores read while it
calculates (:func:`record_for_seeds`), and :func:`export_seeds` collects every
value it calculated, keyed by branch path, variable and period, with that
dependency record, each entity's ID array, each group entity's membership and
the digest of its parameter tree, into a :class:`Seeds`.
:meth:`Seeds.save` writes them to one HDF5 file; :meth:`Seeds.load` reads it
back with every array's dtype as it was.

A reform simulation over the same population takes them with
``Simulation.attach_seeds`` before it calculates anything. From then on, a
value the reform cannot change (a reusable key, worked out by
``classify_keys`` from the record and the two parameter trees) is stored from
its saved array instead of running its formula, on the simulation and on the
branches ``get_branch`` makes from it. A key whose dependencies include keys
whose formulas made a declared current-law call (flagged keys) is stored
only once each of those keys, calculated at its own branch path and period,
equals its saved array exactly. Each saved array is stored as a calculated
value, never an input, and not writable; and what the value read is written
into the simulation's store history first, so an input a branch sets later
drops it as it would drop a value calculated there.
"""

# Seeding works inside core's simulations, holders and storages, whose private
# members it reads and calls as core's own simulation code does.
# ruff: noqa: SLF001

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import json
import logging
import os
import time
import uuid
import weakref
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import h5py
import numpy as np

from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.store_history import (
    StoreHistory,
    next_sequence_number,
    periods_overlap,
)
from policyengine_core.enums import ENUM_ARRAY_DTYPE, Enum, EnumArray
from policyengine_core.errors import SeedsMismatchError
from policyengine_core.parameters.parameter_node import change_counting_nodes
from policyengine_core.simulations.current_law_values import (
    MANIFEST_ATTRIBUTE,
    STRING_DTYPE_LABEL,
    PeriodKey,
    _comparable_ids,
    _core_version,
    _enum_member_names,
    check_population,
)
from policyengine_core.simulations.dependency_record import (
    DERIVED,
    NO_VALUE,
    STORE_RECORD,
    DependencyKey,
    DependencyRecord,
)
from policyengine_core.simulations.reform_matching import (
    classify_keys,
    parameter_tree_digest,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from policyengine_core.holders import Holder
    from policyengine_core.periods import Period
    from policyengine_core.populations.group_population import GroupPopulation
    from policyengine_core.simulations.reform_matching import KeyClassification
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.tracers.dependency_recorder import DependencyRecorder
    from policyengine_core.variables import Variable

LOGGER = logging.getLogger(__name__)
"""Logs what happens to seeds: attached, refused, or dropped."""

FORMAT_NAME = "policyengine-core seeds"
"""The ``format`` a saved seeds file's manifest names."""

FORMAT_VERSION = 1
"""The version of the format this core writes, and the newest it reads."""


@dataclasses.dataclass(frozen=True, eq=False)
class Membership:
    """A group entity's membership.

    For each person, the position of their group (``members_entity_id``) and
    their role's key.
    """

    group_index: np.ndarray
    roles: np.ndarray


@dataclasses.dataclass(frozen=True)
class SeedingOutcome:
    """What ``Simulation.attach_seeds`` did.

    ``used`` is whether the seeds were attached; ``reason`` says why not
    (``None`` when they were). The counts are of the record's keys:
    ``reusable`` (with a saved array the simulation may store, flagged
    dependencies allowing), ``conditional`` (reusable keys that depend on
    flagged keys), ``flagged`` (keys whose formulas made a declared
    current-law call, always recalculated) and ``recomputed`` (keys the
    reform can change).
    """

    used: bool
    reason: str | None
    reusable: int = 0
    conditional: int = 0
    flagged: int = 0
    recomputed: int = 0


def _read_only_copy(array: np.ndarray) -> np.ndarray:
    """``array`` if it is already non-writable, else a non-writable copy."""
    if array.flags.writeable:
        array = array.copy()
    array.flags.writeable = False
    return array


def _check_storable(array: np.ndarray, name: str) -> np.ndarray:
    """``array`` as a plain one-dimensional array, or ``TypeError``."""
    if isinstance(array, np.ma.MaskedArray):
        message = f"The array for {name} is a masked array; seeds hold plain arrays."
        raise TypeError(message)
    if not isinstance(array, np.ndarray):
        message = f"The value for {name} is a {type(array).__name__}, not an array."
        raise TypeError(message)
    array = np.asarray(array)
    if array.ndim != 1:
        message = f"The array for {name} has {array.ndim} dimensions, not one."
        raise TypeError(message)
    kind = array.dtype.kind
    if kind == "O":
        if not all(isinstance(value, str) for value in array):
            message = (
                f"The array for {name} holds objects that are not strings; seeds "
                "hold numbers, booleans, dates, strings and Enum values."
            )
            raise TypeError(message)
        # HDF5's variable-length strings end at a NUL character.
        if any("\x00" in value for value in array):
            message = (
                f"The array for {name} holds strings with a NUL character, which "
                "a seeds file cannot hold."
            )
            raise TypeError(message)
    elif kind not in "biufMmUS":
        message = (
            f"The array for {name} has dtype {array.dtype}; seeds hold numbers, "
            "booleans, dates, strings and Enum values."
        )
        raise TypeError(message)
    return array


class Seeds:
    """The values a simulation run without a reform calculated, with what each read.

    ``arrays`` maps each :class:`DependencyKey` (branch path, variable,
    period) to its value; an Enum value is held as its positions, with the
    member names in position order in ``enum_members`` by variable.
    ``input_keys`` are the keys of inputs a formula set on a branch: saved
    with the rest, never stored from. ``record`` is the
    :class:`DependencyRecord`; ``entity_ids`` each entity's ID array,
    ``memberships`` each group entity's :class:`Membership`, and
    ``parameter_tree_digest`` the digest of the run's parameter tree.
    Every array is non-writable (an array given writable is copied).
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        arrays: Mapping[DependencyKey, np.ndarray],
        record: DependencyRecord,
        entity_ids: Mapping[str, np.ndarray],
        memberships: Mapping[str, Membership],
        parameter_tree_digest: str,
        enum_members: Mapping[str, Iterable[str]] | None = None,
        input_keys: Iterable[DependencyKey] = (),
        source_run_id: str | None = None,
        policyengine_core_version: str | None = None,
    ) -> None:
        """Hold the seeds, keeping every array non-writable."""
        names = {
            variable: tuple(members)
            for variable, members in (enum_members or {}).items()
        }
        stored = {}
        for key, given_array in arrays.items():
            array = given_array
            if isinstance(array, EnumArray):
                members = _enum_member_names(array.possible_values)
                if names.setdefault(key.variable, members) != members:
                    message = (
                        f'The Enum values of "{key.variable}" name different members '
                        "in different keys."
                    )
                    raise ValueError(message)
                array = array.view(np.ndarray)
            array = _check_storable(array, f'"{key.variable}" at {key.period}')
            stored[key] = _read_only_copy(array)
        self.arrays: dict[DependencyKey, np.ndarray] = stored
        self.record = record
        self.entity_ids: dict[str, np.ndarray] = {
            entity: _read_only_copy(np.asarray(ids))
            for entity, ids in entity_ids.items()
        }
        self.memberships: dict[str, Membership] = {
            entity: Membership(
                _read_only_copy(np.asarray(membership.group_index)),
                _read_only_copy(np.asarray(membership.roles, dtype=object)),
            )
            for entity, membership in memberships.items()
        }
        self.parameter_tree_digest = parameter_tree_digest
        self.enum_members: dict[str, tuple[str, ...]] = names
        self.input_keys: frozenset[DependencyKey] = frozenset(input_keys)
        self.source_run_id = source_run_id
        self.policyengine_core_version = (
            _core_version()
            if policyengine_core_version is None
            else policyengine_core_version
        )

    def __setstate__(self, state: dict) -> None:
        """Restore the seeds; unpickled and deep-copied arrays come back writable."""
        self.__dict__.update(state)
        for array in self._all_arrays():
            array.flags.writeable = False

    def _all_arrays(self) -> Iterator[np.ndarray]:
        yield from self.arrays.values()
        yield from self.entity_ids.values()
        for membership in self.memberships.values():
            yield membership.group_index
            yield membership.roles

    def save(self, path: str | os.PathLike) -> None:
        """Write the seeds to one HDF5 file at ``path``.

        The arrays of each dtype are concatenated into one dataset under
        ``packed``; the JSON manifest in the root attribute ``manifest``
        names the format and version and gives each key's dataset, offset
        and length (counted in the dataset's elements), and whether it is an
        input. The dependency record is gzip-compressed JSON in the dataset
        ``record``. Written to a temporary file in the same directory and
        moved into place, so ``path`` never holds a partly written file.
        """
        path = Path(path)
        temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.partial")
        os.close(os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        try:
            with h5py.File(temporary_path, "w") as file:
                file.attrs[MANIFEST_ATTRIBUTE] = json.dumps(
                    self._write_datasets(file),
                    sort_keys=True,
                )
            temporary_path.replace(path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def _write_datasets(self, file: h5py.File) -> dict:
        chunks: dict[str, list[np.ndarray]] = {}
        sizes: dict[str, int] = {}
        entries = []
        for key, array in sorted(
            self.arrays.items(),
            key=lambda item: _key_order(item[0]),
        ):
            stored, label = _storage_form(array)
            offset = sizes.get(label, 0)
            chunks.setdefault(label, []).append(stored)
            sizes[label] = offset + len(stored)
            entries.append(
                {
                    "branch_path": list(key.branch_path),
                    "variable": key.variable,
                    "period": key.period.to_json(),
                    "dtype": label,
                    "offset": offset,
                    "length": len(stored),
                    "input": key in self.input_keys,
                },
            )
        datasets = []
        for index, (label, parts) in enumerate(sorted(chunks.items())):
            name = f"packed/{index}"
            _write_dataset(file, name, np.concatenate(parts), label)
            datasets.append({"name": name, "dtype": label})
        dataset_of = {entry["dtype"]: entry["name"] for entry in datasets}
        for entry in entries:
            entry["dataset"] = dataset_of[entry.pop("dtype")]
        entities = []
        for entity, ids in sorted(self.entity_ids.items()):
            entities.append(
                {"key": entity, **_write_whole(file, f"entity_ids/{entity}", ids)},
            )
        memberships = []
        for entity, membership in sorted(self.memberships.items()):
            memberships.append(
                {
                    "key": entity,
                    "group_index": _write_whole(
                        file,
                        f"memberships/{entity}/group_index",
                        membership.group_index,
                    ),
                    "roles": _write_whole(
                        file,
                        f"memberships/{entity}/roles",
                        membership.roles,
                    ),
                },
            )
        record_bytes = gzip.compress(
            json.dumps(self.record.to_json(), separators=(",", ":")).encode("utf-8"),
        )
        file.create_dataset("record", data=np.frombuffer(record_bytes, dtype=np.uint8))
        return {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "policyengine_core_version": self.policyengine_core_version,
            "source_run_id": self.source_run_id,
            "parameter_tree_digest": self.parameter_tree_digest,
            "record": {"dataset": "record", "encoding": "gzip-json"},
            "enum_members": {
                variable: list(members)
                for variable, members in sorted(self.enum_members.items())
            },
            "datasets": datasets,
            "arrays": entries,
            "entities": entities,
            "memberships": memberships,
        }

    @classmethod
    def load(cls, path: str | os.PathLike) -> Seeds:
        """Read seeds :meth:`save` wrote.

        Refuses a file whose manifest names another format, or a version of
        this format newer than this core's (``FORMAT_VERSION``). Each saved
        array is a non-writable view of its dtype's packed dataset, read once.
        """
        with h5py.File(path, "r") as file:
            manifest = _read_manifest(file, path)
            packed = {
                entry["name"]: _read_dataset(file, entry["name"], entry["dtype"])
                for entry in manifest["datasets"]
            }
            arrays = {}
            input_keys = set()
            for entry in manifest["arrays"]:
                key = DependencyKey(
                    tuple(entry["branch_path"]),
                    entry["variable"],
                    PeriodKey.from_json(entry["period"]),
                )
                stored, label = packed[entry["dataset"]]
                offset = entry["offset"]
                arrays[key] = _from_storage(
                    stored[offset : offset + entry["length"]],
                    label,
                )
                if entry["input"]:
                    input_keys.add(key)
            entity_ids = {
                entry["key"]: _read_whole(file, entry) for entry in manifest["entities"]
            }
            memberships = {
                entry["key"]: Membership(
                    _read_whole(file, entry["group_index"]),
                    _read_whole(file, entry["roles"]),
                )
                for entry in manifest["memberships"]
            }
            record_bytes = file[manifest["record"]["dataset"]][()].tobytes()
        record = DependencyRecord.from_json(
            json.loads(gzip.decompress(record_bytes).decode("utf-8")),
        )
        return cls(
            arrays,
            record,
            entity_ids=entity_ids,
            memberships=memberships,
            parameter_tree_digest=manifest["parameter_tree_digest"],
            enum_members=manifest["enum_members"],
            input_keys=input_keys,
            source_run_id=manifest.get("source_run_id"),
            policyengine_core_version=manifest.get("policyengine_core_version"),
        )


def _key_order(key: DependencyKey) -> tuple:
    period = key.period
    return (
        key.branch_path,
        key.variable,
        period.unit,
        period.start,
        -1 if period.size is None else period.size,
    )


def _storage_form(array: np.ndarray) -> tuple[np.ndarray, str]:
    """``array`` as HDF5 stores it, and the label that gives back its dtype.

    Numbers and booleans are stored as they are; dates and time spans as
    64-bit integers; fixed-width text as its code points (``U``) or bytes
    (``S``); strings held as objects as UTF-8 text. The label is the
    array's ``dtype.str``, or ``"str"`` for strings held as objects.
    """
    kind = array.dtype.kind
    if kind == "O":
        return array, STRING_DTYPE_LABEL
    if kind in "Mm":
        stored = array.view(np.int64)
    elif kind == "U":
        stored = np.ascontiguousarray(array).view(np.uint32)
    elif kind == "S":
        stored = np.ascontiguousarray(array).view(np.uint8)
    else:
        stored = array
    return stored, array.dtype.str


def _from_storage(stored: np.ndarray, label: str) -> np.ndarray:
    if label == STRING_DTYPE_LABEL:
        return stored
    dtype = np.dtype(label)
    if dtype.kind in "MmUS":
        return stored.view(dtype)
    return stored


def _write_dataset(file: h5py.File, name: str, stored: np.ndarray, label: str) -> None:
    if label == STRING_DTYPE_LABEL:
        file.create_dataset(name, data=stored, dtype=h5py.string_dtype("utf-8"))
    else:
        file.create_dataset(name, data=stored)


def _read_dataset(file: h5py.File, name: str, label: str) -> tuple[np.ndarray, str]:
    data = file[name]
    if label == STRING_DTYPE_LABEL:
        stored = np.array(data.asstr()[()], dtype=object)
    else:
        dtype = np.dtype(label)
        if dtype.kind in "Mm":
            storage_dtype = np.dtype(np.int64)
        elif dtype.kind == "U":
            storage_dtype = np.dtype(np.uint32)
        elif dtype.kind == "S":
            storage_dtype = np.dtype(np.uint8)
        else:
            storage_dtype = dtype
        stored = np.asarray(data[()]).astype(storage_dtype, copy=False)
    stored.flags.writeable = False
    return stored, label


def _write_whole(file: h5py.File, name: str, array: np.ndarray) -> dict:
    array = _check_storable(array, name)
    stored, label = _storage_form(array)
    _write_dataset(file, name, stored, label)
    return {"dataset": name, "dtype": label}


def _read_whole(file: h5py.File, entry: Mapping) -> np.ndarray:
    stored, label = _read_dataset(file, entry["dataset"], entry["dtype"])
    return _from_storage(stored, label)


def _read_manifest(file: h5py.File, path: str | os.PathLike) -> dict:
    raw_manifest = file.attrs.get(MANIFEST_ATTRIBUTE)
    if raw_manifest is None:
        message = (
            f"{path} has no '{MANIFEST_ATTRIBUTE}' attribute, so it is not a file "
            f"of the format '{FORMAT_NAME}'."
        )
        raise ValueError(message)
    manifest = json.loads(raw_manifest)
    if manifest.get("format") != FORMAT_NAME:
        message = (
            f"{path} is a file of the format {manifest.get('format')!r}, "
            f"not '{FORMAT_NAME}'."
        )
        raise ValueError(message)
    version = manifest.get("format_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or not 1 <= version <= FORMAT_VERSION
    ):
        message = (
            f"{path} has format version {version!r}; this policyengine-core reads "
            f"versions 1 to {FORMAT_VERSION}."
        )
        raise ValueError(message)
    return manifest


# Recording and export.


class _NonWritableStores:
    """The simulations whose holders store non-writable arrays.

    They store them while :func:`record_for_seeds` runs.
    Each one's storages are flagged read-only (see
    ``InMemoryStorage.make_read_only``) without copying the arrays a branch
    still shares with its parent: the parent's are non-writable too, so
    nothing can write into them in place. The flag is cleared at the end;
    the arrays held meanwhile stay non-writable. The simulations are held by
    weak references, so a branch a formula removes is freed as it would be
    without recording.
    """

    def __init__(self) -> None:
        self._simulations: list[weakref.ref] = []

    def add(self, simulation: Simulation) -> None:
        simulation.__dict__["_non_writable_stores"] = self
        self._simulations.append(weakref.ref(simulation))
        for population in simulation.populations.values():
            for holder in population._holders.values():
                _store_non_writable(holder)

    def release(self) -> None:
        simulations = [reference() for reference in self._simulations]
        self._simulations = []
        for simulation in simulations:
            if simulation is None:
                continue
            simulation.__dict__.pop("_non_writable_stores", None)
            if simulation.read_only:
                continue
            for population in simulation.populations.values():
                for holder in population._holders.values():
                    for storage in (holder._memory_storage, holder._disk_storage):
                        if storage is not None:
                            storage.read_only = False


def _store_non_writable(holder: Holder) -> None:
    """Mark what ``holder`` stores from here on non-writable, and what it holds now.

    Arrays its storage still shares are left as they are (see above).
    """
    for storage in (holder._memory_storage, holder._disk_storage):
        if storage is None or storage.read_only:
            continue
        storage.read_only = True
        shared = getattr(storage, "_shared", ())
        for storage_key, array in getattr(storage, "_arrays", {}).items():
            if storage_key not in shared:
                make_non_writable(array)


def _simulation_tree(
    simulation: Simulation,
) -> Iterator[tuple[Simulation, tuple[str, ...]]]:
    """Yield ``simulation`` and its registered branches, with each one's branch path.

    Branches of branches are included, recursively.
    """
    seen = set()
    stack = [(simulation, (simulation.branch_name,))]
    while stack:
        current, branch_path = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current, branch_path
        for name, branch in list(current.branches.items()):
            stack.append((branch, (*branch_path, name)))


@contextlib.contextmanager
def record_for_seeds(simulation: Simulation) -> Iterator[DependencyRecorder]:
    """Record what each value read, for :func:`export_seeds`.

    For example::

        with record_for_seeds(simulation) as recorder:
            simulation.calculate("household_net_income", 2026)
        seeds = export_seeds(simulation, recorder.record())

    Enters ``simulation.record_dependencies()`` and yields its recorder.
    While the block runs, every array the simulation and its branches (those
    it holds and those made meanwhile) store is non-writable, inputs
    included, so the value saved is the value every reader got: a formula
    that writes into an array it read raises numpy's ``ValueError``. The
    arrays they hold when the block starts, and those stored in it, stay
    non-writable after it: an input array passed to ``set_input`` and stored
    as it was given included.
    """
    with simulation.record_dependencies() as recorder:
        stores = _NonWritableStores()
        try:
            for member, _branch_path in _simulation_tree(simulation):
                stores.add(member)
            yield recorder
        finally:
            stores.release()


def export_seeds(  # noqa: C901, PLR0912
    simulation: Simulation,
    record: DependencyRecord,
    source_run_id: str | None = None,
) -> Seeds:
    """Collect what ``simulation`` stored, with ``record``, as :class:`Seeds`.

    ``simulation`` is a run without a reform; ``record`` is the dependency
    record of its calculations (see :func:`record_for_seeds`). Every value
    the simulation and its registered branches store under their own name is
    saved by branch path, except the simulation's own inputs; inputs set on
    branches are saved and marked. An array seeds cannot hold (a masked
    array, objects that are not strings) is left out, with a warning.
    Arrays that are non-writable are kept as they are, others copied.
    Raises ``ValueError`` for a simulation that compares with current law
    or is a branch.
    """
    if simulation._current_law_source().compares:
        message = (
            "This simulation compares with current law; seeds come from a run "
            "without a reform."
        )
        raise ValueError(message)
    if getattr(simulation, "parent_branch", None) is not None:
        message = (
            "This simulation is a branch; export seeds from the simulation it was "
            "branched from."
        )
        raise ValueError(message)
    arrays = {}
    input_keys = set()
    enum_members: dict[str, tuple[str, ...]] = {}
    for member, branch_path in _simulation_tree(simulation):
        is_root = member is simulation
        for population in member.populations.values():
            for holder in population._holders.values():
                variable = holder.variable
                for stored_branch, period in holder.get_known_branch_periods():
                    if stored_branch != member.branch_name:
                        continue
                    is_input = holder._is_input(period, stored_branch)
                    if is_input and is_root:
                        continue
                    key = DependencyKey(
                        branch_path,
                        variable.name,
                        PeriodKey.from_period(period),
                    )
                    array = holder._get_array_from_storage(period, stored_branch)
                    try:
                        if isinstance(array, EnumArray):
                            members = _enum_member_names(array.possible_values)
                            enum_members.setdefault(variable.name, members)
                            array = array.view(np.ndarray)
                        _check_storable(array, f'"{variable.name}" at {period}')
                    except TypeError as error:
                        LOGGER.warning("Left out of the seeds: %s", error)
                        continue
                    arrays[key] = array
                    if is_input:
                        input_keys.add(key)
    entity_ids = {}
    memberships = {}
    for entity_key, population in simulation.populations.items():
        entity_ids[entity_key] = np.asarray(population.ids)
        if not population.entity.is_person:
            memberships[entity_key] = _membership_of(population)
    return Seeds(
        arrays,
        record,
        entity_ids=entity_ids,
        memberships=memberships,
        parameter_tree_digest=parameter_tree_digest(
            simulation.tax_benefit_system.parameters,
        ),
        enum_members=enum_members,
        input_keys=input_keys,
        source_run_id=source_run_id,
    )


def _membership_of(population: GroupPopulation) -> Membership:
    return Membership(
        np.asarray(population.members_entity_id),
        np.array([role.key for role in population.members_role], dtype=object),
    )


# Attaching.


def _check_memberships(simulation: Simulation, seeds: Seeds) -> None:
    for entity_key, population in simulation.populations.items():
        if population.entity.is_person:
            continue
        saved = seeds.memberships.get(entity_key)
        if saved is None:
            message = (
                f'The seeds have no membership for the entity "{entity_key}", which '
                "this simulation has."
            )
            raise SeedsMismatchError(
                message,
                entity=entity_key,
            )
        membership = _membership_of(population)
        if not (
            membership.group_index.shape == saved.group_index.shape
            and np.array_equal(membership.group_index, saved.group_index)
        ):
            message = (
                "The seeds were calculated for another population: the members of "
                f'each "{entity_key}" differ.'
            )
            raise SeedsMismatchError(
                message,
                entity=entity_key,
            )
        if list(membership.roles) != list(_comparable_ids(saved.roles)):
            message = (
                "The seeds were calculated for another population: the roles of "
                f'the members of each "{entity_key}" differ.'
            )
            raise SeedsMismatchError(
                message,
                entity=entity_key,
            )


def attach(simulation: Simulation, seeds: Seeds) -> SeedingOutcome:
    """See ``Simulation.attach_seeds``."""
    check_population(
        simulation,
        seeds,
        error_class=SeedsMismatchError,
        described_as="seeds",
    )
    _check_memberships(simulation, seeds)
    digest = parameter_tree_digest(simulation._current_law_system().parameters)
    if digest != seeds.parameter_tree_digest:
        message = (
            "The seeds were calculated with other parameters than this "
            "simulation's current law: the parameter tree digests differ."
        )
        raise SeedsMismatchError(message)
    classification = classify_keys(seeds.record, simulation)
    if classification.refusal is not None:
        LOGGER.info(
            "Running without the seeds of simulation run %s: %s",
            "(no id given)" if seeds.source_run_id is None else seeds.source_run_id,
            classification.refusal,
        )
        return SeedingOutcome(used=False, reason=classification.refusal)
    source = SeedSource(simulation, seeds, classification)
    simulation.__dict__["_seed_source"] = source
    simulation.__dict__["_seed_branch_path"] = (simulation.branch_name,)
    outcome = SeedingOutcome(
        used=True,
        reason=None,
        reusable=len(source.seedable),
        conditional=sum(1 for key in source.seedable if key in source.conditional),
        flagged=len(classification.flagged),
        recomputed=len(classification.recomputed),
    )
    LOGGER.info(
        "Attached the seeds of simulation run %s: %s keys reusable (%s of them "
        "once flagged keys compare equal), %s flagged, %s recomputed.",
        "(no id given)" if seeds.source_run_id is None else seeds.source_run_id,
        outcome.reusable,
        outcome.conditional,
        outcome.flagged,
        outcome.recomputed,
    )
    return outcome


def _identical(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two arrays are the same bit for bit, NaN payloads aside."""
    first = np.asarray(first)
    second = np.asarray(second)
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    if first.dtype.kind == "O":
        return list(first) == list(second)
    if first.dtype.kind in "fc":
        return bool(
            np.array_equal(first, second, equal_nan=True)
            and np.array_equal(np.signbit(first), np.signbit(second)),
        )
    return first.tobytes() == second.tobytes()


def _log_stop(seeds: Seeds, reason: str) -> None:
    LOGGER.warning(
        "Stopped storing values from the seeds of simulation run %s, because "
        "%s; values not stored yet are calculated.",
        "(no id given)" if seeds.source_run_id is None else seeds.source_run_id,
        reason,
    )


class _ParameterState(NamedTuple):
    """A system's parameter tree as ``Simulation.make_read_only`` records it.

    It holds the top node's ``children`` mapping (the same while the system
    has the same tree), and the change count of each node that counts the
    tree's changes.
    """

    system: TaxBenefitSystem
    children: Mapping[str, object] | None
    change_counts: tuple[tuple[object, int], ...]

    @classmethod
    def of(cls, system: TaxBenefitSystem) -> _ParameterState:
        parameters = system.parameters
        return cls(
            system,
            getattr(parameters, "children", None),
            tuple(
                (counting_node, getattr(counting_node, "_change_count", 0))
                for counting_node in change_counting_nodes(parameters)
            ),
        )

    def changed(self) -> bool:
        """Whether the system has another tree now, or the tree changed."""
        if getattr(self.system.parameters, "children", None) is not self.children:
            return True
        return any(
            getattr(counting_node, "_change_count", 0) != change_count
            for counting_node, change_count in self.change_counts
        )

    def same_tree(self, other: _ParameterState) -> bool:
        """Whether ``other`` reads the same parameter values.

        It does when its top node has the same ``children`` mapping, and its
        changes are counted by the same nodes, with the same counts. A
        shallow copy of a system shares its tree, and a shallow copy of the
        tree's top node shares its children and counting nodes.
        """
        return (
            self.children is not None
            and other.children is self.children
            and len(other.change_counts) == len(self.change_counts)
            and all(
                counting_node is other_counting_node and change_count == other_count
                for (counting_node, change_count), (
                    other_counting_node,
                    other_count,
                ) in zip(self.change_counts, other.change_counts, strict=False)
            )
        )


def _within(branch_path: tuple[str, ...], outer_path: tuple[str, ...]) -> bool:
    """Whether ``branch_path`` is ``outer_path`` or a branch made from it."""
    return branch_path[: len(outer_path)] == outer_path


def _setters_of_own_input(
    record: DependencyRecord,
    input_key: DependencyKey,
) -> tuple[DependencyKey, ...]:
    """Return the key of the formula that set ``input_key`` on its own simulation.

    The recorder gives such an input the formula's own key and what the
    formula had read until then as its reads, so the formula's key is the
    read whose own reads hold all the others. If none does, every read.
    """
    reads = record.keys[input_key].reads
    others_by_read = {read: set(reads) - {read} for read in reads}
    setters = tuple(
        read
        for read in reads
        if read in record.keys and others_by_read[read] <= set(record.keys[read].reads)
    )
    return setters or reads


def _keys_with_seen_side_effects(  # noqa: C901, PLR0912
    record: DependencyRecord,
) -> frozenset[DependencyKey]:
    """Return the keys whose formulas must run for side effects, and their readers.

    These are the keys whose formulas must run because another formula may
    see what they did besides storing their value, and every key that read
    them, directly or not (storing such a reader's value would skip them).

    A formula's side effects are the inputs it set (on its own simulation,
    or on a branch: ``branch_inputs``) and the tax-benefit systems it
    replaced (``system_changes``). An input set on a formula's own
    simulation counts always. Inputs set on a branch, and a branch's
    system replaced, count when more than one key sets them or reads that
    branch's values from outside it: a formula whose branch only it uses
    may be skipped with its branch.
    """
    branch_input_keys = set()
    setters_by_path: dict[tuple[str, ...], set[DependencyKey]] = {}
    for key, key_record in record.keys.items():
        for input_key in key_record.branch_inputs:
            branch_input_keys.add(input_key)
            setters_by_path.setdefault(input_key.branch_path, set()).add(key)
    for branch_path, change in record.system_changes.items():
        setters_by_path.setdefault(branch_path, set()).update(change.changed_by)
    starts: set[DependencyKey] = set()
    for key, key_record in record.keys.items():
        if key_record.is_input and key_record.reads and key not in branch_input_keys:
            starts.update(_setters_of_own_input(record, key))
    readers_from_outside: dict[tuple[str, ...], set[DependencyKey]] = {
        branch_path: set() for branch_path in setters_by_path
    }
    for key, key_record in record.keys.items():
        read_paths = {read.branch_path for read in key_record.reads}
        read_paths.update(
            listed.branch_path for listed in key_record.known_periods_reads
        )
        for read_path in read_paths:
            for length in range(1, len(read_path) + 1):
                readers = readers_from_outside.get(read_path[:length])
                if readers is not None and not _within(
                    key.branch_path,
                    read_path[:length],
                ):
                    readers.add(key)
    for branch_path, setters in setters_by_path.items():
        # The simulation the seeds are attached to is seen by every formula.
        if (
            len(branch_path) == 1
            or len(setters | readers_from_outside[branch_path]) > 1
        ):
            starts.update(setters)
    dependents = record.dependents()
    found: set[DependencyKey] = set()
    stack = list(starts)
    while stack:
        key = stack.pop()
        if key not in found:
            found.add(key)
            stack.extend(dependents.get(key, ()))
    return frozenset(found)


def _keeps_values(simulation: Simulation, holder: Holder) -> bool:
    """Whether ``holder`` keeps the values ``simulation`` calculates.

    Not when its variable is never stored, or is on the system's cache
    blacklist with ``opt_out_cache`` set (``Holder.put_in_cache``). Change D
    stores nothing in such a holder: policyengine-us's replacement of
    ``Simulation._cache_result`` keeps its own record of those values.
    """
    if holder._do_not_store:
        return False
    blacklist = simulation.tax_benefit_system.cache_blacklist
    return not (
        simulation.opt_out_cache and blacklist and holder.variable.name in blacklist
    )


def _cache_under(  # noqa: PLR0913, PLR0917
    simulation: Simulation,
    holder: Holder,
    array: np.ndarray,
    period: Period,
    input_state: tuple[int, int, int],
    branch_name: str,
) -> np.ndarray:
    """Store a saved array in ``simulation``'s holder under ``branch_name``.

    Change D, on the measurement branch only: ``branch_name`` is that of a
    simulation ``simulation`` was branched from, where ``Holder.get_array``
    looks after a miss at the branch's own name. Otherwise as
    ``Simulation._cache_result`` (core's, which policyengine-us replaces with
    a function of the same arguments, so it cannot take the name): an input
    set meanwhile is the value; a value an input change may have made
    obsolete is returned but not kept.
    """
    # Imported here: the simulation module imports this one when attaching.
    from policyengine_core.simulations.simulation import (  # noqa: PLC0415
        _calculation_frames,
    )

    if simulation.read_only:
        make_non_writable(array)
    epoch, inputs_set, started_at = input_state
    if inputs_set != simulation._inputs_set:
        stored_input = simulation._input_set_meanwhile(holder, period, started_at)
        if stored_input is not None:
            return stored_input
    frames = _calculation_frames.get()
    may_keep = not frames or frames[-1].may_keep()
    if epoch == simulation._input_epoch and may_keep:
        holder.put_in_cache(array, period, branch_name, derived=True)
    else:
        # Not kept, but whatever reads it is stored after it all the same.
        holder._record_store(period, next_sequence_number())
        if (
            frames
            and frames[-1].simulation is simulation
            and epoch == simulation._input_epoch
            and inputs_set == simulation._inputs_set
        ):
            frames[-1].remember(holder.variable.name, period, array)
    return array


def _reaches_directly(key_record, inputs: dict[str, list[Period]]) -> bool:
    """Whether an input in ``inputs`` reaches a key's value without its reads' reads.

    Change D, on the measurement branch only. As ``earliest_dependency``
    finds it in a store history ``SeedSource._record_dependencies`` wrote
    the key into: a read, or a store record a formula wrote, of an input's
    variable for a period sharing a day with the input's; a derived mark
    or a read of the known periods of an input's variable (any period);
    or any other mark but a no-value one, from which values may depend on
    anything.
    """
    for mark in key_record.store_marks:
        if mark.kind == DERIVED and mark.variable is not None:
            if mark.variable in inputs:
                return True
        elif mark.kind == STORE_RECORD and mark.key is not None:
            input_periods = inputs.get(mark.key.variable)
            if input_periods and any(
                periods_overlap(mark.key.period.to_period(), period)
                for period in input_periods
            ):
                return True
        elif mark.kind != NO_VALUE:
            return True
    if any(listed.variable in inputs for listed in key_record.known_periods_reads):
        return True
    for read in key_record.reads:
        input_periods = inputs.get(read.variable)
        if input_periods and any(
            periods_overlap(read.period.to_period(), period) for period in input_periods
        ):
            return True
    return False


def _reads_from_ancestors(
    record: DependencyRecord,
) -> frozenset[tuple[tuple[str, ...], DependencyKey]]:
    """List the values branches read from the simulations they were made from.

    Each entry is a branch path and a key on a shorter path that the branch
    path starts with (an ancestor's key), read by a value calculated on that
    branch path: ``Holder.get_array`` found it in the branch's copy of its
    parent's values, and the recorder files such a read under the branch
    path of the simulation that stores the value (``_storing_path``).
    Inputs are left out: an input a formula set on a branch lists what that
    formula had read, and the formula's own key, though the branch read
    neither.
    """
    found: set[tuple[tuple[str, ...], DependencyKey]] = set()
    for key, key_record in record.keys.items():
        if key_record.is_input:
            continue
        branch_path = key.branch_path
        for read in key_record.reads:
            read_path = read.branch_path
            if len(read_path) < len(branch_path) and _within(branch_path, read_path):
                found.add((branch_path, read))
    return frozenset(found)


class SeedSource:
    """Attached seeds, shared by a seeded simulation and its branches.

    Holds the keys the simulation may store from their saved arrays
    (``seedable``: reusable, with a saved array, not an input, and not
    calculated for what its formula, or one it read, did besides storing
    its value), the flagged keys each conditional key waits on, the outcome
    of each flagged key's comparison, how many times the seeded run created
    each branch path (a path created more than once is not seeded), the
    tax-benefit system the seeds were attached with (``system``: a
    simulation with another, other than a copy sharing its parameter tree
    and variables, stores no seeds), the state of its and the
    current-law parameter trees then, whether seeding stopped for the whole
    run (``stopped``), and, for each store history and each simulation, the
    keys whose dependencies it already records or counts as requested.

    Measurement branch only (task 1.9 · 1, change D): a branch that finds no
    saved value at its own branch path may take the saved value of a
    simulation it was branched from, when the record shows that the branch
    read that value from its copy of that simulation's values rather than
    calculating it (``_ancestor_key``). ``_values_from_ancestors`` turns this
    on or off for the seeds attached from then on, and ``ancestor_stores``
    counts the values stored this way, by the branch path they were stored
    on (``ancestor_stored`` lists each). It does not when an input stored on
    the branch, or on a simulation between it and that one, may reach what
    the value read (``_inputs_reach``, whose processor time
    ``input_check_seconds`` adds up).
    """

    _values_from_ancestors: bool = True
    """Whether seeds attached from now on store ancestors' values in branches."""

    def __init__(
        self,
        simulation: Simulation,
        seeds: Seeds,
        classification: KeyClassification,
    ) -> None:
        """Work out which saved keys ``simulation``'s run may store."""
        self.seeds = seeds
        self.record = seeds.record
        with_side_effects = _keys_with_seen_side_effects(seeds.record)
        self.seedable: frozenset[DependencyKey] = frozenset(
            key
            for key in classification.reusable
            if key in seeds.arrays
            and key not in seeds.input_keys
            and key not in with_side_effects
        )
        self.conditional: dict[DependencyKey, frozenset[DependencyKey]] = {
            key: frozenset(flagged)
            for key, flagged in classification.conditional.items()
            if key in self.seedable
        }
        self.variables: frozenset[str] = frozenset(
            key.variable for key in self.seedable
        )
        self.system = simulation.tax_benefit_system
        self.stopped = False
        self._parameter_states = (
            _ParameterState.of(self.system),
            _ParameterState.of(simulation._current_law_system()),
        )
        self.flagged_outcomes: dict[DependencyKey, bool] = {}
        self.comparing: set[DependencyKey] = set()
        self.creations: dict[tuple[str, ...], int] = {}
        self._recorded = weakref.WeakKeyDictionary()
        self._counted_as_requested = weakref.WeakKeyDictionary()
        # Change D (measurement branch only): what branches read from their
        # ancestors while recording, and the recorded branch paths whose
        # values a branch may not take from an ancestor (created more than
        # once, or with a system a formula replaced, or under one).
        self._ancestor_reads: (
            frozenset[tuple[tuple[str, ...], DependencyKey]] | None
        ) = _reads_from_ancestors(seeds.record) if self._values_from_ancestors else None
        self._recorded_creations = dict(seeds.record.branch_creations)
        self._recorded_system_changes = tuple(seeds.record.system_changes)
        # Per set of inputs, whether they reach each key asked about
        # (``_inputs_reach``); per simulation, its own inputs.
        self._reached_by_inputs: dict[frozenset, dict[DependencyKey, bool]] = {}
        self.input_check_seconds = 0.0
        self._own_inputs_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.ancestor_stores: dict[tuple[str, ...], int] = {}
        self.ancestor_stored: list[
            tuple[weakref.ref, DependencyKey, DependencyKey, str, Period]
        ] = []
        # Each Enum variable's saved positions mapped to its Enum class here,
        # by member name (``None`` when the positions are the same).
        self.enum_lookups: dict[str, np.ndarray | None] = {}
        variables = simulation.tax_benefit_system.variables
        for variable_name in {key.variable for key in self.seedable}:
            variable = variables.get(variable_name)
            saved_members = seeds.enum_members.get(variable_name)
            if variable is None:
                continue
            is_enum = variable.value_type == Enum
            if is_enum != (saved_members is not None):
                message = (
                    f'"{variable_name}" is {"an" if is_enum else "not an"} Enum '
                    f"variable here, but its saved value is "
                    f"{'not an' if is_enum else 'an'} Enum value."
                )
                raise SeedsMismatchError(
                    message,
                    variable=variable_name,
                )
            if is_enum:
                self.enum_lookups[variable_name] = _enum_lookup(
                    variable_name,
                    saved_members,
                    variable.possible_values,
                )
        for key in self.seedable:
            variable = variables.get(key.variable)
            if variable is None:
                continue
            array = seeds.arrays[key]
            count = simulation.populations[variable.entity.key].count
            if len(array) != count:
                message = (
                    f'The saved value of "{key.variable}" for {key.period.unit} '
                    f"{key.period.start} has {len(array)} elements, but its entity "
                    f'"{variable.entity.key}" has {count} here.'
                )
                raise SeedsMismatchError(
                    message,
                    variable=key.variable,
                )
            lookup = self.enum_lookups.get(key.variable)
            if (
                lookup is not None
                and array.size
                and (array.min() < 0 or array.max() >= len(lookup))
            ):
                message = (
                    f'The saved values of "{key.variable}" hold Enum positions from '
                    f"{int(array.min())} to {int(array.max())}, outside the "
                    f"{len(lookup)} member names saved with them."
                )
                raise SeedsMismatchError(
                    message,
                    variable=key.variable,
                )

    def __getstate__(self) -> dict:
        """Copy the state without what was written into store histories.

        Store histories are not kept with their simulation's seeds: a copy
        records again what it stores.
        """
        state = self.__dict__.copy()
        state["_recorded"] = None
        state["_counted_as_requested"] = None
        # Weak references, which a copy cannot take.
        state["ancestor_stored"] = []
        state["_own_inputs_cache"] = None
        state["_reached_by_inputs"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore the state, with nothing written into store histories yet."""
        self.__dict__.update(state)
        self._recorded = weakref.WeakKeyDictionary()
        self._counted_as_requested = weakref.WeakKeyDictionary()
        self._own_inputs_cache = weakref.WeakKeyDictionary()

    def stop(self, reason: str) -> None:
        """Store no more seeds in the seeded run, and log why.

        The seeded run is the simulation the seeds were attached to and every
        branch of it.
        """
        if not self.stopped:
            self.stopped = True
            _log_stop(self.seeds, reason)

    def uses_seeded_system(self, simulation: Simulation) -> bool:
        """Whether ``simulation`` calculates with the system the seeds came with.

        It does with that system (a branch core makes without
        ``clone_system`` shares it), or with a copy holding the same ``variables``
        mapping and a parameter tree with the same values as when the seeds
        were attached (see :meth:`_ParameterState.same_tree`). A country
        package's ``clone`` may give each branch a shallow copy of the system
        (policyengine-us's does), with a shallow copy of the tree's top node
        for a traced simulation. A copy with a tree or a variables mapping of
        its own may calculate other values, and stores no seeds.
        """
        system = simulation.tax_benefit_system
        if system is self.system:
            return True
        if getattr(system, "variables", None) is not self.system.variables:
            return False
        return self._parameter_states[0].same_tree(_ParameterState.of(system))

    def branch_created(
        self,
        parent: Simulation,
        branch: Simulation,
        name: str,
    ) -> None:
        """Give a branch ``get_branch`` just made the seeds, and count its path."""
        parent_path = parent.__dict__.get("_seed_branch_path")
        if parent_path is None:
            return
        branch_path = (*parent_path, name)
        self.creations[branch_path] = self.creations.get(branch_path, 0) + 1
        branch.__dict__["_seed_source"] = self
        branch.__dict__["_seed_branch_path"] = branch_path

    def look_up(  # noqa: C901, PLR0911
        self,
        simulation: Simulation,
        holder: Holder,
        variable_name: str,
        period: Period,
        input_state: tuple[int, int, int],
    ) -> np.ndarray | None:
        """Store and return the saved array for ``variable_name`` at ``period``.

        It is stored in ``simulation``. Returns ``None`` when the value must
        be calculated instead.
        """
        if self.stopped or variable_name not in self.variables:
            return None
        if not self.uses_seeded_system(simulation):
            # A branch made with ``clone_system``, or one whose system was
            # replaced: its parameters may differ from the seeded run's.
            return None
        if any(state.changed() for state in self._parameter_states):
            self.stop(
                "a parameter, or a parameter tree, changed after the seeds were "
                "attached",
            )
            return None
        branch_path = simulation.__dict__.get("_seed_branch_path")
        if branch_path is None or self.creations.get(branch_path, 1) > 1:
            return None
        # Keyed as storage keys it, and so as it was saved: an eternal value
        # under eternity, twelve months starting on a month's first day as a
        # year.
        period_key = PeriodKey.from_period(holder._storage_period(period))
        key = DependencyKey(branch_path, variable_name, period_key)
        # The name the value is stored under in ``simulation``'s holder: its
        # own, or that of the ancestor whose saved value it takes (change D).
        storing_name = simulation.branch_name
        if key not in self.seedable:
            if not _keeps_values(simulation, holder):
                return None
            key = self._ancestor_key(key)
            if key is None or self._inputs_reach(simulation, key):
                return None
            storing_name = key.branch_path[-1]
        flagged_keys = self.conditional.get(key)
        if flagged_keys:
            for flagged_key in sorted(flagged_keys, key=_key_order):
                if not self._flagged_unchanged(simulation, flagged_key):
                    return None
            # A comparison may have calculated the value itself.
            stored = holder.get_array(period, simulation.branch_name)
            if stored is not None:
                return stored
        array = self._prepared(key, holder.variable)
        sequence_number = next_sequence_number()
        self._record_dependencies(simulation._get_store_history(), key, sequence_number)
        self._count_reads_as_requested(simulation, key)
        if storing_name == simulation.branch_name:
            array = simulation._cache_result(holder, array, period, input_state)
        else:
            array = _cache_under(
                simulation, holder, array, period, input_state, storing_name
            )
        if hasattr(simulation, "_fast_cache") and simulation._may_keep(input_state):
            simulation._fast_cache[(variable_name, period)] = array
        if storing_name != simulation.branch_name:
            self.ancestor_stores[branch_path] = (
                self.ancestor_stores.get(branch_path, 0) + 1
            )
            self.ancestor_stored.append(
                (
                    weakref.ref(simulation),
                    DependencyKey(branch_path, variable_name, period_key),
                    key,
                    storing_name,
                    period,
                )
            )
        return array

    def _ancestor_key(self, key: DependencyKey) -> DependencyKey | None:
        """Return the saved key of an ancestor a branch may take ``key``'s value from.

        Change D, on the measurement branch only. ``key`` is the asking
        branch's own key, which is not seedable. Its ancestors' branch paths
        are tried nearest first; the first one the record shows the branch
        read the value from (``_reads_from_ancestors``) decides: its key is
        returned when it is seedable (reusable, saved, not an input, not
        calculated for side effects) and its branch path was created once in
        this run. ``None`` (calculate) when change D is off; when the branch
        calculated or stored the value itself while recording (``key`` is in
        the record); when the branch path, or one it was made from, was
        created more than once while recording or had its system replaced by
        a formula; when an ancestor shares the name of the branch or of a
        nearer ancestor (the value stored under that name would be read for
        the nearer one); and when no ancestor's read is recorded. ``look_up``
        then checks the inputs set on the way (``_inputs_reach``).
        """
        if self._ancestor_reads is None or key in self.record.keys:
            return None
        branch_path = key.branch_path
        for length in range(1, len(branch_path) + 1):
            if (
                self._recorded_creations.get(branch_path[:length], 1) > 1
                or self.creations.get(branch_path[:length], 1) > 1
            ):
                return None
        if any(
            _within(branch_path, changed) for changed in self._recorded_system_changes
        ):
            return None
        names_nearer = {branch_path[-1]}
        for length in range(len(branch_path) - 1, 0, -1):
            ancestor_path = branch_path[:length]
            ancestor_name = ancestor_path[-1]
            if ancestor_name in names_nearer:
                return None
            names_nearer.add(ancestor_name)
            ancestor_key = DependencyKey(ancestor_path, key.variable, key.period)
            if (branch_path, ancestor_key) not in self._ancestor_reads:
                continue
            if ancestor_key not in self.seedable:
                return None
            return ancestor_key
        return None

    def _inputs_reach(
        self, simulation: Simulation, ancestor_key: DependencyKey
    ) -> bool:
        """Whether an input set here may change the value of ``ancestor_key``.

        Change D, on the measurement branch only. Checks the inputs stored
        under their own names in ``simulation`` and in each simulation between
        it and the ancestor whose saved value it would take. A full run gives
        a branch an ancestor's value only while no input on the way changes
        what that value read (an input set on a branch drops the values that
        may depend on it, ``Simulation._drop_values_that_may_depend_on``): the
        record shows the read happened, but this run's inputs may differ from
        the recorded run's. Any such input, changed or not, counts, so the
        value is calculated whenever one may reach it. An input reaches the
        value as ``StoreHistory.earliest_dependency`` would find it once
        ``_record_dependencies`` had written the value's dependencies (see
        ``_reaches_directly``). The processor time spent here is added up in
        ``input_check_seconds``.
        """
        started = time.process_time()
        try:
            between = len(simulation.__dict__["_seed_branch_path"]) - len(
                ancestor_key.branch_path
            )
            inputs: dict[str, list[Period]] = {}
            current = simulation
            for _ in range(between):
                for variable_name, period in self._own_inputs(current):
                    inputs.setdefault(variable_name, []).append(period)
                current = current.parent_branch
            if not inputs:
                return False
            signature = frozenset(
                (variable_name, period)
                for variable_name, input_periods in inputs.items()
                for period in input_periods
            )
            reached = self._reached_by_inputs.get(signature)
            if reached is None:
                reached = self._reached_by_inputs[signature] = {}
            return self._reaches(ancestor_key, inputs, reached)
        finally:
            self.input_check_seconds += time.process_time() - started

    def _reaches(
        self,
        key: DependencyKey,
        inputs: dict[str, list[Period]],
        reached: dict[DependencyKey, bool],
    ) -> bool:
        """Whether ``inputs`` reach ``key``'s value, directly or through its reads.

        ``reached`` holds the answers found so far for these inputs, shared
        by every key asked about. The record's reads can lead back to a key
        (an input a formula set on a branch lists that formula's reads), so
        a key counts as unreached only once every key it leads to has been
        searched: then none of those is reached either.
        """
        known = reached.get(key)
        if known is not None:
            return known
        keys = self.record.keys
        found = {key}
        waiting = [key]
        while waiting:
            current = waiting.pop()
            known = reached.get(current)
            if known is False:
                # Nothing it leads to is reached.
                continue
            if known:
                reached[key] = True
                return True
            key_record = keys.get(current)
            if key_record is None:
                continue
            if _reaches_directly(key_record, inputs):
                reached[current] = reached[key] = True
                return True
            for read in key_record.reads:
                if read not in found:
                    found.add(read)
                    waiting.append(read)
        for searched in found:
            reached[searched] = False
        return False

    def _own_inputs(self, simulation: Simulation) -> tuple[tuple[str, Period], ...]:
        """The inputs ``simulation`` stores under its own name, cached per input count."""
        count = simulation._inputs_set
        cached = self._own_inputs_cache.get(simulation)
        if cached is not None and cached[0] == count:
            return cached[1]
        own_name = simulation.branch_name
        inputs = tuple(
            (variable_name, period)
            for variable_name, branch_name, period in getattr(
                simulation, "_user_input_keys", ()
            )
            if branch_name == own_name
        )
        self._own_inputs_cache[simulation] = (count, inputs)
        return inputs

    def _prepared(self, key: DependencyKey, variable: Variable) -> np.ndarray:
        array = self.seeds.arrays[key]
        if variable.value_type != Enum:
            return array
        lookup = self.enum_lookups.get(key.variable)
        if lookup is not None:
            array = lookup[array]
            make_non_writable(array)
        enum_array = EnumArray(array, variable.possible_values)
        make_non_writable(enum_array)
        return enum_array

    def _flagged_unchanged(
        self,
        simulation: Simulation,
        flagged_key: DependencyKey,
    ) -> bool:
        """Whether ``flagged_key``, calculated again, equals its saved array.

        It is calculated at its branch path and period. ``False`` while its
        own comparison runs (a value looked up meanwhile is calculated by its
        formula), and when the branch path does not exist (yet) in the seeded
        run.
        """
        outcome = self.flagged_outcomes.get(flagged_key)
        if outcome is not None:
            return outcome
        if flagged_key in self.comparing:
            return False
        saved = self.seeds.arrays.get(flagged_key)
        if saved is None:
            self.flagged_outcomes[flagged_key] = False
            return False
        target = _simulation_at(simulation, flagged_key.branch_path)
        if target is None:
            return False
        self.comparing.add(flagged_key)
        try:
            # Enum values as positions, as a formula reads them (a
            # ``Microsimulation`` decodes them for a call from outside).
            value = target.calculate(
                flagged_key.variable,
                flagged_key.period.to_period(),
                decode_enums=False,
            )
        finally:
            self.comparing.discard(flagged_key)
        variable = target.tax_benefit_system.variables.get(flagged_key.variable)
        expected = saved
        if variable is not None and variable.value_type == Enum:
            expected = self._prepared(flagged_key, variable)
        outcome = _identical(np.asarray(value), np.asarray(expected))
        self.flagged_outcomes[flagged_key] = outcome
        return outcome

    def _record_dependencies(  # noqa: C901
        self,
        history: StoreHistory,
        key: DependencyKey,
        sequence_number: int,
    ) -> None:
        """Write into ``history`` what the value of ``key`` read, directly or not.

        The reads are written as stored at ``sequence_number``, so an input a
        branch sets later for any of them drops the value (see
        ``Simulation.set_input``). Keys whose dependencies ``history`` already
        records are skipped, until a drop empties its records.
        """
        generation, recorded = self._recorded.get(history, (None, None))
        if generation != history._generation:
            recorded = set()
            self._recorded[history] = (history._generation, recorded)
        stack = [key]
        while stack:
            current = stack.pop()
            if current in recorded:
                continue
            recorded.add(current)
            key_record = self.record.keys.get(current)
            if key_record is None:
                continue
            for mark in key_record.store_marks:
                if mark.kind == DERIVED and mark.variable is not None:
                    history.record_derived(mark.variable, sequence_number)
                elif mark.kind == STORE_RECORD and mark.key is not None:
                    # The formula wrote a store-history record for another
                    # key without storing a value there: write it again.
                    history.record_store(
                        mark.key.variable,
                        mark.key.period.to_period(),
                        sequence_number,
                    )
                elif mark.kind != NO_VALUE:
                    # Values stored from then on may come from anything.
                    history.record_unknown_sources(sequence_number)
                # A no-value mark: the key's reads are written below.
            for listed in key_record.known_periods_reads:
                # Its value may change when the variable gains a value at any
                # period, as a derived value's does.
                history.record_derived(listed.variable, sequence_number)
            for read in key_record.reads:
                history.record_store(
                    read.variable,
                    read.period.to_period(),
                    sequence_number,
                )
                stack.append(read)

    def _count_reads_as_requested(
        self,
        simulation: Simulation,
        key: DependencyKey,
    ) -> None:
        """Count as requested each variable the value of ``key`` read on its path.

        Each variable the value read, directly or not, on ``simulation``'s own
        branch path is counted as requested in ``simulation``, as calculating
        the value would have (``requires_computation_after``
        checks them; a full run counts a read on another branch as requested
        on that branch). Keys already walked for ``simulation`` are
        skipped.
        """
        own_path = key.branch_path
        requested = simulation._get_requested_variables()
        walked = self._counted_as_requested.get(simulation)
        if walked is None:
            walked = self._counted_as_requested[simulation] = set()
        stack = [key]
        while stack:
            current = stack.pop()
            if current in walked:
                continue
            walked.add(current)
            key_record = self.record.keys.get(current)
            if key_record is None:
                continue
            for read in key_record.reads:
                if read.branch_path == own_path:
                    requested.add(read.variable)
                stack.append(read)


def _enum_lookup(
    variable_name: str, saved_members: Iterable[str], enum_class: type[Enum]
) -> np.ndarray | None:
    positions = {item.name: item.index for item in enum_class}
    missing = [name for name in saved_members if name not in positions]
    if missing:
        message = (
            f'The saved values of "{variable_name}" name Enum members {missing} '
            "that its Enum class here does not have."
        )
        raise SeedsMismatchError(
            message,
            variable=variable_name,
        )
    lookup = np.array(
        [positions[name] for name in saved_members],
        dtype=ENUM_ARRAY_DTYPE,
    )
    if np.array_equal(lookup, np.arange(len(lookup))):
        return None
    return lookup


def _simulation_at(
    simulation: Simulation, branch_path: tuple[str, ...]
) -> Simulation | None:
    """Return the simulation at ``branch_path`` in ``simulation``'s seeded run."""
    root = simulation
    while getattr(root, "parent_branch", None) is not None:
        root = root.parent_branch
    if root.__dict__.get("_seed_branch_path") != branch_path[:1]:
        return None
    target = root
    for name in branch_path[1:]:
        target = target.branches.get(name)
        if target is None or target.__dict__.get("_seed_source") is None:
            return None
    return target
