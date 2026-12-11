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

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import json
import logging
import os
import uuid
import weakref
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

import h5py
import numpy as np

from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.store_history import (
    StoreHistory,
    next_sequence_number,
)
from policyengine_core.enums import ENUM_ARRAY_DTYPE, Enum, EnumArray
from policyengine_core import periods
from policyengine_core.periods import Period
from policyengine_core.simulations.current_law_values import (
    MANIFEST_ATTRIBUTE,
    STRING_DTYPE_LABEL,
    PeriodKey,
    _comparable_ids,
    _core_version,
    _enum_member_names,
    check_population,
)
from policyengine_core.parameters.parameter_node import change_counting_nodes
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
    from policyengine_core.holders import Holder
    from policyengine_core.simulations.reform_matching import KeyClassification
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

LOGGER = logging.getLogger(__name__)
"""Logs what happens to seeds: attached, refused, or dropped."""

FORMAT_NAME = "policyengine-core seeds"
"""The ``format`` a saved seeds file's manifest names."""

FORMAT_VERSION = 1
"""The version of the format this core writes, and the newest it reads."""


@dataclasses.dataclass(frozen=True, eq=False)
class Membership:
    """A group entity's membership: for each person, the position of their
    group (``members_entity_id``) and their role's key."""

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
    reason: Optional[str]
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


def _check_storable(array, name: str) -> np.ndarray:
    """``array`` as a plain one-dimensional array, or ``TypeError``."""
    if isinstance(array, np.ma.MaskedArray):
        raise TypeError(
            f"The array for {name} is a masked array; seeds hold plain arrays."
        )
    if not isinstance(array, np.ndarray):
        raise TypeError(
            f"The value for {name} is a {type(array).__name__}, not an array."
        )
    array = np.asarray(array)
    if array.ndim != 1:
        raise TypeError(f"The array for {name} has {array.ndim} dimensions, not one.")
    kind = array.dtype.kind
    if kind == "O":
        if not all(isinstance(value, str) for value in array):
            raise TypeError(
                f"The array for {name} holds objects that are not strings; seeds "
                "hold numbers, booleans, dates, strings and Enum values."
            )
        # HDF5's variable-length strings end at a NUL character.
        if any("\x00" in value for value in array):
            raise TypeError(
                f"The array for {name} holds strings with a NUL character, which "
                "a seeds file cannot hold."
            )
    elif kind not in "biufMmUS":
        raise TypeError(
            f"The array for {name} has dtype {array.dtype}; seeds hold numbers, "
            "booleans, dates, strings and Enum values."
        )
    return array


class Seeds:
    """The values a simulation run without a reform calculated, with what
    each read.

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

    def __init__(
        self,
        arrays: Mapping[DependencyKey, np.ndarray],
        record: DependencyRecord,
        entity_ids: Mapping[str, np.ndarray],
        memberships: Mapping[str, Membership],
        parameter_tree_digest: str,
        enum_members: Optional[Mapping[str, Iterable[str]]] = None,
        input_keys: Iterable[DependencyKey] = (),
        source_run_id: Optional[str] = None,
        policyengine_core_version: Optional[str] = None,
    ):
        names = {
            variable: tuple(members)
            for variable, members in (enum_members or {}).items()
        }
        stored = {}
        for key, array in arrays.items():
            if isinstance(array, EnumArray):
                members = _enum_member_names(array.possible_values)
                if names.setdefault(key.variable, members) != members:
                    raise ValueError(
                        f'The Enum values of "{key.variable}" name different members '
                        "in different keys."
                    )
                array = array.view(np.ndarray)
            array = _check_storable(array, f'"{key.variable}" at {key.period}')
            stored[key] = _read_only_copy(array)
        self.arrays: Dict[DependencyKey, np.ndarray] = stored
        self.record = record
        self.entity_ids: Dict[str, np.ndarray] = {
            entity: _read_only_copy(np.asarray(ids))
            for entity, ids in entity_ids.items()
        }
        self.memberships: Dict[str, Membership] = {
            entity: Membership(
                _read_only_copy(np.asarray(membership.group_index)),
                _read_only_copy(np.asarray(membership.roles, dtype=object)),
            )
            for entity, membership in memberships.items()
        }
        self.parameter_tree_digest = parameter_tree_digest
        self.enum_members: Dict[str, Tuple[str, ...]] = names
        self.input_keys: FrozenSet[DependencyKey] = frozenset(input_keys)
        self.source_run_id = source_run_id
        self.policyengine_core_version = (
            _core_version()
            if policyengine_core_version is None
            else policyengine_core_version
        )

    def __setstate__(self, state: dict) -> None:
        # Unpickled and deep-copied arrays come back writable.
        self.__dict__.update(state)
        for array in self._all_arrays():
            array.flags.writeable = False

    def _all_arrays(self) -> Iterator[np.ndarray]:
        yield from self.arrays.values()
        yield from self.entity_ids.values()
        for membership in self.memberships.values():
            yield membership.group_index
            yield membership.roles

    def save(self, path: Union[str, os.PathLike]) -> None:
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
                    self._write_datasets(file), sort_keys=True
                )
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def _write_datasets(self, file: h5py.File) -> dict:
        chunks: Dict[str, List[np.ndarray]] = {}
        sizes: Dict[str, int] = {}
        entries = []
        for key, array in sorted(
            self.arrays.items(), key=lambda item: _key_order(item[0])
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
                }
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
                {"key": entity, **_write_whole(file, f"entity_ids/{entity}", ids)}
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
                        file, f"memberships/{entity}/roles", membership.roles
                    ),
                }
            )
        record_bytes = gzip.compress(
            json.dumps(self.record.to_json(), separators=(",", ":")).encode("utf-8")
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
    def load(cls, path: Union[str, os.PathLike]) -> "Seeds":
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
                    stored[offset : offset + entry["length"]], label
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
            json.loads(gzip.decompress(record_bytes).decode("utf-8"))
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


def _storage_form(array: np.ndarray) -> Tuple[np.ndarray, str]:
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


def _read_dataset(file: h5py.File, name: str, label: str) -> Tuple[np.ndarray, str]:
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


def _read_manifest(file: h5py.File, path) -> dict:
    raw_manifest = file.attrs.get(MANIFEST_ATTRIBUTE)
    if raw_manifest is None:
        raise ValueError(
            f"{path} has no '{MANIFEST_ATTRIBUTE}' attribute, so it is not a file "
            f"of the format '{FORMAT_NAME}'."
        )
    manifest = json.loads(raw_manifest)
    if manifest.get("format") != FORMAT_NAME:
        raise ValueError(
            f"{path} is a file of the format {manifest.get('format')!r}, "
            f"not '{FORMAT_NAME}'."
        )
    version = manifest.get("format_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or not 1 <= version <= FORMAT_VERSION
    ):
        raise ValueError(
            f"{path} has format version {version!r}; this policyengine-core reads "
            f"versions 1 to {FORMAT_VERSION}."
        )
    return manifest


# Recording and export.


class _NonWritableStores:
    """The simulations whose holders store non-writable arrays while
    :func:`record_for_seeds` runs.

    Each one's storages are flagged read-only (see
    ``InMemoryStorage.make_read_only``) without copying the arrays a branch
    still shares with its parent: the parent's are non-writable too, so
    nothing can write into them in place. The flag is cleared at the end;
    the arrays held meanwhile stay non-writable. The simulations are held by
    weak references, so a branch a formula removes is freed as it would be
    without recording.
    """

    def __init__(self):
        self._simulations: List[weakref.ref] = []

    def add(self, simulation: "Simulation") -> None:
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


def _store_non_writable(holder: "Holder") -> None:
    """Mark what ``holder`` stores from here on non-writable, and what it
    holds now, except arrays its storage still shares (see above)."""
    for storage in (holder._memory_storage, holder._disk_storage):
        if storage is None or storage.read_only:
            continue
        storage.read_only = True
        shared = getattr(storage, "_shared", ())
        for storage_key, array in getattr(storage, "_arrays", {}).items():
            if storage_key not in shared:
                make_non_writable(array)


def _simulation_tree(
    simulation: "Simulation",
) -> Iterator[Tuple["Simulation", Tuple[str, ...]]]:
    """``simulation`` and its registered branches, recursively, with each
    one's branch path."""
    seen = set()
    stack = [(simulation, (simulation.branch_name,))]
    while stack:
        current, branch_path = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current, branch_path
        for name, branch in list(current.branches.items()):
            stack.append((branch, branch_path + (name,)))


@contextlib.contextmanager
def record_for_seeds(simulation: "Simulation"):
    """Record what each value read, for :func:`export_seeds`::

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


def export_seeds(
    simulation: "Simulation",
    record: DependencyRecord,
    source_run_id: Optional[str] = None,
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
        raise ValueError(
            "This simulation compares with current law; seeds come from a run "
            "without a reform."
        )
    if getattr(simulation, "parent_branch", None) is not None:
        raise ValueError(
            "This simulation is a branch; export seeds from the simulation it was "
            "branched from."
        )
    arrays = {}
    input_keys = set()
    enum_members: Dict[str, Tuple[str, ...]] = {}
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
                        branch_path, variable.name, PeriodKey.from_period(period)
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
            simulation.tax_benefit_system.parameters
        ),
        enum_members=enum_members,
        input_keys=input_keys,
        source_run_id=source_run_id,
    )


def _membership_of(population) -> Membership:
    return Membership(
        np.asarray(population.members_entity_id),
        np.array([role.key for role in population.members_role], dtype=object),
    )


# Attaching.


def _check_memberships(simulation: "Simulation", seeds: Seeds) -> None:
    from policyengine_core.errors import SeedsMismatchError

    for entity_key, population in simulation.populations.items():
        if population.entity.is_person:
            continue
        saved = seeds.memberships.get(entity_key)
        if saved is None:
            raise SeedsMismatchError(
                f'The seeds have no membership for the entity "{entity_key}", which '
                "this simulation has.",
                entity=entity_key,
            )
        membership = _membership_of(population)
        if not (
            membership.group_index.shape == saved.group_index.shape
            and np.array_equal(membership.group_index, saved.group_index)
        ):
            raise SeedsMismatchError(
                "The seeds were calculated for another population: the members of "
                f'each "{entity_key}" differ.',
                entity=entity_key,
            )
        if list(membership.roles) != list(_comparable_ids(saved.roles)):
            raise SeedsMismatchError(
                "The seeds were calculated for another population: the roles of "
                f'the members of each "{entity_key}" differ.',
                entity=entity_key,
            )


def attach(simulation: "Simulation", seeds: Seeds) -> SeedingOutcome:
    """See ``Simulation.attach_seeds``."""
    from policyengine_core.errors import SeedsMismatchError

    check_population(
        simulation, seeds, error_class=SeedsMismatchError, described_as="seeds"
    )
    _check_memberships(simulation, seeds)
    digest = parameter_tree_digest(simulation._current_law_system().parameters)
    if digest != seeds.parameter_tree_digest:
        raise SeedsMismatchError(
            "The seeds were calculated with other parameters than this "
            "simulation's current law: the parameter tree digests differ."
        )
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
            and np.array_equal(np.signbit(first), np.signbit(second))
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
    """A system's parameter tree as ``Simulation.make_read_only`` records it:
    the top node's ``children`` mapping (the same while the system has the
    same tree), and the change count of each node that counts the tree's
    changes."""

    system: "TaxBenefitSystem"
    children: Optional[Mapping[str, object]]
    change_counts: Tuple[Tuple[object, int], ...]

    @classmethod
    def of(cls, system: "TaxBenefitSystem") -> "_ParameterState":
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

    def same_tree(self, other: "_ParameterState") -> bool:
        """Whether ``other`` reads the same parameter values: its top node
        has the same ``children`` mapping, and its changes are counted by the
        same nodes, with the same counts. A shallow copy of a system shares
        its tree, and a shallow copy of the tree's top node shares its
        children and counting nodes."""
        return (
            self.children is not None
            and other.children is self.children
            and len(other.change_counts) == len(self.change_counts)
            and all(
                counting_node is other_counting_node and change_count == other_count
                for (counting_node, change_count), (
                    other_counting_node,
                    other_count,
                ) in zip(self.change_counts, other.change_counts)
            )
        )


def _within(branch_path: Tuple[str, ...], outer_path: Tuple[str, ...]) -> bool:
    """Whether ``branch_path`` is ``outer_path`` or a branch made from it."""
    return branch_path[: len(outer_path)] == outer_path


def _setters_of_own_input(
    record: DependencyRecord, input_key: DependencyKey
) -> Tuple[DependencyKey, ...]:
    """The key of the formula that set ``input_key`` on its own simulation.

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


def _keys_with_seen_side_effects(record: DependencyRecord) -> FrozenSet[DependencyKey]:
    """The keys whose formulas must run because another formula may see
    what they did besides storing their value, and every key that read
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
    setters_by_path: Dict[Tuple[str, ...], Set[DependencyKey]] = {}
    for key, key_record in record.keys.items():
        for input_key in key_record.branch_inputs:
            branch_input_keys.add(input_key)
            setters_by_path.setdefault(input_key.branch_path, set()).add(key)
    for branch_path, change in record.system_changes.items():
        setters_by_path.setdefault(branch_path, set()).update(change.changed_by)
    starts: Set[DependencyKey] = set()
    for key, key_record in record.keys.items():
        if key_record.is_input and key_record.reads and key not in branch_input_keys:
            starts.update(_setters_of_own_input(record, key))
    readers_from_outside: Dict[Tuple[str, ...], Set[DependencyKey]] = {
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
                    key.branch_path, read_path[:length]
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
    found: Set[DependencyKey] = set()
    stack = list(starts)
    while stack:
        key = stack.pop()
        if key not in found:
            found.add(key)
            stack.extend(dependents.get(key, ()))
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
    """

    def __init__(
        self,
        simulation: "Simulation",
        seeds: Seeds,
        classification: "KeyClassification",
    ):
        from policyengine_core.errors import SeedsMismatchError

        self.seeds = seeds
        self.record = seeds.record
        with_side_effects = _keys_with_seen_side_effects(seeds.record)
        self.seedable: FrozenSet[DependencyKey] = frozenset(
            key
            for key in classification.reusable
            if key in seeds.arrays
            and key not in seeds.input_keys
            and key not in with_side_effects
        )
        self.conditional: Dict[DependencyKey, FrozenSet[DependencyKey]] = {
            key: frozenset(flagged)
            for key, flagged in classification.conditional.items()
            if key in self.seedable
        }
        self.variables: FrozenSet[str] = frozenset(
            key.variable for key in self.seedable
        )
        self.system = simulation.tax_benefit_system
        self.stopped = False
        self._parameter_states = (
            _ParameterState.of(self.system),
            _ParameterState.of(simulation._current_law_system()),
        )
        self.flagged_outcomes: Dict[DependencyKey, bool] = {}
        self.comparing: Set[DependencyKey] = set()
        self.creations: Dict[Tuple[str, ...], int] = {}
        self._recorded = weakref.WeakKeyDictionary()
        self._counted_as_requested = weakref.WeakKeyDictionary()
        # Each Enum variable's saved positions mapped to its Enum class here,
        # by member name (``None`` when the positions are the same).
        self.enum_lookups: Dict[str, Optional[np.ndarray]] = {}
        variables = simulation.tax_benefit_system.variables
        for variable_name in {key.variable for key in self.seedable}:
            variable = variables.get(variable_name)
            saved_members = seeds.enum_members.get(variable_name)
            if variable is None:
                continue
            is_enum = variable.value_type == Enum
            if is_enum != (saved_members is not None):
                raise SeedsMismatchError(
                    f'"{variable_name}" is {"an" if is_enum else "not an"} Enum '
                    f"variable here, but its saved value is "
                    f"{'not an' if is_enum else 'an'} Enum value.",
                    variable=variable_name,
                )
            if is_enum:
                self.enum_lookups[variable_name] = _enum_lookup(
                    variable_name, saved_members, variable.possible_values
                )
        for key in self.seedable:
            variable = variables.get(key.variable)
            if variable is None:
                continue
            array = seeds.arrays[key]
            count = simulation.populations[variable.entity.key].count
            if len(array) != count:
                raise SeedsMismatchError(
                    f'The saved value of "{key.variable}" for {key.period.unit} '
                    f"{key.period.start} has {len(array)} elements, but its entity "
                    f'"{variable.entity.key}" has {count} here.',
                    variable=key.variable,
                )
            lookup = self.enum_lookups.get(key.variable)
            if (
                lookup is not None
                and array.size
                and (array.min() < 0 or array.max() >= len(lookup))
            ):
                raise SeedsMismatchError(
                    f'The saved values of "{key.variable}" hold Enum positions from '
                    f"{int(array.min())} to {int(array.max())}, outside the "
                    f"{len(lookup)} member names saved with them.",
                    variable=key.variable,
                )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # Store histories are not kept with their simulation's seeds: a
        # copy records again what it stores.
        state["_recorded"] = None
        state["_counted_as_requested"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._recorded = weakref.WeakKeyDictionary()
        self._counted_as_requested = weakref.WeakKeyDictionary()

    def stop(self, reason: str) -> None:
        """Store no more seeds in the seeded run (the simulation they were
        attached to and every branch of it), and log why."""
        if not self.stopped:
            self.stopped = True
            _log_stop(self.seeds, reason)

    def uses_seeded_system(self, simulation: "Simulation") -> bool:
        """Whether ``simulation`` calculates with the tax-benefit system the
        seeds were attached with: that system (a branch core makes without
        ``clone_system`` shares it), or a copy holding the same ``variables``
        mapping and a parameter tree with the same values as when the seeds
        were attached (see :meth:`_ParameterState.same_tree`). A country
        package's ``clone`` may give each branch a shallow copy of the system
        (policyengine-us's does), with a shallow copy of the tree's top node
        for a traced simulation. A copy with a tree or a variables mapping of
        its own may calculate other values, and stores no seeds."""
        system = simulation.tax_benefit_system
        if system is self.system:
            return True
        if getattr(system, "variables", None) is not self.system.variables:
            return False
        return self._parameter_states[0].same_tree(_ParameterState.of(system))

    def branch_created(
        self, parent: "Simulation", branch: "Simulation", name: str
    ) -> None:
        """Give a branch ``get_branch`` just made the seeds, and count its path."""
        parent_path = parent.__dict__.get("_seed_branch_path")
        if parent_path is None:
            return
        branch_path = parent_path + (name,)
        self.creations[branch_path] = self.creations.get(branch_path, 0) + 1
        branch.__dict__["_seed_source"] = self
        branch.__dict__["_seed_branch_path"] = branch_path

    def look_up(
        self,
        simulation: "Simulation",
        holder: "Holder",
        variable_name: str,
        period: Period,
        input_state,
    ):
        """Store and return the saved array for ``variable_name`` at
        ``period`` in ``simulation``, or return ``None`` to calculate it."""
        if self.stopped or variable_name not in self.variables:
            return None
        if not self.uses_seeded_system(simulation):
            # A branch made with ``clone_system``, or one whose system was
            # replaced: its parameters may differ from the seeded run's.
            return None
        if any(state.changed() for state in self._parameter_states):
            self.stop(
                "a parameter, or a parameter tree, changed after the seeds were "
                "attached"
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
        if key not in self.seedable:
            return None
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
        array = simulation._cache_result(holder, array, period, input_state)
        if hasattr(simulation, "_fast_cache") and simulation._may_keep(input_state):
            simulation._fast_cache[(variable_name, period)] = array
        return array

    def _prepared(self, key: DependencyKey, variable) -> np.ndarray:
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
        self, simulation: "Simulation", flagged_key: DependencyKey
    ) -> bool:
        """Whether ``flagged_key``, calculated at its branch path and period,
        equals its saved array. ``False`` while its own comparison runs (a
        value looked up meanwhile is calculated by its formula), and when the
        branch path does not exist (yet) in the seeded run."""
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

    def _record_dependencies(
        self, history: StoreHistory, key: DependencyKey, sequence_number: int
    ) -> None:
        """Write into ``history`` what the value of ``key`` read, directly or
        not, as stored at ``sequence_number``: so an input a branch sets
        later for any of them drops the value (see ``Simulation.set_input``).
        Keys whose dependencies ``history`` already records are skipped,
        until a drop empties its records."""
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
                    read.variable, read.period.to_period(), sequence_number
                )
                stack.append(read)

    def _count_reads_as_requested(
        self, simulation: "Simulation", key: DependencyKey
    ) -> None:
        """Count each variable the value of ``key`` read, directly or not, on
        ``simulation``'s own branch path as requested in ``simulation``, as
        calculating the value would have (``requires_computation_after``
        checks them; a full run counts a read on another branch as requested
        on that branch). Keys already walked for ``simulation`` are
        skipped."""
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


def _enum_lookup(variable_name: str, saved_members, enum_class) -> Optional[np.ndarray]:
    from policyengine_core.errors import SeedsMismatchError

    positions = {item.name: item.index for item in enum_class}
    missing = [name for name in saved_members if name not in positions]
    if missing:
        raise SeedsMismatchError(
            f'The saved values of "{variable_name}" name Enum members {missing} '
            "that its Enum class here does not have.",
            variable=variable_name,
        )
    lookup = np.array(
        [positions[name] for name in saved_members], dtype=ENUM_ARRAY_DTYPE
    )
    if np.array_equal(lookup, np.arange(len(lookup))):
        return None
    return lookup


def _simulation_at(simulation: "Simulation", branch_path: Tuple[str, ...]):
    """The simulation at ``branch_path`` in ``simulation``'s seeded run."""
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
