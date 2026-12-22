import json
import os
import shutil
import tempfile
import warnings
import weakref
from typing import Dict, List, Optional, Set, Tuple

import numpy
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.storage_directory import (
    directory_containing,
    path_key,
)
from policyengine_core.data_storage.storage_keys import check_storable
from policyengine_core.data_storage.store_history import (
    _period_from_storage_key,
    advance_sequence_past,
    next_sequence_number,
)
from policyengine_core.enums import EnumArray
from policyengine_core.periods import Period

# Subdirectory of a storage directory for the files ``put`` writes when a
# key's usual file is shared with a clone (see ``OnDiskStorage._path_to_write``).
# ``restore`` reads only the files directly in the directory, so it never
# reads these.
REPLACEMENTS_DIR = "replaced"

_OBJECT_JSON = numpy.dtype([("policyengine_object_json", "u1")])

# The storage that removes each storage directory when collected (the last
# one made without ``preserve_storage_dir`` or set to remove it), by
# ``path_key``, among those alive in this process: what a copy of a storage
# keeps alive (see ``__setstate__``).
_DIRECTORY_OWNERS: "weakref.WeakValueDictionary[str, OnDiskStorage]" = (
    weakref.WeakValueDictionary()
)

# How many processes this one has forked. A forked process may read any file
# a storage wrote before the fork, so from then on the storage writes over
# none of them (see ``_epoch``).
_forks = 0


def _count_fork() -> None:
    global _forks
    _forks += 1


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_parent=_count_fork)


def _epoch() -> tuple:
    """Changes in a process when it forks, and differs in the forked one."""
    return os.getpid(), _forks


def _split_key(key: str) -> tuple:
    """Split a ``f"{branch_name}_{period}"`` file key into its two parts.

    Branch names often contain ``_`` (policyengine-us uses ``no_salt`` and
    ``mtr_for_adult_1``) but a period's string form never does, so the key
    splits on its last ``_``.
    """
    branch_name, period = key.rsplit("_", 1)
    return branch_name, period


def _is_key(key: str) -> bool:
    """Whether ``key`` ends with a canonical period after the branch separator.

    Legacy branch names and eternal-storage files retain their restore
    behavior; this check only validates the period's spelling.
    """
    _, separator, period = key.rpartition("_")
    if not separator:
        return False
    try:
        return str(periods.period(period)) == period
    except ValueError:
        return False


def _is_within(key: str, branch_name: str, period: Period) -> bool:
    """Whether file key ``key`` stores a value of ``branch_name`` for a
    period that ``period`` contains.
    """
    key_branch_name, key_period = _split_key(key)
    return key_branch_name == branch_name and period.contains(
        periods.period(key_period)
    )


def encode_array(value: ArrayLike, context: str) -> numpy.ndarray:
    """Return the array to save for ``value``.

    An object array becomes JSON bytes in a named field, by which
    ``load_array`` recognizes them. So does NumPy's variable-width text, which
    a file can't hold either. Any other array is returned unchanged. Raises
    ``TypeError`` for a masked array and for an object JSON can't hold.
    """
    if isinstance(value, numpy.ma.MaskedArray):
        # A file has no place for the mask, so hidden values would come back.
        message = f"Cannot store {context}: it is a masked array"
        raise TypeError(message)
    array = numpy.asarray(value)
    if not array.dtype.hasobject:
        return array
    if array.dtype != object:
        if array.dtype.kind != "T":
            message = f"Cannot store {context} with unsupported {array.dtype}"
            raise TypeError(message)
        array = array.astype(object)
    items: list[object] = []
    for item in array.flat:
        if item is None or type(item) in (str, bool, int, float):
            items.append(item)
        elif isinstance(item, numpy.generic) and item.dtype.char == "g":
            items.append({"longdouble": str(item)})
        elif isinstance(item, numpy.str_):
            # NumPy's own conversions drop trailing NUL characters.
            items.append(str.__str__(item))
        elif isinstance(item, numpy.generic) and item.dtype.kind in "biuf":
            items.append(item.item())
        else:
            message = f"Cannot store {context} with unsupported {type(item).__name__}"
            raise TypeError(message)
    data = json.dumps((array.shape, items)).encode("ascii")
    return numpy.frombuffer(data, dtype=_OBJECT_JSON)


def load_array(path: str) -> numpy.ndarray:
    """Restore an encoded object array or read a regular NumPy file."""
    array = numpy.load(path, allow_pickle=False)
    if array.dtype != _OBJECT_JSON:
        return array
    shape, items = json.loads(
        array.tobytes(), object_hook=lambda x: numpy.longdouble(x["longdouble"])
    )
    return numpy.array(items, dtype=object).reshape(shape)


def _can_hold_enum_codes(array: numpy.ndarray) -> bool:
    """Whether ``array`` holds integers. An enum's codes are always integers."""
    return array.dtype.kind in "iu"


class OnDiskStorage:
    """Low-level class responsible for storing and retrieving calculated vectors on disk

    Compound periods contain colons, which Windows forbids in filenames.
    Their physical filenames use semicolons in the period suffix instead;
    logical storage keys keep the original period strings. ``restore`` reads
    both these portable filenames and legacy filenames containing colons.
    """

    # Defaults for ``__del__``, which also runs on an instance whose
    # ``__init__`` did not: such an instance removes nothing.
    _preserve_storage_dir = True
    _creator_pid = None
    # The simulation's temporary directory this storage's directory is in, if
    # any, kept alive while this storage (or a clone or copy of it) reads
    # files in it (see ``TemporaryStorageDirectory``).
    _parent_directory = None
    # Whether this storage writes only new files (see ``_path_to_write``).
    _detached = False
    _own_epoch = None
    # Whether ``get`` returns, and ``put`` leaves, only non-writable arrays:
    # set by ``make_read_only`` for a read-only simulation's holders (see
    # ``Simulation.make_read_only``). A clone is not read-only.
    read_only = False

    def __init__(
        self,
        storage_dir: str,
        is_eternal: bool = False,
        preserve_storage_dir: bool = False,
    ):
        self._start(storage_dir, is_eternal, directory_containing(storage_dir))
        if preserve_storage_dir:
            # Made to read a directory a live storage removes: it keeps that
            # storage alive while it reads the files, as a clone does.
            owner = _DIRECTORY_OWNERS.get(path_key(storage_dir))
            if owner is not None:
                self._storage_dir_owner = owner
        self.preserve_storage_dir = preserve_storage_dir

    def _start(self, storage_dir: str, is_eternal: bool, parent_directory) -> None:
        self._files = {}
        self._enums = {}
        # File keys stored with ``put(..., derived=True)``; see
        # ``InMemoryStorage``.
        self._derived = set()
        # When each file key was stored; see ``InMemoryStorage``.
        self._sequence_numbers: dict[str, int] = {}
        # For each key, the file this storage last wrote for it, while it has
        # not shared that file since: the only files of its family ``put``
        # writes over (see ``_path_to_write``). Kept when the key is deleted,
        # so that writing it again reuses the file. Only valid in the epoch
        # (``_epoch``) it was recorded in.
        self._own_paths = {}
        self._own_epoch = _epoch()
        # Paths of every file this storage, the storage it was cloned from or
        # any other clone of either wrote or stored when cloned: one set,
        # shared by all of them.
        self._family_files = set()
        # Paths ``restore`` read back, by this storage or any clone in its
        # family: one set, shared like ``_family_files``. They join the
        # family once something else may read them (see ``restore``): those
        # this storage reads, when it is cloned or copied; all of them, once
        # this process forks (see ``_catch_up_after_fork``).
        self._restored_paths = set()
        self.is_eternal = is_eternal
        self.storage_dir = storage_dir
        self._creator_pid = os.getpid()
        self._parent_directory = parent_directory

    @property
    def preserve_storage_dir(self) -> bool:
        """Whether this storage leaves its directory when it is collected.

        A storage made with ``False`` removes its directory when collected,
        in the process that made it. One made with ``True``, or set to
        ``True`` later, preserves the directory: neither it nor the removal of
        a simulation's temporary directory containing it removes it (see
        ``TemporaryStorageDirectory``). Two kinds of storage read another
        storage's directory instead, and preserve nothing: a clone or a copied
        storage, for which this is ``True``; and a storage made with ``True``
        for a directory that a live storage made with ``False`` removes. Each
        keeps that storage alive, so the files last while it reads them.
        """
        return self._preserve_storage_dir

    @preserve_storage_dir.setter
    def preserve_storage_dir(self, preserve: bool) -> None:
        self._preserve_storage_dir = preserve
        key = path_key(self.storage_dir)
        directory = self._parent_directory
        if not preserve:
            _DIRECTORY_OWNERS[key] = self
            if directory is not None:
                directory.release(key)
            return
        owner = _DIRECTORY_OWNERS.get(key)
        if directory is not None and (owner is None or owner.preserve_storage_dir):
            directory.keep(key)

    def _writes_only_new_files(self) -> bool:
        """Whether storages this one cannot know of write in its directory:
        it is copied (``__setstate__``), cloned from a copy, or in a process
        forked from the one that made it. So ``put`` writes only new files of
        its own (see ``_path_to_write``).
        """
        return self._detached or self._creator_pid != os.getpid()

    def _catch_up_after_fork(self) -> None:
        """If this process forked since this storage last wrote, was cloned
        or was copied, the forked process may read any file this storage, or
        any clone in its family, wrote or read back before:
        those it wrote are in the family, and those it read back join it (all
        it ever read back, not only those it reads now, since the forked
        process may still read one this storage has since dropped). Called
        before every write, and before a clone or copy shares the family, so
        a clone made after the fork writes over none of them either.
        """
        epoch = _epoch()
        if self._own_epoch != epoch:
            self._family_files.update(self._restored_paths, self._files.values())
            self._own_paths = {}
            self._own_epoch = epoch

    def __getstate__(self) -> dict:
        # Whatever this state is read into reads the same files, so from now
        # on this storage writes over none of them, as after ``clone``:
        # those ``restore`` read back included.
        self._catch_up_after_fork()
        self._family_files.update(self._files.values())
        self._own_paths = {}
        return self.__dict__.copy()

    def __setstate__(self, state: dict) -> None:
        # Containers of its own: ``copy.copy`` passes the source's.
        state["_files"] = dict(state.get("_files", {}))
        state["_enums"] = dict(state.get("_enums", {}))
        # A storage pickled before derived marks existed has none: its values
        # count as inputs.
        state["_derived"] = set(state.get("_derived", ()))
        # Nor did it record the files of its family.
        state["_family_files"] = set(
            state.get("_family_files", state["_files"].values())
        )
        # The flag was a plain attribute.
        state.pop("preserve_storage_dir", None)
        # A copy reads the files of the storage it was copied from, so it
        # never removes their directory, which that storage, its clones or
        # another copy may still read; it keeps alive instead the storage in
        # this process that removes it, as a clone does, and the directory
        # containing it. Elsewhere (another process) nothing here removes the
        # directory. Other storages may write in it without knowing of this
        # one, so it writes only new files.
        state["_preserve_storage_dir"] = True
        state["_detached"] = True
        state["_own_paths"] = {}
        state["_own_epoch"] = _epoch()
        state["_restored_paths"] = set()
        owner = _DIRECTORY_OWNERS.get(path_key(state["storage_dir"]))
        if owner is not None:
            state["_storage_dir_owner"] = owner
        if state.get("_parent_directory") is None:
            state["_parent_directory"] = directory_containing(state["storage_dir"])
        # Nor numbers: pickled before stores were numbered. Copies have their
        # own numbers, like their file index: replacing or dropping a key
        # through one must not change when the other's value was stored.
        state["_sequence_numbers"] = dict(state.get("_sequence_numbers", {}))
        self.__dict__.update(state)
        # Numbers from the process that pickled this storage must stay below
        # those of stores made after unpickling it.
        if self._sequence_numbers:
            advance_sequence_past(max(self._sequence_numbers.values()))

    def clone(self) -> "OnDiskStorage":
        """Create a private metadata view over this storage directory.

        The file and enum mappings are copied so deleting or rewiring entries
        through the clone does not mutate the source storage. The underlying
        ``.npy`` files are shared, so neither storage writes over them: a later
        ``put`` of one of their keys, through either storage, writes a new
        file (see ``_path_to_write``). Clones retain the original cleanup owner
        so the shared directory stays alive, but never own cleanup themselves,
        nor preserve the directory (see ``preserve_storage_dir``).
        """
        self._catch_up_after_fork()
        clone = OnDiskStorage.__new__(OnDiskStorage)
        clone._start(self.storage_dir, self.is_eternal, self._parent_directory)
        clone._preserve_storage_dir = True
        clone._detached = self._writes_only_new_files()
        clone._files = self._files.copy()
        clone._enums = self._enums.copy()
        clone._derived = set(self._derived)
        clone._sequence_numbers = dict(self._sequence_numbers)
        # One set of read-back paths for the family, so a clone made before
        # ``restore`` still writes over none of them after a fork.
        clone._restored_paths = self._restored_paths
        clone._storage_dir_owner = getattr(self, "_storage_dir_owner", self)
        # Both storages now read every file stored so far, including any this
        # family did not write (read back by ``restore``, say).
        self._family_files.update(self._files.values())
        clone._family_files = self._family_files
        self._own_paths = {}
        return clone

    def make_read_only(self) -> None:
        """Make ``get`` return non-writable arrays from here on, and ``put``
        mark the arrays it stores non-writable.

        Each ``get`` reads its file into a new array, so writing into one in
        place never changed the stored value; the flag makes that write raise
        all the same, as it does for a read-only ``InMemoryStorage``. The
        files themselves are left as they are.
        """
        self.read_only = True

    def _decode_file(self, file: str) -> ArrayLike:
        array = load_array(file)
        enum = self._enums.get(file)
        # Another storage may have written something else over the enum.
        if enum is None or not _can_hold_enum_codes(array):
            return array
        codes = array.view(EnumArray)
        codes.possible_values = enum
        return codes

    def get(self, period: Period, branch_name: str = "default") -> ArrayLike:
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)

        values = self._files.get(f"{branch_name}_{period}")
        if values is None:
            return None
        array = self._decode_file(values)
        if self.read_only:
            make_non_writable(array)
        return array

    def has(self, period: Period, branch_name: str = "default") -> bool:
        """Whether a value is stored for ``period`` under ``branch_name``.

        Unlike ``get``, this reads no file.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        return f"{branch_name}_{periods.period(period)}" in self._files

    def is_derived(self, period: Period, branch_name: str = "default") -> bool:
        """Whether the value stored for ``period`` under ``branch_name`` was
        stored with ``derived=True``; ``False`` if none is stored.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        key = f"{branch_name}_{periods.period(period)}"
        return key in self._derived and key in self._files

    def put(
        self,
        value: ArrayLike,
        period: Period,
        branch_name: str = "default",
        derived: bool = False,
        sequence_number: int | None = None,
    ) -> None:
        """Store ``value`` for ``period`` on ``branch_name``.

        ``derived`` and ``sequence_number`` are as in
        :meth:`InMemoryStorage.put`. In a read-only storage ``value`` is
        marked non-writable, as there.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)
        # The key must split back into this branch name and period (see
        # ``get_known_branch_periods`` and ``delete``): reject what
        # ``InMemoryStorage.put`` rejects. A month anchored mid-month, say,
        # would be stored under the key of the calendar month.
        check_storable(branch_name, period)
        array = encode_array(value, str(period))
        if self.read_only:
            make_non_writable(value)

        filename = f"{branch_name}_{period}"
        path = self._path_to_write(filename)
        # An enum's ``astype(str)`` is still an ``EnumArray``, but holds text.
        if isinstance(value, EnumArray) and _can_hold_enum_codes(array):
            self._enums[path] = value.possible_values
        else:
            self._enums.pop(path, None)
        numpy.save(path, array, allow_pickle=False)
        self._files[filename] = path
        self._own_paths[filename] = path
        self._family_files.add(path)
        if derived:
            self._derived.add(filename)
        else:
            self._derived.discard(filename)
        self._sequence_numbers[filename] = (
            next_sequence_number() if sequence_number is None else sequence_number
        )

    def drop_computed(self, *, since: int | None = None) -> int:
        """Forget stored values that are not inputs, and return how many.

        As :meth:`InMemoryStorage.drop_computed`. The files stay on disk
        (clones may still read them) until the storage directory is removed;
        writing a dropped key again reuses this storage's own file for it,
        as after ``delete``.
        """
        numbers = self._sequence_numbers
        dropped = [
            key
            for key in self._files
            if key in self._derived
            and (since is None or numbers.get(key, since) >= since)
        ]
        for key in dropped:
            del self._files[key]
            numbers.pop(key, None)
        self._derived.difference_update(dropped)
        return len(dropped)

    def inputs_since(self, since: int | None = None) -> list[tuple[Period, int]]:
        """As :meth:`InMemoryStorage.inputs_since`."""
        numbers = self._sequence_numbers
        # Period strings contain no "_"; branch names may.
        return [
            (_period_from_storage_key(key.rsplit("_", 1)[1]), numbers[key])
            for key in self._files
            if key not in self._derived
            and key in numbers
            and (since is None or numbers[key] >= since)
        ]

    def mark_derived_except(self, keys: set[str]) -> None:
        """As :meth:`InMemoryStorage.mark_derived_except`."""
        self._derived.update(key for key in self._files if key not in keys)

    def has_unnumbered_values(self) -> bool:
        """As :meth:`InMemoryStorage.has_unnumbered_values`."""
        return any(key not in self._sequence_numbers for key in self._files)

    def _forget_dropped_keys(self) -> None:
        """Forget the derived marks and numbers of keys ``_files`` no longer has."""
        self._derived.intersection_update(self._files)
        numbers = self._sequence_numbers
        if not numbers.keys() <= self._files.keys():
            self._sequence_numbers = {
                key: number for key, number in numbers.items() if key in self._files
            }

    def _path_to_write(self, filename: str) -> str:
        """The path ``put`` writes the value for key ``filename`` to.

        Storages cloned from one another share a directory and the files
        stored before cloning, and each can store the same key afterwards,
        which names the same path. Writing over a file another of them reads
        would change that storage's value. So ``put`` writes over one of
        their files only if this storage wrote it and has not shared it since;
        otherwise the value goes to a new file of its own, in
        ``REPLACEMENTS_DIR``. A file only storages outside this family wrote
        is written over, as before.

        A copied storage, or one in a process forked from the one that made
        it, shares the directory with storages it cannot know of: it writes
        every value it has not written itself in this process to a new file.
        And after this process forks, the forked process may read any file
        this storage wrote or read back (``restore``) before, so this storage
        writes over none of them.
        """
        self._catch_up_after_fork()
        own = self._own_paths.get(filename)
        if own is not None:
            return own
        # A period string can contain colons, which Windows forbids in
        # filenames. Period strings never contain semicolons or underscores,
        # so translating only the final suffix is reversible and leaves
        # branch names untouched.
        branch, separator, period_string = filename.rpartition("_")
        portable_filename = f"{branch}{separator}{period_string.replace(':', ';')}"
        path = os.path.join(self.storage_dir, portable_filename) + ".npy"
        if path not in self._family_files and not self._writes_only_new_files():
            return path
        directory = os.path.join(self.storage_dir, REPLACEMENTS_DIR)
        os.makedirs(directory, exist_ok=True)
        descriptor, path = tempfile.mkstemp(
            prefix=f"{portable_filename}.", suffix=".npy", dir=directory
        )
        os.close(descriptor)
        return path

    def delete(self, period: Period = None, branch_name: str = "default") -> None:
        if period is None:
            # Only wipe files belonging to the requested branch (previously
            # this wiped every branch regardless of ``branch_name`` — same
            # class of bug as C2 in InMemoryStorage). Compare the parsed
            # branch name, not a prefix: deleting ``pre_tcja`` must not
            # also wipe ``pre_tcja_ctc``.
            self._files = {
                period_item: value
                for period_item, value in self._files.items()
                if _split_key(period_item)[0] != branch_name
            }
            self._forget_dropped_keys()
            return

        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)

        # Delete every period of the branch that ``period`` contains, as
        # ``InMemoryStorage.delete`` does and ``Holder.delete_arrays``
        # documents: deleting ``2025`` also deletes ``2025-01``. Previously
        # only the file keyed exactly ``period`` was deleted.
        if period is not None:
            self._files = {
                period_item: value
                for period_item, value in self._files.items()
                if not _is_within(period_item, branch_name, period)
            }
            self._forget_dropped_keys()

    def get_known_periods(self) -> list:
        return [period for _, period in self.get_known_branch_periods()]

    def get_known_branch_periods(self) -> list:
        return [
            (branch_name, periods.period(period))
            for branch_name, period in map(_split_key, self._files.keys())
        ]

    def restore(self) -> None:
        """Read back the values stored in this storage's directory: for each
        key, the file named for it (not those in ``REPLACEMENTS_DIR``).

        A ``.npy`` file whose name lacks a branch separator and a canonical
        period string is left out, with a warning.

        This storage writes over portable files, as over those it wrote, until
        it is cloned or copied, or this process forks: from then on it writes
        a new file instead, since the clone, copy or forked process reads
        them. A storage made separately for the directory, the one that wrote
        them say, still writes over them, as before. So may another storage
        in this one's family, when ``restore`` runs after it was cloned and
        this process has not forked since.

        The period suffix of new filenames uses semicolons for the colons
        in compound period strings. Legacy filenames containing colons are
        still accepted. If both versions of a key exist after updating a
        legacy value, the portable filename holds the current value and wins
        regardless of directory listing order. Readers still indexed to the
        legacy file keep its old value until they restore again. Branch names
        are unchanged.
        """
        self._files = files = {}
        # Files read back from a directory carry no derived marks or numbers.
        self._derived = set()
        not_keys = []
        self._sequence_numbers = {}
        # Restore self._files from content of storage_dir.
        for filename in os.listdir(self.storage_dir):
            if not filename.endswith(".npy"):
                continue
            path = os.path.join(self.storage_dir, filename)
            filename_core = filename.rsplit(".", 1)[0]
            branch, separator, period_string = filename_core.rpartition("_")
            key = filename_core
            if separator:
                key = f"{branch}{separator}{period_string.replace(';', ':')}"
            if not _is_key(key):
                # Reading it back would put a key in ``_files`` that names no
                # branch and period, which ``delete`` and
                # ``get_known_periods`` could not parse.
                not_keys.append(filename)
                continue
            # Updating a legacy value may leave its old colon filename
            # beside the portable file. Prefer the latter, independent of
            # directory listing order.
            if key not in files or key != filename_core:
                files[key] = path
        self._restored_paths.update(files.values())
        if not_keys:
            warnings.warn(
                f"Not restoring {', '.join(sorted(not_keys))} in "
                f"{self.storage_dir}: a stored value's file is named for a "
                "branch name, '_' and a period.",
                stacklevel=2,
            )

    def __del__(self, _rmtree=shutil.rmtree, _getpid=os.getpid) -> None:
        # (The defaults keep the two functions reachable while the
        # interpreter shuts down.) Only in the process that created this
        # storage: a process forked from it has a copy, and the directory is
        # still the creator's.
        if self._preserve_storage_dir or self._creator_pid != _getpid():
            return
        # Remove this storage's directory, with the files of its clones (each
        # keeps this storage alive). Not the directory containing it: that is
        # a simulation's, removed with the simulation (see
        # ``TemporaryStorageDirectory``), or one the caller chose.
        _rmtree(self.storage_dir, ignore_errors=True)
