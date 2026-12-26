"""The record of what each stored value was calculated from.

It is the record a dependency recorder makes (see
:meth:`Simulation.record_dependencies`).

A **key** (:class:`DependencyKey`) names one stored value: the branch path of
the simulation that stored it, the variable and the period storage keys the
value under. The **branch path** is the tuple of branch names from the
outermost simulation down to the one that stored the value, for example
``("default",)``, ``("default", "itemizing")`` or
``("default", "baseline", "itemizing")``: one branch name can be used at
several depths, so a name alone does not say which simulation stored a value.

For each key stored while the recorder ran, :class:`KeyRecord` lists what
the value was calculated from (the keys it read, the parameter paths it
read, and the variables whose known periods it listed) and the facts a
seeded reform run needs to decide whether it may reuse the value. The
record keeps keys, names and counts only, never arrays.

:meth:`DependencyRecord.save` writes the record as gzipped JSON with a format
version; :meth:`DependencyRecord.load` reads it back.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Tuple, Union

from policyengine_core import periods
from policyengine_core.simulations.current_law_values import PeriodKey

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from policyengine_core.periods import Period

FORMAT_VERSION = 1
"""The version of the record's JSON form. :meth:`DependencyRecord.from_json`
refuses any other."""

BranchPath = tuple[str, ...]

DERIVED = "derived"
"""A :class:`StoreMark` kind: the calculation noted that a value of
``variable`` was derived from its values at other periods (uprated or
carried over; ``StoreHistory.record_derived``)."""

UNKNOWN_SOURCES = "unknown_sources"
"""A :class:`StoreMark` kind: the calculation noted that values stored from
then on may have been calculated from anything, as a macro-cache read does
(``StoreHistory.record_unknown_sources``)."""

NO_VALUE = "no_value"
"""A :class:`StoreMark` kind: a store-history record was written for the key
but no value was kept for it (a result not kept, or a macro-cache value)."""

STORE_RECORD = "store_record"
"""A :class:`StoreMark` kind: the calculation wrote a store-history record
for ``key`` without storing a value there (a country package may, so that a
value is calculated again when an input appears there later;
``StoreHistory.record_store``)."""


CURRENT_LAW_PARAMETERS = "parameters.current_law"
"""A :class:`CurrentLawCallRecord` ``call``: a read of current law's parameters
that can give something else in a reform run."""


def _period_key(period: Period | PeriodKey | str) -> PeriodKey:
    if isinstance(period, PeriodKey):
        return period
    return PeriodKey.from_period(periods.period(period))


@dataclasses.dataclass(frozen=True)
class DependencyKey:
    """The key of one stored value: a branch path, a variable and a period.

    The branch path is that of the simulation that stored the value, and the
    period is the one storage keys it under.
    """

    branch_path: BranchPath
    variable: str
    period: PeriodKey

    @classmethod
    def of(
        cls,
        branch_path: BranchPath,
        variable: str,
        period: Period | PeriodKey | str,
    ) -> DependencyKey:
        """Return the key for ``variable`` at ``period`` stored on ``branch_path``.

        ``period`` is a ``Period``, a period string or a ``PeriodKey``.
        """
        return cls(tuple(branch_path), variable, _period_key(period))

    def to_json(self) -> dict:
        """Return the key as a dictionary of JSON-ready values."""
        return {
            "branch_path": list(self.branch_path),
            "variable": self.variable,
            "period": self.period.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping) -> DependencyKey:
        """Return the key that :meth:`to_json` gave as ``data``."""
        return cls(
            tuple(str(name) for name in data["branch_path"]),
            str(data["variable"]),
            PeriodKey.from_json(data["period"]),
        )

    def __str__(self) -> str:
        """Return the key as text, such as ``default/baseline:income_tax@2026``."""
        period = self.period.to_period()
        return f"{'/'.join(self.branch_path)}:{self.variable}@{period}"


@dataclasses.dataclass(frozen=True)
class KnownPeriodsRead:
    """A calculation's listing of the periods for which a variable has values.

    The calculation listed the periods for which ``variable`` holds a value
    (or an input) as the simulation at ``branch_path`` reads them: its own
    values and those of the simulations it was branched from.
    """

    branch_path: BranchPath
    variable: str

    def to_json(self) -> dict:
        """Return the listing as a dictionary of JSON-ready values."""
        return {"branch_path": list(self.branch_path), "variable": self.variable}

    @classmethod
    def from_json(cls, data: Mapping) -> KnownPeriodsRead:
        """Return the listing that :meth:`to_json` gave as ``data``."""
        return cls(
            tuple(str(name) for name in data["branch_path"]), str(data["variable"])
        )


@dataclasses.dataclass(frozen=True)
class StoreMark:
    """A store-history record a calculation wrote besides storing values.

    ``kind`` is :data:`DERIVED` (with the ``variable`` derived),
    :data:`UNKNOWN_SOURCES`, :data:`NO_VALUE` or :data:`STORE_RECORD` (with
    the ``key`` the record was written for).
    """

    kind: str
    variable: str | None = None
    key: DependencyKey | None = None

    def to_json(self) -> dict:
        """Return the mark as a dictionary of JSON-ready values."""
        data = {"kind": self.kind, "variable": self.variable}
        if self.key is not None:
            data["key"] = self.key.to_json()
        return data

    @classmethod
    def from_json(cls, data: Mapping) -> StoreMark:
        """Return the mark that :meth:`to_json` gave as ``data``."""
        variable = data.get("variable")
        key = data.get("key")
        return cls(
            str(data["kind"]),
            None if variable is None else str(variable),
            None if key is None else DependencyKey.from_json(key),
        )


@dataclasses.dataclass(frozen=True)
class CurrentLawCallRecord:
    """A declared current-law call a formula made.

    It is a ``tracers.CurrentLawCall`` without the branch name: ``call`` is
    ``current_law``, ``compares_with_current_law``, ``current_law_system``,
    ``current_law_simulation`` or ``baseline``; ``variable`` and ``period``
    are the value a ``current_law`` call read, ``None`` otherwise.

    One ``call`` is not a ``tracers.CurrentLawCall``:
    :data:`CURRENT_LAW_PARAMETERS`, for a read made with
    ``parameters.current_law(period)`` that can give something else in a
    reform run though no parameter it read changed. That is a read on a branch
    with parameters or a ``baseline`` of its own: one made with
    ``clone_system=True`` reads its own system without a reform and current
    law's with one. A branch whose system is a copy that shares its parameters
    with the original, as in policyengine-us, isn't one. It is also any such
    read in a run that compares with a system whose parameters differ from its
    own, as a run with a reform does.
    """

    call: str
    variable: str | None = None
    period: PeriodKey | None = None

    def to_json(self) -> dict:
        """Return the call as a dictionary of JSON-ready values."""
        return {
            "call": self.call,
            "variable": self.variable,
            "period": None if self.period is None else self.period.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping) -> CurrentLawCallRecord:
        """Return the call that :meth:`to_json` gave as ``data``."""
        variable = data.get("variable")
        period = data.get("period")
        return cls(
            str(data["call"]),
            None if variable is None else str(variable),
            None if period is None else PeriodKey.from_json(period),
        )


@dataclasses.dataclass(frozen=True)
class KeyRecord:
    """What one stored value was calculated from, and how it was stored.

    - ``reads``: the keys it read: the calculations its formula asked for,
      stored values it read directly (``Holder.get_array``), values read from
      the simulations its own was branched from, and inputs. For a value a
      formula stored under another key (an input it set on a branch, say),
      what that formula had read when it stored it, and the formula's own
      key.
    - ``parameter_paths``: every path read in the simulation's own parameters,
      at any date.
    - ``current_law_parameter_paths``: every path read in current law's
      parameters (``parameters.current_law(period)``), at any date.
    - ``known_periods_reads``: the variables whose known or input periods it
      listed; its value may change when any of them gains a value.
    - ``branch_inputs``: the inputs its formula set on other simulations
      (branches).
    - ``current_law_calls``: the declared current-law calls its formula made,
      and :data:`CURRENT_LAW_PARAMETERS` if it made a read of current law's
      parameters that can give something else in a reform run. For a value a
      formula stored under another key, those it had made when it stored it.
    - ``store_marks``: the store-history records written while it was
      calculated besides its stores (including :data:`STORE_RECORD` for each
      record written for another key with no value there), and
      :data:`NO_VALUE` if no value was ever kept for it.
    - ``is_input``: the value last stored is an input (set with
      ``set_input``, by a formula or by the caller).
    - ``stored_twice``: stored again while recording with a different array,
      or after its earlier value was dropped (on a branch made again, say,
      whatever the array). For a key with a current-law call, or on a branch
      whose :class:`SystemChange` has one, stored again with any array: a
      reform run can store two different ones.
    - ``created_simulation``: its formula built or calculated a simulation
      that is not recorded with it (not one of its branches).
    - ``order_only_reads`` and ``order_only_known_periods``: reads made
      inside ``order_only_check()``, which decide only the order of
      calculations, not the value.
    """

    reads: tuple[DependencyKey, ...] = ()
    parameter_paths: tuple[str, ...] = ()
    known_periods_reads: tuple[KnownPeriodsRead, ...] = ()
    branch_inputs: tuple[DependencyKey, ...] = ()
    current_law_calls: tuple[CurrentLawCallRecord, ...] = ()
    store_marks: tuple[StoreMark, ...] = ()
    is_input: bool = False
    stored_twice: bool = False
    created_simulation: bool = False
    order_only_reads: tuple[DependencyKey, ...] = ()
    order_only_known_periods: tuple[KnownPeriodsRead, ...] = ()
    current_law_parameter_paths: tuple[str, ...] = ()

    @property
    def flagged(self) -> bool:
        """Whether its formula made a call in ``current_law_calls``."""
        return bool(self.current_law_calls)

    @property
    def stored(self) -> bool:
        """Whether a value was kept for it (not only a store-history record)."""
        return StoreMark(NO_VALUE) not in self.store_marks


@dataclasses.dataclass(frozen=True)
class SystemChange:
    """The formulas that replaced the tax-benefit system at a branch path.

    A formula replaced the tax-benefit system of the simulation at a branch
    path (``get_branch(..., clone_system=True)``, or an assignment to
    ``tax_benefit_system``): ``changed_by`` are the keys of the formulas that
    did, and the other fields what they had read then (see
    :class:`KeyRecord`). A formula can change the system's parameters until it
    ends, so ``current_law_calls`` are all the calls the formulas made, and
    the reads include the later ones of a formula with no record of its own
    (one that raised an error, say).
    """

    changed_by: tuple[DependencyKey, ...] = ()
    reads: tuple[DependencyKey, ...] = ()
    parameter_paths: tuple[str, ...] = ()
    current_law_parameter_paths: tuple[str, ...] = ()
    current_law_calls: tuple[CurrentLawCallRecord, ...] = ()


def _referenced_keys_and_paths(
    record: DependencyRecord,
) -> tuple[set[DependencyKey], set[BranchPath], set[str]]:
    """Return every key, branch path and parameter path ``record`` names.

    That is its keys and those their records and system changes read or
    name, the branch paths of all of them and of the branch creations,
    system changes and known-period reads, and every parameter path read.
    """
    all_keys = set(record.keys)
    paths = set(record.branch_creations) | set(record.system_changes)
    parameter_paths = set()
    for key_record in record.keys.values():
        all_keys.update(key_record.reads)
        all_keys.update(key_record.branch_inputs)
        all_keys.update(key_record.order_only_reads)
        paths.update(read.branch_path for read in key_record.known_periods_reads)
        paths.update(read.branch_path for read in key_record.order_only_known_periods)
        parameter_paths.update(key_record.parameter_paths)
        parameter_paths.update(key_record.current_law_parameter_paths)
    for change in record.system_changes.values():
        all_keys.update(change.changed_by)
        all_keys.update(change.reads)
        parameter_paths.update(change.parameter_paths)
        parameter_paths.update(change.current_law_parameter_paths)
    paths.update(key.branch_path for key in all_keys)
    return all_keys, paths, parameter_paths


def _key_order(key: DependencyKey) -> tuple[BranchPath, str, str, str, int]:
    """Sort keys by branch path, variable, and period unit, start and size."""
    return (
        key.branch_path,
        key.variable,
        key.period.unit,
        key.period.start,
        -1 if key.period.size is None else key.period.size,
    )


def _key_record_json(
    key_record: KeyRecord,
    key_index: dict[DependencyKey, int],
    path_index: dict[BranchPath, int],
    parameter_index: dict[str, int],
) -> dict[str, Any]:
    """Return a key record's fields as ``DependencyRecord.to_json`` lists them.

    A key, branch path or parameter path is given as its position in the
    record's list of them. A field that is empty or false is left out.
    """

    def key_positions(keys: tuple[DependencyKey, ...]) -> list[int]:
        return [key_index[key] for key in keys]

    def known_positions(reads: tuple[KnownPeriodsRead, ...]) -> list[list[Any]]:
        return [[path_index[read.branch_path], read.variable] for read in reads]

    def parameter_positions(names: tuple[str, ...]) -> list[int]:
        return [parameter_index[name] for name in names]

    def as_json(items: tuple[CurrentLawCallRecord | StoreMark, ...]) -> list[dict]:
        return [item.to_json() for item in items]

    # Each field's name and how it is written; a flag is written as true.
    fields: tuple[tuple[str, Callable[[Any], Any]], ...] = (
        ("reads", key_positions),
        ("parameter_paths", parameter_positions),
        ("current_law_parameter_paths", parameter_positions),
        ("known_periods_reads", known_positions),
        ("branch_inputs", key_positions),
        ("current_law_calls", as_json),
        ("store_marks", as_json),
        ("is_input", bool),
        ("stored_twice", bool),
        ("created_simulation", bool),
        ("order_only_reads", key_positions),
        ("order_only_known_periods", known_positions),
    )
    return {
        name: to_json(getattr(key_record, name))
        for name, to_json in fields
        if getattr(key_record, name)
    }


def _system_change_json(
    change: SystemChange,
    key_index: dict[DependencyKey, int],
    parameter_index: dict[str, int],
) -> dict[str, Any]:
    """Return a system change's fields as ``DependencyRecord.to_json`` lists them.

    The fields about current law are left out when they are empty.
    """
    data: dict[str, Any] = {
        "changed_by": [key_index[key] for key in change.changed_by],
        "reads": [key_index[key] for key in change.reads],
        "parameter_paths": [parameter_index[name] for name in change.parameter_paths],
    }
    if change.current_law_parameter_paths:
        data["current_law_parameter_paths"] = [
            parameter_index[name] for name in change.current_law_parameter_paths
        ]
    if change.current_law_calls:
        data["current_law_calls"] = [
            call.to_json() for call in change.current_law_calls
        ]
    return data


@dataclasses.dataclass(frozen=True)
class DependencyRecord:
    """Recorded keys with their records, branch creation counts and system changes.

    The record holds the keys stored while a recorder ran, each with its
    :class:`KeyRecord`; how many times each branch path was created
    (``branch_creations``); and the branch paths whose tax-benefit system a
    formula replaced (``system_changes``).
    """

    keys: Mapping[DependencyKey, KeyRecord]
    branch_creations: Mapping[BranchPath, int] = dataclasses.field(default_factory=dict)
    system_changes: Mapping[BranchPath, SystemChange] = dataclasses.field(
        default_factory=dict
    )
    format_version: int = FORMAT_VERSION

    def flagged_keys(self) -> frozenset[DependencyKey]:
        """Return the keys whose ``KeyRecord`` is ``flagged``."""
        return frozenset(key for key, record in self.keys.items() if record.flagged)

    def dependents(self) -> dict[DependencyKey, frozenset[DependencyKey]]:
        """For each key read, the recorded keys that read it.

        A key's ``reads`` are its edges. A known-periods read of a variable on
        a branch path is an edge from every recorded key of that variable on
        that path or a path it was branched from (its prefixes). Order-only
        reads are not edges. Only direct dependents are listed: follow them
        to find everything a key reaches, with a set of keys already seen,
        since edges can form cycles (an input a formula sets on a branch
        reads the formula's key, and the formula reads what the branch
        calculated from it).
        """
        by_variable: dict[tuple[BranchPath, str], list[DependencyKey]] = {}
        for key in self.keys:
            by_variable.setdefault((key.branch_path, key.variable), []).append(key)
        found: dict[DependencyKey, set] = {}
        for key, record in self.keys.items():
            for read in record.reads:
                if read != key:
                    found.setdefault(read, set()).add(key)
            for listed in record.known_periods_reads:
                path = listed.branch_path
                for length in range(1, len(path) + 1):
                    for read in by_variable.get((path[:length], listed.variable), ()):
                        if read != key:
                            found.setdefault(read, set()).add(key)
        return {key: frozenset(readers) for key, readers in found.items()}

    # ----- JSON ----- #

    def to_json(self) -> dict:
        """Return the record as JSON-ready data.

        Keys are listed once, sorted, in ``keys``, and referred to by position
        elsewhere; branch paths and parameter paths likewise.
        """
        all_keys, paths, parameter_paths = _referenced_keys_and_paths(self)
        path_list = sorted(paths)
        path_index = {path: index for index, path in enumerate(path_list)}
        key_list = sorted(all_keys, key=_key_order)
        key_index = {key: index for index, key in enumerate(key_list)}
        parameter_list = sorted(parameter_paths)
        parameter_index = {name: index for index, name in enumerate(parameter_list)}

        records = []
        for key in key_list:
            record = self.keys.get(key)
            if record is None:
                continue
            records.append(
                {
                    "key": key_index[key],
                    **_key_record_json(record, key_index, path_index, parameter_index),
                }
            )
        return {
            "format_version": self.format_version,
            "branch_paths": [list(path) for path in path_list],
            "parameter_paths": parameter_list,
            "keys": [
                [path_index[key.branch_path], key.variable, key.period.to_json()]
                for key in key_list
            ],
            "records": records,
            "branch_creations": [
                [path_index[path], count]
                for path, count in sorted(self.branch_creations.items())
            ],
            "system_changes": [
                {
                    "branch_path": path_index[path],
                    **_system_change_json(change, key_index, parameter_index),
                }
                for path, change in sorted(self.system_changes.items())
            ],
        }

    @classmethod
    def from_json(cls, data: Mapping) -> DependencyRecord:
        """Return the record that :meth:`to_json` gave as ``data``.

        Raises ``ValueError`` for another format version.
        """
        version = data.get("format_version")
        if version != FORMAT_VERSION:
            msg = (
                f"A dependency record of format version {version!r} cannot be "
                f"read: this version of policyengine-core reads format version "
                f"{FORMAT_VERSION}."
            )
            raise ValueError(msg)
        path_list = [tuple(str(name) for name in path) for path in data["branch_paths"]]
        parameter_list = [str(name) for name in data["parameter_paths"]]
        key_list = [
            DependencyKey(path_list[path], str(variable), PeriodKey.from_json(period))
            for path, variable, period in data["keys"]
        ]

        def known(items: Iterable[Sequence[Any]]) -> tuple[KnownPeriodsRead, ...]:
            return tuple(
                KnownPeriodsRead(path_list[path], str(variable))
                for path, variable in items
            )

        keys = {}
        for item in data["records"]:
            keys[key_list[item["key"]]] = KeyRecord(
                reads=tuple(key_list[index] for index in item.get("reads", ())),
                parameter_paths=tuple(
                    parameter_list[index] for index in item.get("parameter_paths", ())
                ),
                current_law_parameter_paths=tuple(
                    parameter_list[index]
                    for index in item.get("current_law_parameter_paths", ())
                ),
                known_periods_reads=known(item.get("known_periods_reads", ())),
                branch_inputs=tuple(
                    key_list[index] for index in item.get("branch_inputs", ())
                ),
                current_law_calls=tuple(
                    CurrentLawCallRecord.from_json(call)
                    for call in item.get("current_law_calls", ())
                ),
                store_marks=tuple(
                    StoreMark.from_json(mark) for mark in item.get("store_marks", ())
                ),
                is_input=bool(item.get("is_input", False)),
                stored_twice=bool(item.get("stored_twice", False)),
                created_simulation=bool(item.get("created_simulation", False)),
                order_only_reads=tuple(
                    key_list[index] for index in item.get("order_only_reads", ())
                ),
                order_only_known_periods=known(
                    item.get("order_only_known_periods", ())
                ),
            )
        return cls(
            keys=keys,
            branch_creations={
                path_list[path]: int(count) for path, count in data["branch_creations"]
            },
            system_changes={
                path_list[item["branch_path"]]: SystemChange(
                    changed_by=tuple(key_list[index] for index in item["changed_by"]),
                    reads=tuple(key_list[index] for index in item["reads"]),
                    parameter_paths=tuple(
                        parameter_list[index] for index in item["parameter_paths"]
                    ),
                    current_law_parameter_paths=tuple(
                        parameter_list[index]
                        for index in item.get("current_law_parameter_paths", ())
                    ),
                    current_law_calls=tuple(
                        CurrentLawCallRecord.from_json(call)
                        for call in item.get("current_law_calls", ())
                    ),
                )
                for item in data["system_changes"]
            },
            format_version=FORMAT_VERSION,
        )

    def save(self, path: str | Path) -> None:
        """Write the record to ``path`` as gzipped JSON (see :meth:`to_json`)."""
        text = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        with gzip.open(path, "wt", encoding="utf-8") as file:
            file.write(text)

    @classmethod
    def load(cls, path: str | Path) -> DependencyRecord:
        """Read a record :meth:`save` wrote.

        Raises ``ValueError`` for another format version.
        """
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return cls.from_json(json.load(file))
