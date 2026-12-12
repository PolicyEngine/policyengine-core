"""Which values recorded in a baseline run a reform run may reuse.

A baseline run records, for every value it stores, the keys and parameter
paths the value was calculated from (a :class:`DependencyRecord`, made by
:meth:`Simulation.record_dependencies`). :func:`classify_keys` compares a
reform simulation's tax-benefit system with current law's and sorts the
recorded keys into:

- **recomputed:** the key read a parameter path the reform changes, at any
  date, or depends, directly or through other keys, on a key that did;
- **flagged:** the key's formula made a declared current-law call
  (``current_law_simulation``, ``compares_with_current_law``,
  ``current_law_system`` or the deprecated ``baseline``), so its value may
  differ in a run that compares with current law even when nothing it read
  changed;
- **reusable:** a key the reform cannot change, whose value a seeded reform
  run may take from the baseline run;
- **conditional:** the reusable keys that depend on flagged keys, each with
  those flagged keys: reusable only if the flagged keys' values turn out
  unchanged.

When it cannot compare the reform this way, it refuses: every set is empty
and ``refusal`` says why. The reform then runs without seeds.

The record must come from a run under the current-law system the reform is
compared with: nothing in the record says which system it was made under,
so the caller checks it (for example, by saving the current-law tree's
:func:`parameter_tree_digest` with the record and comparing it before
reusing values).

Parameter paths are compared by components (:func:`path_components`), with
bracket indices as components, so a change to ``scale[2].rate`` matches a
read recorded at the scale's own path. A recorded path matches a changed
path when it is the same path, lies above it (a read of a node or scale
stands for everything below it) or lies under it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import operator
import re
import threading
import types
from collections.abc import Iterable, Mapping
from typing import (
    Any,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
)

import numpy as np

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
)
from policyengine_core.simulations.dependency_record import (
    UNKNOWN_SOURCES,
    BranchPath,
    DependencyKey,
    DependencyRecord,
)

ABOLITIONS_PATH = ("gov", "abolitions")
"""The components of the parameter node under which core adds a switch for
each calculated numeric variable (``TaxBenefitSystem.add_abolition_parameters``).
A changed ``gov.abolitions.<variable>`` changes every key of the variable."""

_LISTED_IN_A_REASON = 10
"""How many paths, variables or keys a refusal's reason lists by name."""

_PATH_COMPONENT = re.compile(r"\[[^\]]*\]|[^.\[\]]+")


def path_components(path: str) -> tuple[str, ...]:
    """Split a parameter path into its components, with each bracket index
    a component of its own: ``"gov.tax.rates.single[9].rate"`` gives
    ``("gov", "tax", "rates", "single", "[9]", "rate")``. The root's path,
    ``""``, has no components.
    """
    return tuple(_PATH_COMPONENT.findall(path))


# ----- Comparing parameter trees ----- #


@dataclasses.dataclass(frozen=True)
class ParameterChanges:
    """How a reform's built parameter tree differs from current law's.

    - ``changed_paths``: the paths whose values differ at any date, or that
      exist in one tree only. A parameter's path, a scale's, a bracket's
      (``scale[2]``) or a node's. A parameter whose name differs from its
      path in the tree (as in the tree's ``baseline`` copy, whose parameters
      keep their names) is listed under both, since a formula's read is
      recorded under the name.
    - ``added_paths``: the paths in the reform's tree only.
    - ``abolished_variables``: the variables whose
      ``gov.abolitions.<variable>`` switch changed.
    """

    changed_paths: frozenset[str] = frozenset()
    added_paths: frozenset[str] = frozenset()
    abolished_variables: frozenset[str] = frozenset()


def _canonical_value(value: Any) -> Any:
    """A form of a parameter value that compares and prints the same for
    equal values, whatever their Python or numpy type: ``1``, ``1.0`` and
    ``numpy.float64(1)`` are one value, ``True`` is not ``1``, and every NaN
    equals every other.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("number", int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number != number:
            return ("nan",)
        if number.is_integer():
            return ("number", int(number))
        return ("number", number)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, np.ndarray):
        return _canonical_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canonical_value(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                sorted(
                    (
                        (_canonical_value(name), _canonical_value(item))
                        for name, item in value.items()
                    ),
                    key=repr,
                )
            ),
        )
    return ("other", type(value).__name__, repr(value))


def _read_entries(stored_values) -> list[tuple[Any, ...]]:
    """The entries of a parameter's values (each ``(start date, value,
    ...)``, in list order) that core ever reads, oldest first. Core reads a
    value as the first entry in the list that starts on or before the date
    (``Parameter._get_at_instant``), and ``None`` before every entry, so an
    entry is read only if it starts before every entry ahead of it in the
    list. Callers then leave out an entry repeating the value before it, or
    a ``None`` before any value: neither changes what a formula reads.
    """
    read = []
    earliest_ahead = None
    for entry in stored_values:
        if earliest_ahead is None or entry[0] < earliest_ahead:
            read.append(entry)
            earliest_ahead = entry[0]
    read.reverse()
    return read


def _parameter_values(parameter: Parameter) -> tuple[tuple[str, Any], ...]:
    """The parameter's value at every date, as ``(start date, canonical
    value)`` pairs in date order (see :func:`_read_entries`): two parameters
    with equal pairs give the same value at any date.
    """
    pairs: list[tuple[str, Any]] = []
    previous = None
    for instant_str, value in _read_entries(
        [
            (entry.instant_str, _canonical_value(entry.value))
            for entry in parameter.values_list
        ]
    ):
        if value != previous:
            pairs.append((instant_str, value))
            previous = value
    return tuple(pairs)


_pause_lock = threading.Lock()
_pauses_running = 0
_enable_after_pauses = False


@contextlib.contextmanager
def _garbage_collection_paused():
    """Pause Python's cyclic garbage collector, if it runs, while a whole
    parameter tree is walked: the walk allocates hundreds of thousands of
    tuples that hold no reference cycles, and on policyengine-us's tree the
    collections they set off took up to a second more. Pauses that overlap
    (in two threads) keep it paused until the last ends, which turns it back
    on only if it ran before the first began.
    """
    global _pauses_running, _enable_after_pauses
    with _pause_lock:
        if _pauses_running == 0:
            _enable_after_pauses = gc.isenabled()
            gc.disable()
        _pauses_running += 1
    try:
        yield
    finally:
        with _pause_lock:
            _pauses_running -= 1
            if _pauses_running == 0 and _enable_after_pauses:
                gc.enable()


_CONTAINER_TYPES = (list, tuple, dict, np.ndarray)
"""Value types whose ``==`` compares items without their types
(``[True] == [1]``): the walk keeps such values in a form that records each
item's type (:func:`_typed_form`)."""

_VALUE_CLASS = operator.itemgetter(2)


def _typed_form(value: Any) -> Any:
    """A form of a value that records the type of the value and of every
    item in it, so that ``==`` on two forms holds only for values of the same
    types with equal items: ``[1]``, ``[1.0]`` and ``[True]`` all differ.
    NaN items are equal to each other.
    """
    if isinstance(value, np.ndarray):
        return ("ndarray", value.dtype.str, value.shape, _typed_form(value.tolist()))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_typed_form(item) for item in value))
    if isinstance(value, dict):
        return (
            type(value).__name__,
            tuple(
                sorted(
                    (
                        (_typed_form(name), _typed_form(item))
                        for name, item in value.items()
                    ),
                    key=repr,
                )
            ),
        )
    if isinstance(value, (float, np.floating)) and value != value:
        return (type(value).__name__, "nan")
    return (type(value).__name__, value)


def _tree_entries(parameters: ParameterNode) -> dict[str, tuple[Any, str, Any]]:
    """Every path in the tree below its root, with what a formula reading it
    gets (a parameter's dated values in list order, each with its type, and
    lists, tuples, dictionaries and arrays in a form that records each
    item's type; a scale's
    type; for a node or bracket, only that it exists), the object's own
    name and the object.
    """
    entries: dict[str, tuple[Any, str, Any]] = {}
    pending: list[tuple[str, Any]] = [("", parameters)]
    with _garbage_collection_paused():
        while pending:
            path, node = pending.pop()
            name = getattr(node, "name", None) or ""
            if isinstance(node, Parameter):
                stored_values = tuple(
                    [
                        (entry.instant_str, entry.value, entry.value.__class__)
                        for entry in node.values_list
                    ]
                )
                if any(
                    issubclass(value_class, _CONTAINER_TYPES)
                    for value_class in set(map(_VALUE_CLASS, stored_values))
                ):
                    stored_values = tuple(
                        (instant_str, _typed_form(value), value_class)
                        if issubclass(value_class, _CONTAINER_TYPES)
                        else (instant_str, value, value_class)
                        for instant_str, value, value_class in stored_values
                    )
                entries[path] = (("values", stored_values), name, node)
            elif isinstance(node, ParameterScale):
                scale_type = _canonical_value(node.metadata.get("type"))
                entries[path] = (("scale", scale_type), name, node)
                for index, bracket in enumerate(node.brackets):
                    pending.append((f"{path}[{index}]", bracket))
            elif isinstance(node, ParameterNode):
                kind = "bracket" if isinstance(node, ParameterScaleBracket) else "node"
                if path:
                    entries[path] = ((kind,), name, node)
                for child_name, child in node.children.items():
                    pending.append(
                        (f"{path}.{child_name}" if path else child_name, child)
                    )
            else:
                entries[path] = (("other", type(node).__name__), name, node)
    return entries


def _same_reading(first: tuple[Any, str, Any], second: tuple[Any, str, Any]) -> bool:
    """Whether two entries give a formula reading them the same. Equal
    stored values (with equal types) do; otherwise two parameters are
    compared by their values at every date (:func:`_parameter_values`), so
    ``1`` against ``1.0`` or an entry repeating the value before it is no
    change.
    """
    try:
        if first[0] == second[0]:
            return True
    except (TypeError, ValueError):
        # A value whose ``==`` gives no single truth value (an array).
        pass
    if isinstance(first[2], Parameter) and isinstance(second[2], Parameter):
        return _parameter_values(first[2]) == _parameter_values(second[2])
    return False


def compare_parameter_trees(
    reform_parameters: ParameterNode, current_law_parameters: ParameterNode
) -> ParameterChanges:
    """Compare a reform's built parameter tree with current law's, path by
    path, at every date: as the trees stand after construction, with every
    reform, backdating and uprating applied. Core's ``modified`` flags play
    no part.
    """
    if reform_parameters is current_law_parameters:
        return ParameterChanges()
    reform_entries = _tree_entries(reform_parameters)
    current_law_entries = _tree_entries(current_law_parameters)
    changed: set[str] = set()
    added: set[str] = set()

    def note_change(path: str, *names: str) -> None:
        changed.add(path)
        for name in names:
            if name and name != path:
                changed.add(name)

    for path, reform_entry in reform_entries.items():
        current_law_entry = current_law_entries.get(path)
        if current_law_entry is None:
            added.add(path)
            note_change(path, reform_entry[1])
        elif not _same_reading(reform_entry, current_law_entry):
            note_change(path, reform_entry[1], current_law_entry[1])
    for path, current_law_entry in current_law_entries.items():
        if path not in reform_entries:
            note_change(path, current_law_entry[1])

    abolished = set()
    for path in changed:
        components = path_components(path)
        if len(components) == 3 and components[:2] == ABOLITIONS_PATH:
            abolished.add(components[2])
    return ParameterChanges(
        changed_paths=frozenset(changed),
        added_paths=frozenset(added),
        abolished_variables=frozenset(abolished),
    )


def _equal(first: Any, second: Any) -> bool:
    """``first == second``, with NaN equal to NaN."""
    try:
        if first == second:
            return True
        return bool(first != first and second != second)
    except (TypeError, ValueError):
        return False


def _digest_values(
    stored_values: tuple[tuple[str, Any, type], ...],
) -> list[tuple[str, Any]]:
    """A parameter's values as core reads them, oldest first (see
    :func:`_read_entries`), an entry repeating the value before it being
    one with the same type and an equal value (NaN equal to NaN).
    """
    kept: list[tuple[str, Any]] = []
    previous_value: Any = None
    previous_class: Any = None
    for instant_str, value, value_class in _read_entries(stored_values):
        if kept:
            if value_class is previous_class and _equal(value, previous_value):
                continue
        elif value is None:
            continue
        kept.append((instant_str, value))
        previous_value, previous_class = value, value_class
    return kept


def parameter_tree_digest(parameters: ParameterNode) -> str:
    """A SHA-256 hex digest of every path in the tree and what a formula
    reading it gets: every parameter's values at every date, read as core
    reads them (each written with ``repr``, and lists, tuples, dictionaries
    and arrays with each item's type, so ``1``, ``1.0`` and ``True`` differ,
    alone or in a list), every scale's
    type, and every node and bracket. Two builds of the same system give the
    same digest, setting a value a parameter already has changes nothing,
    and any other change of a value at any date, or of the set of paths,
    changes it. It is stricter than :func:`compare_parameter_trees`, which
    treats ``1`` and ``1.0`` as the same value.
    """
    entries = _tree_entries(parameters)
    digest = hashlib.sha256(b"policyengine-core parameter tree, version 1\n")
    with _garbage_collection_paused():
        for path in sorted(entries):
            reading = entries[path][0]
            if reading[0] == "values":
                reading = ("values", _digest_values(reading[1]))
            digest.update(f"{path}\t{reading!r}\n".encode())
    return digest.hexdigest()


class _PathMatcher:
    """Whether a path is one of a set of paths, lies above one or lies
    under one, by components. Every path lies under the root's path,
    ``""``.
    """

    def __init__(self, paths: Iterable[str]):
        self._paths = {path_components(path) for path in paths}
        self._above = {
            components[:length]
            for components in self._paths
            for length in range(len(components))
        }
        self._found: dict[str, bool] = {}

    def __bool__(self) -> bool:
        return bool(self._paths)

    def matches(self, path: str) -> bool:
        found = self._found.get(path)
        if found is None:
            components = path_components(path)
            found = (
                components in self._paths
                or components in self._above
                or any(
                    components[:length] in self._paths
                    for length in range(len(components))
                )
            )
            self._found[path] = found
        return found

    def matching(self, paths: Iterable[str]) -> list[str]:
        return sorted(path for path in paths if self.matches(path))


# ----- Classifying recorded keys ----- #


@dataclasses.dataclass(frozen=True)
class KeyClassification:
    """Which recorded keys a reform run recomputes, which it may take from
    the baseline run, and why it may take none (see the module's
    documentation). ``flagged`` keys may also be ``recomputed``; neither
    is ever ``reusable``. Each ``conditional`` key is ``reusable``. With a
    ``refusal``, every set is empty.
    """

    recomputed: frozenset[DependencyKey] = frozenset()
    flagged: frozenset[DependencyKey] = frozenset()
    reusable: frozenset[DependencyKey] = frozenset()
    conditional: Mapping[DependencyKey, frozenset[DependencyKey]] = dataclasses.field(
        default_factory=lambda: types.MappingProxyType({})
    )
    refusal: str | None = None


def _listed(items: Iterable[Any]) -> str:
    names = sorted(str(item) for item in items)
    shown = ", ".join(names[:_LISTED_IN_A_REASON])
    if len(names) > _LISTED_IN_A_REASON:
        shown += f" and {len(names) - _LISTED_IN_A_REASON} more"
    return shown


def _refuse(reason: str) -> KeyClassification:
    return KeyClassification(refusal=reason)


def _current_law_system_of(simulation):
    """The system current law's values come from: the one the simulation
    compares with, or, for a simulation that does not compare with current
    law, its class's ``default_tax_benefit_system_instance``. Read without
    a declared current-law call, and without building the current-law copy.
    """
    if simulation._current_law_source().compares:
        return simulation._current_law_system()
    return getattr(simulation, "default_tax_benefit_system_instance", None)


def _definition_origin(variable) -> tuple[str, ...]:
    """Where a variable's class was defined. Each system build loads every
    file of a country package's variables folder as a new module, so a
    class from that folder is named by the file's path in the folder
    (``module_name``, which the loader sets on the class) and its qualified
    name; any other class by its module and qualified name.
    """
    variable_class = type(variable)
    file_in_variables_folder = variable_class.__dict__.get("module_name")
    if isinstance(file_in_variables_folder, str):
        return (
            "variables folder",
            file_in_variables_folder,
            variable_class.__qualname__,
        )
    return ("module", variable_class.__module__, variable_class.__qualname__)


def _variable_differences(reform_system, current_law_system) -> list[str]:
    """How the reform's variables differ from current law's, compared by
    name, neutralisation and where each class was defined.
    """

    def definitions(system) -> dict[str, tuple[bool, tuple[str, ...]]]:
        return {
            name: (
                bool(getattr(variable, "is_neutralized", False)),
                _definition_origin(variable),
            )
            for name, variable in system.variables.items()
        }

    reform_variables = definitions(reform_system)
    current_law_variables = definitions(current_law_system)
    added = reform_variables.keys() - current_law_variables.keys()
    removed = current_law_variables.keys() - reform_variables.keys()
    neutralised = set()
    replaced = set()
    for name in reform_variables.keys() & current_law_variables.keys():
        reform_neutralised, reform_origin = reform_variables[name]
        current_law_neutralised, current_law_origin = current_law_variables[name]
        if reform_neutralised != current_law_neutralised:
            neutralised.add(name)
        elif reform_origin != current_law_origin:
            replaced.add(name)
    differences = []
    for kind, names in (
        ("adds", added),
        ("removes", removed),
        ("replaces", replaced),
        ("neutralises or restores", neutralised),
    ):
        if names:
            differences.append(f"{kind} {_listed(names)}")
    return differences


def _branch_paths_and_ancestors(branch_path: BranchPath) -> Iterable[BranchPath]:
    return (branch_path[:length] for length in range(1, len(branch_path) + 1))


def classify_keys(record: DependencyRecord, reform_simulation) -> KeyClassification:
    """Sort a baseline run's recorded keys into those a reform run must
    recompute, those flagged for a declared current-law call and those it
    may reuse (see the module's documentation), or refuse, with the reason.

    ``reform_simulation`` is the reform run's simulation; current law's
    system is the one it compares with, or, if it does not compare with
    current law, its class's ``default_tax_benefit_system_instance``.

    It refuses when:

    - there is no current-law system to compare with;
    - either system's ``structural_reform_report()`` is ``None``: the
      country package does not report its structural reforms;
    - the two systems applied different structural reforms;
    - the reform changes a parameter path that is, lies above or lies under
      a path a country package reports as deciding which structural reforms
      apply (``detection_paths``) or as needing a run without seeds
      (``paths_without_seeds``), in either system's report;
    - the reform adds a parameter path current law lacks;
    - the reform adds, removes, replaces, neutralises or restores a
      variable;
    - a recorded formula built or calculated a simulation not recorded
      with it.

    Besides the recomputed and flagged keys, these keys are never reusable:
    keys on a branch path created more than once while recording, or under
    one; keys stored twice; keys on a branch path whose tax-benefit system
    a formula replaced, or under one; and keys with no stored value. A key
    whose calculation read values from an unknown source (a macro-cache
    read) is recomputed whenever the reform changes any parameter path.

    What it cannot see: ``record`` must come from a run under the
    current-law system it compares with (see the module's documentation);
    a variable changed in place (its object's attributes set by a reform)
    is the same variable, since variables are compared by name,
    neutralisation and where their class was defined; and a ``Reform``
    reports the structural reforms of the system it was built on, so a
    country package whose structural reforms follow parameter values must
    apply them to a reform's system and report them there.
    """
    current_law_system = _current_law_system_of(reform_simulation)
    if current_law_system is None:
        return _refuse(
            "There is no current-law system to compare the reform with: the "
            "simulation does not compare with current law and its class has "
            "no default_tax_benefit_system_instance."
        )
    reform_system = reform_simulation.tax_benefit_system

    # Structural reforms, as the country package reports them.
    reform_report = reform_system.structural_reform_report()
    current_law_report = current_law_system.structural_reform_report()
    unreported = [
        which
        for which, report in (
            ("the reform's", reform_report),
            ("current law's", current_law_report),
        )
        if report is None
    ]
    if unreported:
        return _refuse(
            "The country package does not report its structural reforms "
            f"(structural_reform_report() returns None for {' and '.join(unreported)} "
            "system), so the reform cannot be compared with current law."
        )
    if reform_report.applied != current_law_report.applied:
        differences = []
        if reform_report.applied - current_law_report.applied:
            differences.append(
                "adds " + _listed(reform_report.applied - current_law_report.applied)
            )
        if current_law_report.applied - reform_report.applied:
            differences.append(
                "drops " + _listed(current_law_report.applied - reform_report.applied)
            )
        return _refuse(
            "The reform applies different structural reforms from current law: "
            f"it {' and '.join(differences)}."
        )

    # Parameters.
    changes = compare_parameter_trees(
        reform_system.parameters, current_law_system.parameters
    )
    for description, reported_paths in (
        (
            "decide which structural reforms apply",
            reform_report.detection_paths | current_law_report.detection_paths,
        ),
        (
            "the country package reports as needing a run without seeds",
            reform_report.paths_without_seeds | current_law_report.paths_without_seeds,
        ),
    ):
        reported = _PathMatcher(reported_paths)
        if reported:
            matched = reported.matching(changes.changed_paths)
            if matched:
                shown = (path or '"" (the root)' for path in reported_paths)
                return _refuse(
                    f"The reform changes {_listed(matched)}, at or near paths "
                    f"that {description} ({_listed(shown)})."
                )
    if changes.added_paths:
        return _refuse(
            "The reform adds parameter paths current law lacks: "
            f"{_listed(changes.added_paths)}."
        )

    # Variables.
    variable_differences = _variable_differences(reform_system, current_law_system)
    if variable_differences:
        return _refuse(
            "The reform's variables differ from current law's: it "
            f"{'; '.join(variable_differences)}."
        )

    # What the record says.
    creators = [
        key for key, key_record in record.keys.items() if key_record.created_simulation
    ]
    if creators:
        return _refuse(
            "A recorded formula built or calculated a simulation that is not "
            f"recorded with it, while calculating {_listed(creators)}."
        )

    changed = _PathMatcher(changes.changed_paths)
    affected: set[DependencyKey] = set()
    for key, key_record in record.keys.items():
        if (
            key.variable in changes.abolished_variables
            or any(changed.matches(path) for path in key_record.parameter_paths)
            or (
                changed
                and any(mark.kind == UNKNOWN_SOURCES for mark in key_record.store_marks)
            )
        ):
            affected.add(key)

    # A formula that replaced a branch's system built it from what it had
    # read then: when any of that changes, every key on the branch, or on a
    # branch under it, may change.
    keys_by_branch_path: dict[BranchPath, list[DependencyKey]] = {}
    for key in record.keys:
        keys_by_branch_path.setdefault(key.branch_path, []).append(key)
    under_changed_systems: set[DependencyKey] = set()
    system_edges: dict[DependencyKey, set[DependencyKey]] = {}
    for changed_branch_path, change in record.system_changes.items():
        keys_on_branch = [
            key
            for branch_path, keys in keys_by_branch_path.items()
            if branch_path[: len(changed_branch_path)] == changed_branch_path
            for key in keys
        ]
        under_changed_systems.update(keys_on_branch)
        for source in (*change.reads, *change.changed_by):
            system_edges.setdefault(source, set()).update(keys_on_branch)
        if any(changed.matches(path) for path in change.parameter_paths):
            affected.update(keys_on_branch)

    dependents = record.dependents()

    def readers(key: DependencyKey) -> Iterable[DependencyKey]:
        yield from dependents.get(key, ())
        yield from system_edges.get(key, ())

    recomputed = set(affected)
    pending = list(affected)
    while pending:
        for reader in readers(pending.pop()):
            if reader not in recomputed:
                recomputed.add(reader)
                pending.append(reader)

    flagged = record.flagged_keys()
    recreated_branch_paths = {
        branch_path
        for branch_path, creations in record.branch_creations.items()
        if creations > 1
    }
    reusable = set()
    for key, key_record in record.keys.items():
        if (
            key in recomputed
            or key in flagged
            or key in under_changed_systems
            or key_record.stored_twice
            or not key_record.stored
            or any(
                branch_path in recreated_branch_paths
                for branch_path in _branch_paths_and_ancestors(key.branch_path)
            )
        ):
            continue
        reusable.add(key)

    # Which flagged keys each key depends on, through keys not recomputed
    # (a recomputed key's readers are recomputed whatever it read).
    flagged_sources = sorted((key for key in flagged if key not in recomputed), key=str)
    depends_on: dict[DependencyKey, int] = {}
    for index, key in enumerate(flagged_sources):
        depends_on[key] = depends_on.get(key, 0) | (1 << index)
    pending = list(flagged_sources)
    while pending:
        key = pending.pop()
        sources = depends_on[key]
        for reader in readers(key):
            if reader in recomputed:
                continue
            reader_sources = depends_on.get(reader, 0)
            if reader_sources | sources != reader_sources:
                depends_on[reader] = reader_sources | sources
                pending.append(reader)
    conditional = {
        key: frozenset(
            source
            for index, source in enumerate(flagged_sources)
            if sources >> index & 1
        )
        for key, sources in depends_on.items()
        if key in reusable
    }

    return KeyClassification(
        recomputed=frozenset(recomputed),
        flagged=frozenset(flagged),
        reusable=frozenset(reusable),
        conditional=types.MappingProxyType(conditional),
    )
