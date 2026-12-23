"""Read, compare and digest parameter trees, for seeded reform runs."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import operator
import re
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ABOLITIONS_PATH = ("gov", "abolitions")
"""The components of the parameter node under which core adds a switch for
each calculated numeric variable (``TaxBenefitSystem.add_abolition_parameters``).
A changed ``gov.abolitions.<variable>`` changes every key of the variable."""


_PATH_COMPONENT = re.compile(r"\[[^\]]*\]|[^.\[\]]+")


def path_components(path: str) -> tuple[str, ...]:
    """Split a parameter path into its components.

    Each bracket index is a component of its own:
    ``"gov.tax.rates.single[9].rate"`` gives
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


def _canonical_value(value: object) -> tuple[object, ...] | None:
    """Return a form of a parameter value that is the same for equal values.

    The form compares and prints the same for equal values, whatever their
    Python or numpy type: ``1``, ``1.0`` and ``numpy.float64(1)`` are one
    value, ``True`` is not ``1``, and every NaN equals every other.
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


def _read_entries(stored_values: Iterable[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Return the entries of a parameter's values that core ever reads, oldest first.

    ``stored_values`` holds the entries, each ``(start date, value, ...)``, in
    list order. Core reads a value as the first entry in the list that starts
    on or before the date (``Parameter._get_at_instant``), and ``None`` before
    every entry, so an entry is read only if it starts before every entry
    ahead of it in the list. Callers then leave out an entry repeating the
    value before it, or a ``None`` before any value: neither changes what a
    formula reads.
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
    """Return the parameter's value at every date, as (start date, value) pairs.

    Each value is in canonical form (:func:`_canonical_value`), and the pairs
    are in date order (see :func:`_read_entries`): two parameters with equal
    pairs give the same value at any date.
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
def _garbage_collection_paused() -> Iterator[None]:
    """Pause Python's cyclic garbage collector while a parameter tree is walked.

    The collector is paused only if it runs. The walk of a whole parameter
    tree allocates hundreds of thousands of tuples that hold no reference
    cycles, and on policyengine-us's tree the collections they set off took up
    to a second more. Pauses that overlap (in two threads) keep it paused
    until the last ends, which turns it back on only if it ran before the
    first began.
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


def _typed_form(value: object) -> tuple[object, ...]:
    """Return a form of ``value`` that records its type and each item's type.

    ``==`` on two forms holds only for values of the same types with equal
    items: ``[1]``, ``[1.0]`` and ``[True]`` all differ. NaN items are equal
    to each other.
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
    """Return every path in the tree below its root, with its reading, name and object.

    Each path maps to what a formula reading it gets (a parameter's dated
    values in list order, each with its type, and lists, tuples, dictionaries
    and arrays in a form that records each item's type; a scale's type; for a
    node or bracket, only that it exists), the object's own name and the
    object.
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
    """Return whether two entries give a formula reading them the same.

    Equal stored values (with equal types) do; otherwise two parameters are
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
    """Compare a reform's built parameter tree with current law's, path by path.

    The trees are compared at every date, as they stand after construction,
    with every reform, backdating and uprating applied. Core's ``modified``
    flags play no part.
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


def _equal(first: object, second: object) -> bool:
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
    """Return a parameter's values as core reads them, oldest first.

    See :func:`_read_entries`. An entry repeating the value before it (one
    with the same type and an equal value, NaN equal to NaN) is left out, as
    is a ``None`` before any value.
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
    """Return a SHA-256 hex digest of the tree's paths and what formulas read there.

    The digest covers every path in the tree and what a formula reading it
    gets: every parameter's values at every date, read as core reads them
    (each written with ``repr``, and lists, tuples, dictionaries and arrays
    with each item's type, so ``1``, ``1.0`` and ``True`` differ, alone or in
    a list), every scale's type, and every node and bracket. Two builds of the
    same system give the same digest, setting a value a parameter already has
    changes nothing, and any other change of a value at any date, or of the
    set of paths, changes it. It is stricter than
    :func:`compare_parameter_trees`, which treats ``1`` and ``1.0`` as the
    same value.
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
