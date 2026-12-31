"""Read, compare and digest parameter trees, for seeded reform runs."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import math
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
from policyengine_core.parameters._reform_record import held_values

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ABOLITIONS_PATH = ("gov", "abolitions")
"""The components of the parameter node under which core adds a switch for
each calculated numeric variable (``TaxBenefitSystem.add_abolition_parameters``).
A changed ``gov.abolitions.<variable>`` changes every key of the variable."""

_ABOLITION_SWITCH_COMPONENTS = len(ABOLITIONS_PATH) + 1
"""The number of components in a switch's path, ``gov.abolitions.<variable>``."""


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
    if isinstance(value, (int, np.integer, float, np.floating)):
        return _canonical_number(value)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (np.ndarray, list, tuple, dict)):
        return _canonical_container(value)
    return ("other", type(value).__name__, repr(value))


def _canonical_number(value: float | np.integer | np.floating) -> tuple[Any, ...]:
    """Return the canonical form of a Python or numpy number.

    An integer and a whole float are the same number, and every NaN is the
    same value.
    """
    if isinstance(value, (int, np.integer)):
        return ("number", int(value))
    number = float(value)
    if math.isnan(number):
        return ("nan",)
    if number.is_integer():
        return ("number", int(number))
    return ("number", number)


def _canonical_container(
    value: np.ndarray | list | tuple | dict,
) -> tuple[Any, ...] | None:
    """Return the canonical form of an array, list, tuple or dictionary.

    An array, a list and a tuple with equal items are the same value, and a
    zero-dimensional array gives its one item's form; a dictionary's items
    are sorted, so their order makes no difference.
    """
    if isinstance(value, np.ndarray):
        return _canonical_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canonical_value(item) for item in value))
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
            for entry in held_values(parameter)
        ]
    ):
        if value != previous:
            pairs.append((instant_str, value))
            previous = value
    return tuple(pairs)


@dataclasses.dataclass
class _GarbageCollectionPauses:
    """The walks that have paused the garbage collector, in every thread.

    - ``pauses_running``: how many pauses have begun and not ended.
    - ``enable_after_pauses``: whether the collector ran before the first of
      them began, so the last to end turns it back on.
    """

    pauses_running: int = 0
    enable_after_pauses: bool = False


garbage_collection_pause_state = _GarbageCollectionPauses()
"""The pauses running now; :func:`_garbage_collection_paused` changes it
while it holds ``_pause_lock``."""

_pause_lock = threading.Lock()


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
    pauses = garbage_collection_pause_state
    with _pause_lock:
        if pauses.pauses_running == 0:
            pauses.enable_after_pauses = gc.isenabled()
            gc.disable()
        pauses.pauses_running += 1
    try:
        yield
    finally:
        with _pause_lock:
            pauses.pauses_running -= 1
            if pauses.pauses_running == 0 and pauses.enable_after_pauses:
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
    if isinstance(value, (float, np.floating)) and math.isnan(value):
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
                        for entry in held_values(node)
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
    changed, added = _changed_and_added_paths(
        _tree_entries(reform_parameters), _tree_entries(current_law_parameters)
    )
    return ParameterChanges(
        changed_paths=frozenset(changed),
        added_paths=frozenset(added),
        abolished_variables=frozenset(_abolished_variables(changed)),
    )


def _changed_and_added_paths(
    reform_entries: dict[str, tuple[Any, str, Any]],
    current_law_entries: dict[str, tuple[Any, str, Any]],
) -> tuple[set[str], set[str]]:
    """Return the changed paths and the added paths of two trees' entries.

    A path is changed when a formula reading it gets something else in the
    reform's tree, or when it is in one tree only (added, when that is the
    reform's). A changed entry's names are changed paths too, when they
    differ from its path.
    """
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
    return changed, added


def _abolished_variables(changed_paths: set[str]) -> set[str]:
    """Return the variables whose ``gov.abolitions.<variable>`` switch changed."""
    abolished = set()
    for path in changed_paths:
        components = path_components(path)
        if (
            len(components) == _ABOLITION_SWITCH_COMPONENTS
            and components[:2] == ABOLITIONS_PATH
        ):
            abolished.add(components[2])
    return abolished


def _equal(first: object, second: object) -> bool:
    """``first == second``, with NaN equal to NaN."""
    try:
        if first == second:
            return True
        return bool(first != first and second != second)  # noqa: PLR0124  # NaN test for any value type; math.isnan and numpy.isnan change results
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
