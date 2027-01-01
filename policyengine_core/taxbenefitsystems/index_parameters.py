"""Parameters whose values current law takes from the run, such as a price index.

Amounts and inputs grow from these parameters. A run that changes one compares
its policy with current law grown the same way: the run's current-law system
has the values that the run's reform sets on these parameters, current law's
values of every other one, and what core grows or calculates from them
(``Simulation.current_law_system``). A country package marks each such
parameter with ``index_parameter: true`` in its metadata.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, NamedTuple

from policyengine_core.parameters import (
    Parameter,
    ParameterChange,
    ParameterNode,
)
from policyengine_core.parameters._reform_record import worked_out_from
from policyengine_core.parameters.parameter_change import indexed_values_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from policyengine_core.taxbenefitsystems.tax_benefit_system import TaxBenefitSystem

INDEX_PARAMETER_KEY = "index_parameter"
"""The metadata key that marks an index parameter."""

# The marked paths of each parameter tree asked for, listed once for each.
_paths_by_tree: weakref.WeakKeyDictionary[ParameterNode, tuple[str, ...]] = (
    weakref.WeakKeyDictionary()
)


class IndexParameterChanges(NamedTuple):
    """The values that a run's reforms set on one index parameter.

    Each change is at ``path`` and has one value, without ``indexing``.
    """

    path: str
    worked_out_from: tuple[ParameterChange, ...]
    """The changes that the run's other values grew or were calculated from."""
    changes: tuple[ParameterChange, ...]
    """The changes the run has now. A reform applied to a system that is already
    built adds to those above, or replaces them. Nothing grows from what it sets
    unless the system declares ``recalculates_after_reforms``. The changes above
    are then these too, if no error stopped the work."""


def index_parameter_paths(system: TaxBenefitSystem) -> tuple[str, ...]:
    """Return the paths of ``system``'s parameters marked ``index_parameter: true``.

    A mark counts on a parameter, a bracket's rate or amount included, not on
    a folder or a scale. The tree is searched the first time it is asked for,
    so a mark added to it afterwards is not seen.
    """
    tree = system.parameters
    if tree is None:
        return ()
    paths = _paths_by_tree.get(tree)
    if paths is None:
        paths = tuple(_marked_paths(tree))
        _paths_by_tree[tree] = paths
    return paths


def _marked_paths(node: ParameterNode, prefix: str = "") -> Iterator[str]:
    """Yield the path of each marked parameter below ``node``, after ``prefix``.

    A country's tree can have 100,000 parameters, so a path is made only for
    the nodes and the marked parameters.
    """
    for name, child in node.children.items():
        if isinstance(child, Parameter):
            if child.metadata.get(INDEX_PARAMETER_KEY) is True:
                yield f"{prefix}{name}"
        elif isinstance(child, ParameterNode):
            yield from _marked_paths(child, f"{prefix}{name}.")
        else:
            for index, bracket in enumerate(getattr(child, "brackets", ())):
                yield from _marked_paths(bracket, f"{prefix}{name}[{index}].")


def index_parameter_changes(
    system: TaxBenefitSystem, current_law_system: TaxBenefitSystem
) -> tuple[IndexParameterChanges, ...]:
    """Return the values that ``system``'s reforms set on index parameters.

    Each has the dates the reform gave it. Values that core grew or calculated
    are left out, and so is what a reform changes without setting a value, as
    when it edits the law's own values. A change that states how it is indexed
    is given with the later values it has in ``system``, each as a change of
    its own, because they can follow a parameter that current law doesn't take
    from the run. The marks are read from ``current_law_system``, which every
    run of a country package shares, and a parameter is found by its path. One
    that a reform removed has no change to give. ``system``'s parameters are
    not read if nothing is marked.
    """
    if system is current_law_system:
        return ()
    paths = index_parameter_paths(current_law_system)
    tree = system.parameters if paths else None
    if tree is None:
        return ()
    found: list[IndexParameterChanges] = []
    for path in paths:
        try:
            parameter = tree.get_child(path)
        except ValueError:
            continue
        if not isinstance(parameter, Parameter):
            continue
        index_changes = IndexParameterChanges(
            path,
            tuple(_with_dated_values(worked_out_from(parameter), path)),
            tuple(_with_dated_values(parameter.reform_values, path)),
        )
        if index_changes.worked_out_from or index_changes.changes:
            found.append(index_changes)
    return tuple(found)


def _with_dated_values(
    changes: Iterable[ParameterChange], path: str
) -> Iterator[ParameterChange]:
    """Yield a change at ``path``, without ``indexing``, for each value of each.

    They apply in this order, each until its change's end, so a later value
    takes the place of the one before it.
    """
    for change in changes:
        for start, value in ((change.start, change.value), *indexed_values_of(change)):
            yield ParameterChange(path, start, change.end, value=value)
