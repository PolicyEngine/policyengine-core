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
from policyengine_core.parameters._reform_record import count_worked_out
from policyengine_core.parameters.operations._parameter_paths import (
    get_parameter_paths,
)
from policyengine_core.parameters.parameter_change import indexed_values_of

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.taxbenefitsystems.tax_benefit_system import TaxBenefitSystem

INDEX_PARAMETER_KEY = "index_parameter"
"""The metadata key that marks an index parameter."""

# The marked paths of each parameter tree asked for, listed once for each.
_paths_by_tree: weakref.WeakKeyDictionary[ParameterNode, tuple[str, ...]] = (
    weakref.WeakKeyDictionary()
)


class IndexParameterChange(NamedTuple):
    """A value that a run's reform sets on an index parameter."""

    change: ParameterChange
    """The value and its dates, without ``indexing``, at the parameter's path."""

    worked_out: bool
    """Whether the run's other values were grown and calculated from it. They
    weren't if the reform was applied to a system that was already built."""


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
        path_of = get_parameter_paths(tree)
        paths = tuple(
            path_of[id(parameter)]
            for parameter in tree.get_descendants()
            if isinstance(parameter, Parameter)
            and parameter.metadata.get(INDEX_PARAMETER_KEY) is True
        )
        _paths_by_tree[tree] = paths
    return paths


def index_parameter_changes(
    system: TaxBenefitSystem, current_law_system: TaxBenefitSystem
) -> tuple[IndexParameterChange, ...]:
    """Return the values that ``system``'s reforms set on index parameters.

    Each has the dates the reform gave it. Values that core grew or calculated
    are left out, and so is what a reform changes without setting a value, as
    when it edits the law's own values. A change that states how it is indexed
    is given with the later values it has in ``system``, each as a change of
    its own, because they can follow a parameter that current law doesn't take
    from the run. The marks are read from ``current_law_system``, which every
    run of a country package shares, and a parameter is found by its path. One
    that a reform removed has no change to give.
    """
    tree = system.parameters
    if system is current_law_system or tree is None:
        return ()
    changes: list[IndexParameterChange] = []
    for path in index_parameter_paths(current_law_system):
        try:
            parameter = tree.get_child(path)
        except ValueError:
            continue
        if isinstance(parameter, Parameter):
            worked_out = count_worked_out(tree, path)
            for position, change in enumerate(parameter.reform_values):
                changes.extend(
                    IndexParameterChange(dated_value, worked_out=position < worked_out)
                    for dated_value in _dated_values_of(change, path)
                )
    return tuple(changes)


def _dated_values_of(change: ParameterChange, path: str) -> Iterator[ParameterChange]:
    """Yield a change at ``path``, without ``indexing``, for each of its values.

    They apply in this order, each until the change's end, so a later value
    takes the place of the one before it.
    """
    for start, value in ((change.start, change.value), *indexed_values_of(change)):
        yield ParameterChange(path, start, change.end, value=value)
