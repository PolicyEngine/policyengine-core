"""Parameters whose values current law takes from the run, such as a price index.

Amounts and inputs grow from these parameters. A run that changes one compares
its policy with current law grown the same way: the run's current-law system
holds the run's own values of these parameters, current law's values of every
other one, and what core grows or calculates from them
(``Simulation.current_law_system``). A country package marks each such
parameter with ``index_parameter: true`` in its metadata.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

from policyengine_core.parameters import (
    Parameter,
    ParameterChange,
    ParameterNode,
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
        paths = tuple(
            parameter.name
            for parameter in tree.get_descendants()
            if isinstance(parameter, Parameter)
            and parameter.metadata.get(INDEX_PARAMETER_KEY) is True
        )
        _paths_by_tree[tree] = paths
    return paths


def index_parameter_changes(
    system: TaxBenefitSystem, current_law_system: TaxBenefitSystem
) -> tuple[ParameterChange, ...]:
    """Return what ``system``'s reforms change in current law's index parameters.

    Each is a change a reform made, with the dates it gave, not a value core
    grew or calculated from one. A change that states how it is indexed is
    given with the later values it has in ``system``, each as a change of its
    own, because they can follow a parameter that current law doesn't take
    from the run. The marks are read from ``current_law_system``, which every
    run of a country package shares. A parameter that a reform removed has no
    change to give.
    """
    tree = system.parameters
    if system is current_law_system or tree is None:
        return ()
    changes: list[ParameterChange] = []
    for path in index_parameter_paths(current_law_system):
        try:
            parameter = tree.get_child(path)
        except ValueError:
            continue
        if isinstance(parameter, Parameter):
            for change in parameter.reform_values:
                changes.extend(_with_dated_values(change))
    return tuple(changes)


def _with_dated_values(change: ParameterChange) -> Iterator[ParameterChange]:
    """Yield a change without ``indexing`` for each value that ``change`` gives.

    They apply in this order, each until the change's end, so a later value
    takes the place of the one before it.
    """
    for start, value in ((change.start, change.value), *indexed_values_of(change)):
        yield ParameterChange(change.path, start, change.end, value=value)
