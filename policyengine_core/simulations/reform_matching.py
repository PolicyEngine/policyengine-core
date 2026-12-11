"""Which values recorded in a baseline run a reform run may reuse.

Placeholder: the functions below return empty results until they are built.
"""

from __future__ import annotations

import dataclasses
from typing import FrozenSet, Mapping, Optional, Tuple

from policyengine_core.parameters import ParameterNode
from policyengine_core.simulations.dependency_record import (
    DependencyKey,
    DependencyRecord,
)


@dataclasses.dataclass(frozen=True)
class ParameterChanges:
    """How a reform's built parameter tree differs from current law's."""

    changed_paths: FrozenSet[str] = frozenset()
    added_paths: FrozenSet[str] = frozenset()
    abolished_variables: FrozenSet[str] = frozenset()


@dataclasses.dataclass(frozen=True)
class KeyClassification:
    """The recorded keys a reform run recomputes, recalculates and reuses."""

    recomputed: FrozenSet[DependencyKey] = frozenset()
    flagged: FrozenSet[DependencyKey] = frozenset()
    reusable: FrozenSet[DependencyKey] = frozenset()
    conditional: Mapping[DependencyKey, FrozenSet[DependencyKey]] = dataclasses.field(
        default_factory=dict
    )
    refusal: Optional[str] = None


def path_components(path: str) -> Tuple[str, ...]:
    return (path,)


def compare_parameter_trees(
    reform_parameters: ParameterNode, current_law_parameters: ParameterNode
) -> ParameterChanges:
    return ParameterChanges()


def parameter_tree_digest(parameters: ParameterNode) -> str:
    return ""


def classify_keys(record: DependencyRecord, reform_simulation) -> KeyClassification:
    return KeyClassification()
