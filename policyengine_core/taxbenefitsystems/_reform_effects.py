"""Whether a reform gives the build steps before growth something to do.

Those steps read the parameter tree's nodes and metadata, the variables, and whether
a parameter was interpolated. Most reforms change none of that. Then the steps are
left out, and only the parameters with other dated values are compared with the law's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
)
from policyengine_core.parameters._reform_record import (
    holds_values,
    same_objects,
    still_holds_values_of,
)
from policyengine_core.parameters._tree_state import members_directly_below
from policyengine_core.parameters.operations._parameter_paths import (
    join_parameter_path,
    parameters_by_path,
)
from policyengine_core.parameters.operations.homogenize_parameters import (
    has_breakdown_children,
)
from policyengine_core.parameters.operations.interpolate_parameters import (
    waits_for_interpolation,
)
from policyengine_core.parameters.operations.propagate_parameter_metadata import (
    passed_its_metadata_on,
)

if TYPE_CHECKING:
    from collections.abc import Container

    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

    TreeMember = Parameter | ParameterNode | ParameterScale

_LIST_DESCENDANTS = {
    node_class.get_descendants
    for node_class in (ParameterNode, ParameterScale, ParameterScaleBracket)
}


class _Node(NamedTuple):
    """A node or scale of the law, its clone, and the members below the clone."""

    original: ParameterNode | ParameterScale
    clone: ParameterNode | ParameterScale
    members_below: list[TreeMember]


class BeforeReform:
    """A law's tree and its clone, as they are before a reform changes the clone.

    :ivar law_parameters: The law's parameters, by path.
    :ivar clones: The clone's parameters, by path.
    """

    def __init__(self, law: ParameterNode, tree: ParameterNode) -> None:
        """Find each member of the law, and its clone.

        :param law: The law's tree.
        :param tree: The clone of it that the reform is applied to.
        """
        self.law_parameters: dict[str, Parameter] = {}
        self.clones: dict[str, Parameter] = {}
        self._tree = tree
        self._nodes: list[_Node] = []
        self._has_the_laws_members = self._find_members(law)
        if not self._has_the_laws_members or any(
            type(node.original).get_descendants not in _LIST_DESCENDANTS
            for node in self._nodes
        ):
            # A country's class can clone other members, or list other descendants.
            self.law_parameters = parameters_by_path(law)
            self.clones = parameters_by_path(tree)
            self._has_the_laws_members &= (
                self.law_parameters.keys() == self.clones.keys()
            )

    def _find_members(self, law: ParameterNode) -> bool:
        """Fill the lists in one walk, or return ``False`` where the clone differs."""
        waiting: list[tuple[str, Any, Any]] = [("", law, self._tree)]
        while waiting:
            path, original, clone = waiting.pop()
            if isinstance(original, Parameter):
                self.law_parameters[path] = original
                self.clones[path] = clone
                continue
            originals_below = members_directly_below(original)
            clones_below = members_directly_below(clone)
            names = _names_below(original)
            if (len(originals_below), names) != (
                len(clones_below),
                _names_below(clone),
            ):
                return False
            self._nodes.append(_Node(original, clone, clones_below))
            paths = [join_parameter_path(path, name) for name in names] or [
                f"{path}[{index}]" for index in range(len(originals_below))
            ]
            below = zip(paths, originals_below, clones_below, strict=True)
            # The last one is taken first, and the paths follow the tree's order.
            waiting.extend(reversed(list(below)))
        return True

    def edited_parameters(
        self, system: TaxBenefitSystem, step_names: Container[str]
    ) -> dict[str, Parameter] | None:
        """Return the parameters that may have other values than the law's, by path.

        ``None`` if one of the steps before growth may have something to do, so that
        all of them have to run: a node holds other members or lacks one that its
        breakdown asks for, a member has other metadata or not what a node passes on,
        or a parameter waits for its interpolation.

        :param system: The system, after the reform.
        :param step_names: The names of the steps that the system's build has.
        """
        if (
            system.parameters is not self._tree
            or not self._has_the_laws_members
            or any(map(_has_changed, self._nodes))
            or self._a_parameter_gives_work()
            or self._a_node_gives_work(system, step_names)
        ):
            return None
        return {
            path: clone
            for path, clone in self.clones.items()
            if not still_holds_values_of(clone, self.law_parameters[path])
        }

    def _a_parameter_gives_work(self) -> bool:
        """Whether a parameter has other metadata, or waits for its interpolation."""
        return any(
            _has_other_metadata(clone, self.law_parameters[path])
            # Not one that only shows the values of another, which has its own path.
            or (waits_for_interpolation(clone) and holds_values(clone))
            for path, clone in self.clones.items()
        )

    def _a_node_gives_work(
        self, system: TaxBenefitSystem, step_names: Container[str]
    ) -> bool:
        """Whether a step would add children to a node, or pass its metadata on."""
        adds_children = "match_variable_structure" in step_names
        passes_metadata_on = (
            "propagate_metadata" in step_names
            or "propagate_metadata_again" in step_names
        )
        return any(
            (adds_children and not _has_breakdown_children(node.clone, system))
            or (passes_metadata_on and not passed_its_metadata_on(node.clone))
            for node in self._nodes
            # The steps leave the top node out.
            if node.clone is not self._tree
        )


def _has_changed(node: _Node) -> bool:
    """Whether a cloned node has other metadata, members or names since."""
    original, clone, members_below = node
    return (
        _has_other_metadata(clone, original)
        # A reform can put another member in a clone's place.
        or not same_objects(members_directly_below(clone), members_below)
        or _names_below(clone) != _names_below(original)
    )


def _has_other_metadata(member: TreeMember, original: TreeMember) -> bool:
    """Whether a clone differs from its original in its class or its metadata."""
    return type(member) is not type(original) or member.metadata != original.metadata


def _names_below(member: TreeMember) -> tuple[str, ...]:
    """Return the names of a node's children; a scale's brackets have none."""
    return tuple(getattr(member, "children", ()))


def _has_breakdown_children(
    member: ParameterNode | ParameterScale, system: TaxBenefitSystem
) -> bool:
    """Whether a node has the children that its breakdown asks for; a scale has none."""
    return not isinstance(member, ParameterNode) or has_breakdown_children(
        member, system.variables
    )
