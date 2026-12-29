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
    is_same_metadata,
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
    """A node or scale of the law, its clone, and the members below that, by name."""

    original: ParameterNode | ParameterScale
    clone: ParameterNode | ParameterScale
    members_below: dict[str, TreeMember]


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
        self._has_the_laws_members = self._find_members(law) and not any(
            map(self._holds_another_member, self._nodes)
        )
        if not self._has_the_laws_members or any(
            type(node.original).get_descendants not in _LIST_DESCENDANTS
            for node in self._nodes
        ):
            # A country's class can clone other members, or list other descendants. In
            # a tree of the first kind, or one that holds what it lists elsewhere than
            # among children, every step runs and every parameter is compared.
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
            originals_below = _members_below(original)
            clones_below = _members_below(clone)
            if list(originals_below) != list(clones_below):
                return False
            self._nodes.append(_Node(original, clone, clones_below))
            has_brackets = isinstance(original, ParameterScale)
            # The last one is taken first, and the paths follow the tree's order.
            waiting.extend(
                (
                    f"{path}{name}"
                    if has_brackets
                    else join_parameter_path(path, name),
                    originals_below[name],
                    clones_below[name],
                )
                for name in reversed(originals_below)
            )
        return True

    def _holds_another_member(self, node: _Node) -> bool:
        """Whether a country's node lists a member that isn't anyone's child.

        One that it makes anew each time, as policyengine-uk's node for its old
        National Insurance paths does, isn't meant: nothing keeps what a step writes
        to it.
        """
        if type(node.clone).get_descendants in _LIST_DESCENDANTS:
            return False
        listed = list(node.clone.get_descendants())
        listed_again = {id(member) for member in node.clone.get_descendants()}
        children = {id(member) for member in self.clones.values()}
        children.update(id(known.clone) for known in self._nodes)
        return any(
            id(member) in listed_again and id(member) not in children
            for member in listed
        )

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
            or self._a_parameter_gives_work(step_names)
            or self._a_node_gives_work(system, step_names)
        ):
            return None
        return {
            path: clone
            for path, clone in self.clones.items()
            if not still_holds_values_of(clone, self.law_parameters[path])
        }

    def _a_parameter_gives_work(self, step_names: Container[str]) -> bool:
        """Whether a parameter has other metadata, or waits for its interpolation."""
        interpolates = "interpolate" in step_names
        return any(
            _has_other_metadata(clone, self.law_parameters[path])
            # Not one that only shows the values of another, which has its own path.
            or (interpolates and waits_for_interpolation(clone) and holds_values(clone))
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
            or (
                passes_metadata_on
                and not passed_its_metadata_on(node.clone, node.members_below.values())
            )
            for node in self._nodes
            # The steps leave the top node out.
            if node.clone is not self._tree
        )


def _members_below(node: ParameterNode | ParameterScale) -> dict[str, TreeMember]:
    """Return the members directly below a node, by name; a bracket's is its index.

    They are those that core's ``get_descendants`` lists, in its order. That leaves
    out a child of a bracket that isn't one of a bracket's components.
    """
    if isinstance(node, ParameterScale):
        return {f"[{index}]": bracket for index, bracket in enumerate(node.brackets)}
    # A country's own class of member can have none.
    children: dict[str, TreeMember] = getattr(node, "children", {})
    if type(node).get_descendants is not ParameterScaleBracket.get_descendants:
        return dict(children)
    names = {id(child): name for name, child in children.items()}
    return {names[id(component)]: component for component in node.get_descendants()}


def _has_changed(node: _Node) -> bool:
    """Whether a cloned node has other metadata, members or names since."""
    members_below = _members_below(node.clone)
    return (
        _has_other_metadata(node.clone, node.original)
        or list(members_below) != list(node.members_below)
        # A reform can put another member in a clone's place.
        or not same_objects(
            list(members_below.values()), list(node.members_below.values())
        )
    )


def _has_other_metadata(member: TreeMember, original: TreeMember) -> bool:
    """Whether a clone differs from its original in its class or its metadata."""
    return type(member) is not type(original) or not is_same_metadata(
        member.metadata, original.metadata
    )


def _has_breakdown_children(
    member: ParameterNode | ParameterScale, system: TaxBenefitSystem
) -> bool:
    """Whether a node has the children that its breakdown asks for; a scale has none."""
    return not isinstance(member, ParameterNode) or has_breakdown_children(
        member, system.variables
    )
