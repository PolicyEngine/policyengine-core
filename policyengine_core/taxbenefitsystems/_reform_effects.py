"""Whether a reform gives the build steps before growth something to do.

Those steps read the parameter tree's nodes and metadata, the variables, and whether
a parameter was interpolated. Most reforms change none of that. Then the steps are
left out, and only the parameters with other dated values are compared with the law's.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, NamedTuple

from policyengine_core.parameters import Parameter
from policyengine_core.parameters._reform_record import (
    holds_values,
    same_objects,
    still_holds_values_of,
)
from policyengine_core.parameters._tree_state import members_directly_below
from policyengine_core.parameters.operations._parameter_paths import (
    join_parameter_path,
)
from policyengine_core.parameters.operations.interpolate_parameters import (
    waits_for_interpolation,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from policyengine_core.parameters import ParameterNode, ParameterScale
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

    TreeMember = Parameter | ParameterNode | ParameterScale

_READ_BY_STEPS = "_read_by_build_steps"
"""The attribute, on a member of a tree, with what the build's steps read of it.

Only a node that has a breakdown or passes its metadata on has it, and each member
below such a node. A clone has it too. A member that was added after the build, such
as an extension's, lacks it, and so does every member of a tree that core's steps
didn't build.
"""


def note_what_steps_read(system: TaxBenefitSystem) -> None:
    """Note, at the end of a build, what its steps read of the tree's members."""
    values_of = _breakdown_values_of(system)
    waiting = [(member, False) for member in members_directly_below(system.parameters)]
    while waiting:
        member, is_below_one = waiting.pop()
        steps_read_it = is_below_one or _changes_members_below(member)
        if steps_read_it:
            vars(member)[_READ_BY_STEPS] = _what_steps_read(member, values_of)
        waiting.extend(
            (below, steps_read_it) for below in members_directly_below(member)
        )


class _Node(NamedTuple):
    """A node or scale of the law, its clone, and the members below the clone."""

    original: ParameterNode | ParameterScale
    clone: ParameterNode | ParameterScale
    members_below: list[TreeMember]


class BeforeReform:
    """A law's tree and its clone, as they are before a reform changes the clone.

    :ivar law_parameters: The law's parameters, by path.
    :ivar clones: Their clones, by path.
    """

    def __init__(self, law: ParameterNode, tree: ParameterNode) -> None:
        """Find each member of the law, and its clone.

        :param law: The law's tree.
        :param tree: The clone of it that the reform is applied to.
        """
        self.law_parameters: dict[str, Parameter] = {}
        self.clones: dict[str, Parameter] = {}
        self._tree = tree
        # Each node comes after the one that it is in.
        self._nodes: list[_Node] = []
        waiting: list[tuple[str, Any, Any]] = [("", law, tree)]
        while waiting:
            path, original, clone = waiting.pop()
            if _READ_BY_STEPS in vars(original):
                # A subclass's ``clone`` can make an object without the attribute.
                vars(clone)[_READ_BY_STEPS] = vars(original)[_READ_BY_STEPS]
            if isinstance(original, Parameter):
                self.law_parameters[path] = original
                self.clones[path] = clone
                continue
            clones_below = members_directly_below(clone)
            self._nodes.append(_Node(original, clone, clones_below))
            children = vars(original).get("children")
            paths = (
                [f"{path}[{index}]" for index in range(len(original.brackets))]
                if children is None
                else [join_parameter_path(path, name) for name in children]
            )
            below = zip(
                paths, members_directly_below(original), clones_below, strict=True
            )
            # The last one is taken first, and the paths follow the tree's order.
            waiting.extend(reversed(list(below)))

    def edited_parameters(
        self, system: TaxBenefitSystem
    ) -> dict[str, Parameter] | None:
        """Return the parameters that may have other values than the law's, by path.

        ``None`` if one of the steps may have something to do, so that all of them
        have to run: a node, a member's metadata or a variable that a breakdown names
        isn't as the build read it, a node that the steps read has got a member since,
        or a parameter waits for its interpolation.
        """
        if (
            system.parameters is not self._tree
            or self._a_node_gives_work(system)
            or self._a_parameter_gives_work()
        ):
            return None
        return {
            path: clone
            for (path, clone), original in zip(
                self.clones.items(), self.law_parameters.values(), strict=True
            )
            if _shows_another(clone) or not still_holds_values_of(clone, original)
        }

    def _a_node_gives_work(self, system: TaxBenefitSystem) -> bool:
        """Whether a node isn't as it was, or as the steps before growth read it."""
        values_of = _breakdown_values_of(system)
        below_one: set[int] = set()
        for original, node, clones_below in self._nodes:
            members_below = members_directly_below(node)
            if (
                _has_other_metadata(node, original)
                # A reform can put another member in a clone's place.
                or not same_objects(members_below, clones_below)
                or _names_below(node) != _names_below(original)
            ):
                return True
            # The top node changes nothing below it, whatever its metadata.
            if node is self._tree or not (
                id(node) in below_one or _changes_members_below(node)
            ):
                continue
            if vars(node).get(_READ_BY_STEPS) != _what_steps_read(node, values_of):
                return True
            for member in members_below:
                if _READ_BY_STEPS not in vars(member):
                    return True
                below_one.add(id(member))
        return False

    def _a_parameter_gives_work(self) -> bool:
        """Whether a parameter has other metadata, or waits for its interpolation."""
        return any(
            _has_other_metadata(clone, original)
            or (waits_for_interpolation(clone) and not _shows_another(clone))
            for clone, original in zip(
                self.clones.values(), self.law_parameters.values(), strict=True
            )
        )


def _has_other_metadata(member: TreeMember, original: TreeMember) -> bool:
    """Whether a clone differs from its original in its class or its metadata."""
    return type(member) is not type(original) or member.metadata != original.metadata


def _changes_members_below(member: TreeMember) -> bool:
    """Whether the steps add members below this one, or pass its metadata on to them."""
    metadata = member.metadata
    return "breakdown" in metadata or bool(
        metadata.get("propagate_metadata_to_children")
    )


def _what_steps_read(
    member: TreeMember, values_of: Callable[[str], object]
) -> tuple[object, ...]:
    """Return what those steps read of a member, apart from a parameter's values.

    :param member: The member of the tree.
    :param values_of: What :func:`_breakdown_values_of` returns.
    """
    if isinstance(member, Parameter):
        return ()
    metadata = member.metadata
    # The names tell whether a child was removed, which a breakdown adds again.
    read = (_names_below(member), dict(metadata))
    if "breakdown" not in metadata:
        return read
    breakdown = metadata["breakdown"]
    levels = breakdown if isinstance(breakdown, list) else [breakdown]
    return (
        *read,
        # As text, because a clone shares the lists in its metadata with the law.
        repr(breakdown),
        *(values_of(level) for level in levels if isinstance(level, str)),
    )


def _names_below(member: TreeMember) -> tuple[str, ...]:
    """Return the names of a node's children; a scale's brackets have none."""
    return tuple(getattr(member, "children", ()))


def _shows_another(parameter: Parameter) -> bool:
    """Whether a parameter only shows the values of another, which has its own path."""
    return not holds_values(parameter)


def _breakdown_values_of(system: TaxBenefitSystem) -> Callable[[str], object]:
    """Return a function that gives what a breakdown by a variable reads of it."""

    @functools.cache
    def values_of(name: str) -> object:
        variable = system.variables.get(name)
        if variable is None:
            return None
        possible_values = getattr(variable, "possible_values", None) or ()
        return variable.value_type, tuple(item.name for item in possible_values)

    return values_of
