"""Whether a reform gives the build steps before growth something to do.

Those steps read the parameter tree's nodes and metadata, the variables, and whether
a parameter was interpolated. Most reforms change none of that. Then the steps are
left out, and only the parameters with other dated values are compared with the law's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from policyengine_core.parameters import Parameter
from policyengine_core.parameters._reform_record import (
    holds_values,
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
    from policyengine_core.parameters import ParameterNode
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

_BUILT = "_went_through_the_build"
"""The attribute of each member that was in a tree at the end of its build.

A copy has it too. A member that was added since, such as an extension's, can still
need the steps, and so can a tree that core's steps didn't build.
"""


def mark_as_built(tree: ParameterNode) -> None:
    """Note, on each member of ``tree``, that the build's steps have all run."""
    for member in tree.get_descendants():
        vars(member)[_BUILT] = True


class BeforeReform:
    """A law's tree and its clone, as they are before a reform changes the clone.

    :ivar law_parameters: The law's parameters, by path.
    :ivar clones: Their clones, by path.
    """

    def __init__(
        self, system: TaxBenefitSystem, law: ParameterNode, tree: ParameterNode
    ) -> None:
        """Note what those steps read, where a reform could change it in place.

        :param system: The system.
        :param law: The law's tree.
        :param tree: The clone of it that the reform is applied to.
        """
        self.law_parameters: dict[str, Parameter] = {}
        self.clones: dict[str, Parameter] = {}
        self._law = law
        self._tree = tree
        self._variables = _as_breakdowns_read_them(system)
        # As text, because a clone shares the lists in its metadata with the law.
        self._breakdowns: dict[int, str] = {}
        self._law_went_through_build = True
        waiting: list[tuple[str, Any, Any]] = [("", law, tree)]
        while waiting:
            path, original, clone = waiting.pop()
            if _BUILT in vars(original):
                # A subclass's ``clone`` can make a new object without the mark.
                vars(clone)[_BUILT] = True
            elif original is not law:
                self._law_went_through_build = False
            if isinstance(original, Parameter):
                self.law_parameters[path] = original
                self.clones[path] = clone
                continue
            if "breakdown" in clone.metadata:
                self._breakdowns[id(clone)] = repr(clone.metadata["breakdown"])
            children = vars(original).get("children")
            paths = (
                [f"{path}[{index}]" for index in range(len(original.brackets))]
                if children is None
                else [join_parameter_path(path, name) for name in children]
            )
            below = zip(
                paths,
                members_directly_below(original),
                members_directly_below(clone),
                strict=True,
            )
            # The last one is taken first, and the paths follow the tree's order.
            waiting.extend(reversed(list(below)))
        self._original_of = {
            id(clone): self.law_parameters[path] for path, clone in self.clones.items()
        }

    def edited_parameters(
        self, system: TaxBenefitSystem
    ) -> dict[str, Parameter] | None:
        """Return the parameters that may have other values than the law's, by path.

        ``None`` if one of the steps may have something to do, so that all of them
        have to run: a node, a member's metadata, a breakdown or a variable changed,
        a parameter waits for its interpolation, or the law has a member that didn't
        go through its build.
        """
        if (
            not self._law_went_through_build
            or system.parameters is not self._tree
            or _as_breakdowns_read_them(system) != self._variables
            or self._members_need_a_step()
        ):
            return None
        return {
            path: clone
            for path, clone in self.clones.items()
            if _shows_another(clone)
            or not still_holds_values_of(clone, self.law_parameters[path])
        }

    def _members_need_a_step(self) -> bool:
        """Whether the clone has other members or metadata than the law.

        Or a parameter that waits for its interpolation, which the law can have too.
        """
        waiting: list[tuple[Any, Any]] = [(self._law, self._tree)]
        while waiting:
            original, member = waiting.pop()
            if (
                type(member) is not type(original)
                or member.metadata != original.metadata
            ):
                return True
            if isinstance(member, Parameter):
                # The reform can have put another parameter in the clone's place.
                if self._original_of.get(id(member)) is not original or (
                    not _shows_another(member) and waits_for_interpolation(member)
                ):
                    return True
                continue
            if "breakdown" in member.metadata and (
                self._breakdowns.get(id(member)) != repr(member.metadata["breakdown"])
            ):
                return True
            originals_below = members_directly_below(original)
            members_below = members_directly_below(member)
            if len(members_below) != len(originals_below) or (
                list(getattr(member, "children", ()))
                != list(getattr(original, "children", ()))
            ):
                return True
            waiting.extend(zip(originals_below, members_below, strict=True))
        return False


def _shows_another(parameter: Parameter) -> bool:
    """Whether a parameter only shows the values of another, which has its own path."""
    return not holds_values(parameter)


def _as_breakdowns_read_them(system: TaxBenefitSystem) -> dict[str, tuple[object, ...]]:
    """Return each variable with what a node's breakdown reads of it."""
    return {
        name: (
            variable,
            variable.value_type,
            getattr(variable, "possible_values", None),
        )
        for name, variable in system.variables.items()
    }
