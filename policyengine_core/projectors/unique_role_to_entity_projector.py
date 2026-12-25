"""A projector that gives each group the value of its one member in a given role."""

from typing import TYPE_CHECKING, Any, cast

from numpy.typing import ArrayLike, NDArray

from policyengine_core.entities import Role
from policyengine_core.projectors import Projector

if TYPE_CHECKING:
    from policyengine_core.populations import GroupPopulation


class UniqueRoleToEntityProjector(Projector):
    """For instance famille.declarant_principal."""

    def __init__(
        self, entity: "GroupPopulation", role: Role, parent: Projector | None = None
    ) -> None:
        """Project values of ``entity``'s members onto ``entity``, by ``role``.

        ``role`` is a role at most one member of each group has. ``parent`` is
        the projector this one was reached from, if any, which transforms the
        result next.
        """
        self.target_entity = entity
        self.reference_entity = entity.members
        self.parent = parent
        self.role = role

    def transform(self, result: ArrayLike) -> ArrayLike:
        """Return, for each group, the value in ``result`` of its member in the role.

        A group with no member in the role gets 0.
        """
        # ``result`` is the array a calculation or the next projector gave.
        return self.target_entity.value_from_person(
            cast("NDArray[Any]", result), self.role
        )
