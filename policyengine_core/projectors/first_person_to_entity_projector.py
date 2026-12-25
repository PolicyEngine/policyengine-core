"""``FirstPersonToEntityProjector``: give each group its first member's value."""

from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from policyengine_core.populations import GroupPopulation
from policyengine_core.projectors.projector import Projector


class FirstPersonToEntityProjector(Projector):
    """For instance famille.first_person."""

    def __init__(
        self, entity: "GroupPopulation", parent: Projector | None = None
    ) -> None:
        """Project values of ``entity``'s members onto ``entity``, by first member.

        ``parent`` is the projector this one was reached from, if any, which
        transforms the result next.
        """
        self.target_entity = entity
        self.reference_entity = entity.members
        self.parent = parent

    def transform(self, result: ArrayLike) -> ArrayLike:
        """Return, for each group, the value in ``result`` of its first member.

        The first member is the one at position 0 in the group; that position
        is arbitrary, since members are not sorted.
        """
        return self.target_entity.value_from_first_person(result)
