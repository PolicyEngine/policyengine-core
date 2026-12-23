"""``EntityToPersonProjector``: give each person the value of their group."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.populations import Population

from numpy.typing import ArrayLike

from policyengine_core.projectors.projector import Projector


class EntityToPersonProjector(Projector):
    """For instance person.family."""

    def __init__(self, entity: "Population", parent: Projector | None = None) -> None:
        """Project values of the group population ``entity`` onto its members.

        ``parent`` is the projector this one was reached from, if any, which
        transforms the result next.
        """
        self.reference_entity = entity
        self.parent = parent

    def transform(self, result: ArrayLike) -> ArrayLike:
        """Return each person's group value, from ``result``'s one value per group."""
        return self.reference_entity.project(result)
