from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from policyengine_core.entities import Role
from policyengine_core.projectors import Projector

if TYPE_CHECKING:
    from policyengine_core.populations import GroupPopulation


class UniqueRoleToEntityProjector(Projector):
    """For instance famille.declarant_principal."""

    def __init__(
        self,
        entity: "GroupPopulation",
        role: Role,
        parent: Projector | None = None,
    ) -> None:
        self.target_entity = entity
        self.reference_entity = entity.members
        self.parent = parent
        self.role = role

    def transform(self, result: ArrayLike) -> ArrayLike:
        return self.target_entity.value_from_person(result, self.role)
