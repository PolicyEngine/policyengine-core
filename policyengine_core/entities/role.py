import textwrap
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from policyengine_core.entities.group_entity import GroupEntity


class Role:
    """The type of relation between an entity instance and a group entity instance."""

    def __init__(self, description: Mapping[str, Any], entity: "GroupEntity") -> None:
        self.entity = entity
        self.key = description["key"]
        self.label = description.get("label")
        self.plural = description.get("plural")
        self.doc = textwrap.dedent(description.get("doc", ""))
        self.max = description.get("max")
        self.subroles = None

    def __repr__(self) -> str:
        return f"Role({self.key})"
