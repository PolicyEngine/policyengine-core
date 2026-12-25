"""The ``Role`` class: a role, such as parent or child, in a group entity."""

import textwrap
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from policyengine_core.entities.group_entity import GroupEntity


class Role:
    """The type of relation between an entity instance and a group entity instance."""

    def __init__(self, description: Mapping[str, Any], entity: "GroupEntity") -> None:
        """Read the role from its ``description`` dictionary, for the group ``entity``.

        ``description`` needs a ``key``, and may give a ``label``, ``plural``,
        ``doc`` and ``max`` (the most members the role can have), which are
        otherwise ``None`` (``doc`` an empty string). ``doc`` is stored without its
        common indentation. ``subroles`` starts as ``None``.
        """
        self.entity = entity
        self.key = description["key"]
        self.label = description.get("label")
        self.plural = description.get("plural")
        self.doc = textwrap.dedent(description.get("doc", ""))
        self.max = description.get("max")
        self.subroles: list[Role] | None = None

    def __repr__(self) -> str:
        """Return ``Role(<key>)``."""
        return f"Role({self.key})"
