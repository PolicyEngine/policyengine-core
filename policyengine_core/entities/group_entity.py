"""The ``GroupEntity`` class: an entity, such as a household, made of members."""

from collections.abc import Mapping, Sequence
from typing import Any, List

from policyengine_core.entities.entity import Entity
from policyengine_core.entities.role import Role


class GroupEntity(Entity):
    """Represents an entity containing several others with different roles.

    A :class:`.GroupEntity` represents an :class:`.Entity` containing
    several other :class:`.Entity` with different :class:`.Role`, and on
    which calculations can be run.

    Args:
        key: A key to identify the group entity.
        plural: The ``key``, pluralised.
        label: A summary description.
        doc: A full description.
        roles: The descriptions of the group entity's roles: one dictionary per
            :class:`.Role`, with a ``key`` and optionally a ``label``,
            ``plural``, ``doc``, ``max`` and ``subroles``.
        containing_entities: The list of keys of group entities whose members
            are guaranteed to be a superset of this group's entities.

    .. versionchanged:: 35.7.0
        Added ``containing_entities``, that allows the defining of group
        entities which entirely contain other group entities.

    """

    def __init__(
        self,
        key: str,
        plural: str,
        label: str,
        doc: str,
        roles: Sequence[Mapping[str, Any]],
        containing_entities: Sequence[str] = (),
    ) -> None:
        """Build the group entity's roles from their descriptions.

        Each role is also set as an attribute named by its key in upper case. A
        role with ``subroles`` gets one :class:`.Role` per subrole key, each also set
        as an attribute and allowed one member, and its own maximum becomes the
        number of subroles. ``flattened_roles`` lists the roles, with each role that
        has subroles replaced by its subroles.
        """
        super().__init__(key, plural, label, doc)
        self.roles_description = roles
        self.roles = []
        for role_description in roles:
            role = Role(role_description, self)
            setattr(self, role.key.upper(), role)
            self.roles.append(role)
            if role_description.get("subroles"):
                role.subroles = []
                for subrole_key in role_description["subroles"]:
                    subrole = Role({"key": subrole_key, "max": 1}, self)
                    setattr(self, subrole.key.upper(), subrole)
                    role.subroles.append(subrole)
                role.max = len(role.subroles)
        self.flattened_roles = [
            subrole
            for group_role in self.roles
            for subrole in group_role.subroles or [group_role]
        ]
        self.is_person = False
        self.containing_entities = containing_entities
