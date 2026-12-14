from typing import List, Union

from policyengine_core import entities
from policyengine_core.entities.entity import Entity


def build_entity(
    key: str,
    plural: str,
    label: str,
    doc: str = "",
    roles: list = None,
    is_person: bool = False,
    containing_entities: list[str] = (),
    is_root: bool = False,
) -> Entity:
    """Build an entity: the person entity (``is_person``), a root entity
    (``is_root``: a population of its own with no members, see
    :class:`.RootEntity`) or, by default, a group entity of persons with
    ``roles``."""
    if is_root:
        if is_person:
            raise ValueError(
                f"The entity {key!r} cannot be both the person entity and a "
                "root entity."
            )
        if roles or containing_entities:
            raise ValueError(
                f"The root entity {key!r} has no members, so it takes no "
                "roles or containing entities."
            )
        return entities.RootEntity(key, plural, label, doc)
    if is_person:
        return entities.Entity(key, plural, label, doc)
    return entities.GroupEntity(
        key,
        plural,
        label,
        doc,
        roles,
        containing_entities=containing_entities,
    )
