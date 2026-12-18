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
    *,
    is_root: bool = False,
    takes_partial_inputs: bool | None = None,
) -> Entity:
    """Build the person entity, a root entity or, by default, a group entity.

    ``is_person`` builds the person entity. ``is_root`` builds a root entity
    (see :class:`.RootEntity`): a population of its own, with no members, so
    no roles or containing entities. Otherwise the entity is a group of
    persons with ``roles``.

    ``takes_partial_inputs`` lets the person entity or a group take an input
    supplied for some records only (see ``Entity.takes_partial_inputs``):
    ``null`` beside another record's value, or a ``supplied`` mask. It is off
    for them by default, and always on for a root entity.
    """
    if is_root:
        if is_person:
            message = (
                f"The entity {key!r} cannot be both the person entity and a "
                "root entity."
            )
            raise ValueError(message)
        if roles or containing_entities:
            message = (
                f"The root entity {key!r} has no members, so it takes no "
                "roles or containing entities."
            )
            raise ValueError(message)
        if takes_partial_inputs is False:
            message = f"The root entity {key!r} always takes partial inputs."
            raise ValueError(message)
        return entities.RootEntity(key, plural, label, doc)
    if is_person:
        entity = entities.Entity(key, plural, label, doc)
    else:
        entity = entities.GroupEntity(
            key,
            plural,
            label,
            doc,
            roles,
            containing_entities=containing_entities,
        )
    if takes_partial_inputs:
        entity.takes_partial_inputs = True
    return entity
