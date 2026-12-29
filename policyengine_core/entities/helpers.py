"""The ``build_entity`` function, which makes a person entity or a group entity."""

from collections.abc import Mapping, Sequence
from typing import Any, List, Union, cast

from policyengine_core import entities
from policyengine_core.entities.entity import Entity


def build_entity(
    key: str,
    plural: str,
    label: str,
    doc: str = "",
    roles: Sequence[Mapping[str, Any]] | None = None,
    is_person: bool = False,
    containing_entities: Sequence[str] = (),
    *,
    is_root: bool = False,
    takes_partial_inputs: bool | None = None,
) -> Entity:
    """Build the person entity, a root entity or, by default, a group entity.

    ``is_person`` returns an ``Entity``. ``is_root`` returns a
    :class:`.RootEntity`: a population of its own, with no members, so no
    roles or containing entities. Otherwise return a ``GroupEntity``, a group
    of persons; ``roles`` and ``containing_entities`` are passed only to it.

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
            # Every group entity is built with its roles.
            cast("Sequence[Mapping[str, Any]]", roles),
            containing_entities=containing_entities,
        )
    if takes_partial_inputs:
        entity.takes_partial_inputs = True
    return entity
