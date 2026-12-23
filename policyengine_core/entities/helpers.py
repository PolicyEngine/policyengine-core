"""The ``build_entity`` function, which makes a person entity or a group entity."""

from typing import List, Union

from policyengine_core import entities
from policyengine_core.entities.entity import Entity


def build_entity(
    key: str,
    plural: str,
    label: str,
    doc: str = "",
    roles: list | None = None,
    is_person: bool = False,
    containing_entities: list[str] = (),
) -> Entity:
    """Return an ``Entity`` if ``is_person`` is true, else a ``GroupEntity``.

    ``roles`` and ``containing_entities`` are passed only to the ``GroupEntity``.
    """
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
