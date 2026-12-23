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
        # Every group entity is built with its roles.
        cast("Sequence[Mapping[str, Any]]", roles),
        containing_entities=containing_entities,
    )
