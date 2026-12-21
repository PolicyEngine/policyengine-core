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
