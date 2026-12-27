"""Find the person, group and root entities among a tax-benefit system's own."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.entities import Entity


def _is_root(entity: Entity) -> bool:
    # A country package's own entity class may not define ``is_root``.
    return getattr(entity, "is_root", False)


def _only_person_entity(entities: Iterable[Entity]) -> Entity:
    """Return the person entity, of which a system has exactly one.

    Raises:
        ValueError: if none or several are declared, naming them.

    """
    persons = [entity for entity in entities if entity.is_person]
    if len(persons) != 1:
        names = ", ".join(entity.key for entity in persons) or "none"
        message = (
            f"A tax-benefit system has exactly one person entity, but "
            f"{len(persons)} are declared ({names}). Declare a group of "
            "persons with roles, and a population without members (firms, "
            "say) as a root entity: build_entity(..., is_root=True)."
        )
        raise ValueError(message)
    return persons[0]


def _root_entities(entities: Iterable[Entity]) -> list[Entity]:
    """List the root entities (see ``RootEntity``).

    They are populations of their own, with no members: neither the person
    entity nor groups of persons.
    """
    return [entity for entity in entities if _is_root(entity)]


def _group_entities(entities: Iterable[Entity]) -> list[Entity]:
    """List the groups of persons."""
    return [
        entity for entity in entities if not entity.is_person and not _is_root(entity)
    ]
