"""Find a tax-benefit system's person, group and root entities, and populate them."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from policyengine_core.populations import GroupPopulation, Population, RootPopulation

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.entities import Entity, GroupEntity
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )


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


def _new_populations(system: TaxBenefitSystem) -> dict[str, Population]:
    """Return new populations of the system's entities, by entity key."""
    person = system.person_entity
    members = Population(person)
    populations: dict[str, Population] = {person.key: members}

    for entity in system.group_entities:
        # Every entity that is neither the person nor a root is a GroupEntity.
        populations[entity.key] = GroupPopulation(cast("GroupEntity", entity), members)

    # Each root entity's population has no records until a situation or
    # dataset gives it some.
    for entity in getattr(system, "root_entities", ()):
        populations[entity.key] = RootPopulation(entity)

    return populations
