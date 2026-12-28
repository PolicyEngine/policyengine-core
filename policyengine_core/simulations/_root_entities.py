"""Which entities a simulation counts as its own, for its parts."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


def _root_entity_keys(system: "TaxBenefitSystem | None") -> set:
    # Keys of the system's root entities (see ``RootEntity``): none for a
    # system pickled by an earlier core, or for no system.
    return set(getattr(system, "root_entity_keys", None) or ())


def _own_entities(system: "TaxBenefitSystem") -> dict:
    # The system's person, group and root entities, by key.
    return {
        entity.key: entity
        for entity in [
            system.person_entity,
            *system.group_entities,
            *getattr(system, "root_entities", ()),
        ]
    }
