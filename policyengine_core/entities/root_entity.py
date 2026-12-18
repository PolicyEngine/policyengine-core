"""Root entities: populations of their own, with no members."""

from policyengine_core.entities.entity import Entity


class RootEntity(Entity):
    """An entity whose population stands on its own, with no members.

    A root entity is neither the person entity nor a group of persons: its
    population (a :class:`.RootPopulation`) has its own count, ids and
    inputs, and no person belongs to it. A firm, with its own weights and
    records, is one. Values do not map or project between a root population
    and any other population.

    Build one with ``build_entity(..., is_root=True)``.
    """

    takes_partial_inputs = True

    def __init__(self, key: str, plural: str, label: str, doc: str) -> None:
        """Build the root entity ``key``, with no roles."""
        super().__init__(key, plural, label, doc)
        self.is_person = False
        self.is_root = True
