"""Find the projector an attribute name refers to, and mark projectable methods."""

from typing import TYPE_CHECKING

from policyengine_core import projectors

if TYPE_CHECKING:
    from policyengine_core.projectors.projector import Projector


def projectable(function):
    """Mark ``function`` so that its outcome is projected when called on a projector.

    This decorator sets ``function.projectable`` and returns ``function``. For
    instance ``person.household.sum(...)`` must be projected on person, while it
    would not make sense for ``person.household.get_holder``.
    """
    function.projectable = True
    return function


def get_projector_from_shortcut(
    population, shortcut: str, parent: "Projector | None" = None
) -> "Projector | None":
    """Return the projector the attribute name ``shortcut`` names on ``population``.

    For a person population, ``shortcut`` may be the key of a population of the
    simulation (``person.household``): the projector gives each person their
    group's value. For a group population, it may be ``"first_person"`` or the
    key of a role with at most one member, and the projector gives each group
    the value of that member; or the key of an entity that contains the group,
    and the projector gives each group the containing entity's value of its
    first member. ``parent`` is the projector the new one is reached from, if
    any. Any other name returns ``None``.
    """
    if population.entity.is_person:
        if shortcut in population.simulation.populations:
            entity_2 = population.simulation.populations[shortcut]
            return projectors.EntityToPersonProjector(entity_2, parent)
    else:
        if shortcut == "first_person":
            return projectors.FirstPersonToEntityProjector(population, parent)
        role = next(
            (
                role
                for role in population.entity.flattened_roles
                if (role.max == 1) and (role.key == shortcut)
            ),
            None,
        )
        if role:
            return projectors.UniqueRoleToEntityProjector(population, role, parent)
        if shortcut in population.entity.containing_entities:
            return getattr(
                projectors.FirstPersonToEntityProjector(population, parent),
                shortcut,
            )
    return None
