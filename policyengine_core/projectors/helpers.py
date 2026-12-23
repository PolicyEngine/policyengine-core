from policyengine_core import projectors


def projectable(function):
    """Decorator to indicate that when called on a projector, the outcome of the
    function must be projected.
    For instance person.household.sum(...) must be projected on person, while it would
    not make sense for person.household.get_holder.
    """
    function.projectable = True
    return function


def get_projector_from_shortcut(population, shortcut, parent=None):
    # A root population has no members, so nothing projects from it, and
    # people (or groups) cannot reach it either.
    populations = getattr(population.simulation, "populations", None) or {}
    target = populations.get(shortcut)
    source_is_root = getattr(population.entity, "is_root", False)
    if target is not None and (
        source_is_root or getattr(target.entity, "is_root", False)
    ):
        source, other = population.entity.key, target.entity.key
        root = source if source_is_root else other
        message = (
            f"A {root} has no members, so values do not project between "
            f"{source} and {other}: {source}.{shortcut} is not available."
        )
        raise AttributeError(message)
    if source_is_root:
        return None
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
