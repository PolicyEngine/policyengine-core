"""A helper meant to build a simulation of people spread at random among groups.

``make_simulation`` fails today: without a ``situation`` it raises
``AttributeError`` because the simulation has no ``persons`` attribute, and with
one it raises ``AttributeError`` because a population has no ``is_person``
attribute. It is deprecated, with no replacement.
"""

import random

import numpy as np

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.simulations import Simulation


@deprecated(
    "policyengine_core.scripts.simulation_generator.make_simulation is deprecated and "
    "will be removed in a later release. It has no replacement.",
    category=CoreDeprecationWarning,
)
def make_simulation(tax_benefit_system, nb_persons, nb_groups, **kwargs):
    """Generate a simulation containing nb_persons persons spread in nb_groups groups.

    It fails today with ``AttributeError``, as the module docstring describes.

    Example:
    >>> from policyengine_core.scripts.simulation_generator import make_simulation
    >>> from openfisca_france import CountryTaxBenefitSystem
    >>> tbs = CountryTaxBenefitSystem()
    >>> # Create a simulation with 400 persons, spread among 100 families
    >>> simulation = make_simulation(tbs, 400, 100)
    >>> simulation.calculate('revenu_disponible', 2017)

    """
    simulation = Simulation(tax_benefit_system=tax_benefit_system, **kwargs)
    simulation.persons.ids = np.arange(nb_persons)
    simulation.persons.count = nb_persons
    adults = [0, *sorted(random.sample(range(1, nb_persons), nb_groups - 1))]

    members_entity_id = np.empty(nb_persons, dtype=int)

    # A legacy role is an index that every person within an entity has. For instance,
    # the 'demandeur' has legacy role 0, the 'conjoint' 1, the first 'child' 2, the
    # second 3, etc.
    members_legacy_role = np.empty(nb_persons, dtype=int)

    id_group = -1
    for id_person in range(nb_persons):
        if id_person in adults:
            id_group += 1
            legacy_role = 0
        else:
            legacy_role = 2 if legacy_role == 0 else legacy_role + 1
        members_legacy_role[id_person] = legacy_role
        members_entity_id[id_person] = id_group

    for entity in simulation.populations.values():
        if not entity.is_person:
            entity.members_entity_id = members_entity_id
            entity.count = nb_groups
            entity.members_role = np.where(
                members_legacy_role == 0,
                entity.flattened_roles[0],
                entity.flattened_roles[-1],
            )
    return simulation
