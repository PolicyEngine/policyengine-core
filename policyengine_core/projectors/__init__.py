"""Projectors, which map values calculated for one population onto a related one.

For instance, ``person.household("rent", period)`` calculates ``rent`` for each
household, and a projector gives every person their household's value.
"""

from .entity_to_person_projector import EntityToPersonProjector
from .first_person_to_entity_projector import FirstPersonToEntityProjector
from .helpers import get_projector_from_shortcut, projectable
from .projector import Projector
from .unique_role_to_entity_projector import UniqueRoleToEntityProjector
