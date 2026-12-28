"""Populations of persons and of group entities, and the projectors they use.

Also exports ``ADD`` and ``DIVIDE``, the ``options`` a formula passes to a
population call to sum a variable over a period or divide a yearly value.
"""

from policyengine_core.projectors import (
    EntityToPersonProjector,
    FirstPersonToEntityProjector,
    Projector,
    UniqueRoleToEntityProjector,
)
from policyengine_core.projectors.helpers import (
    get_projector_from_shortcut,
    projectable,
)

from .config import ADD, DIVIDE
from .group_population import GroupPopulation
from .population import Population
from .root_population import RootPopulation as RootPopulation
