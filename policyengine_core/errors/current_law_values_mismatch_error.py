"""The ``CurrentLawValuesMismatchError`` exception.

It is raised for current-law values that do not fit the simulation given them.
"""

from typing import Optional


class CurrentLawValuesMismatchError(ValueError):
    """Supplied current-law values do not fit the simulation given them.

    Raised by ``Simulation.supply_current_law_values`` (and so by
    ``Simulation(..., current_law_values=...)``) when an entity's ID array
    differs from the one saved with the values, element by element, or an
    entity is in one and not the other (``entity`` names it); or when an
    array's length differs from its variable's entity's ID array, a saved
    Enum value names a member, or holds a position, the variable's Enum class
    in the current-law system does not have, or the variable is an Enum in
    one and not the other (``variable`` names it). Callers that pair
    simulation runs catch it and run without the values.
    """

    def __init__(
        self,
        message: str,
        entity: str | None = None,
        variable: str | None = None,
    ) -> None:
        """Store the message, and the name of the entity or variable at fault."""
        super().__init__(message)
        self.entity = entity
        self.variable = variable
