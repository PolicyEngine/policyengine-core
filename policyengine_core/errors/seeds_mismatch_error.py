"""The error raised when seeds do not fit the simulation given them."""


class SeedsMismatchError(ValueError):
    """Seeds do not fit the simulation given them.

    Raised by ``Simulation.attach_seeds`` when an entity's ID array differs
    from the one saved with the seeds, element by element, or an entity is
    in one and not the other, or a group entity's members or their roles
    differ (``entity`` names it); when the digest of the simulation's
    current-law parameter tree differs from the one saved; or when a saved
    array's length differs from its variable's entity here, a saved Enum
    value names a member, or holds a position, the variable's Enum class
    here does not have, or the variable is an Enum in one and not the other
    (``variable`` names it). Nothing is attached. Callers that pair
    simulation runs catch it and run without the seeds.
    """

    def __init__(
        self,
        message: str,
        entity: str | None = None,
        variable: str | None = None,
    ) -> None:
        """Keep the entity or variable that does not fit, if any."""
        super().__init__(message)
        self.entity = entity
        self.variable = variable
