"""The ``MemoryConfigWarning`` warning, which core no longer gives. Deprecated."""

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)


@deprecated(
    "policyengine_core.warnings.MemoryConfigWarning is deprecated and will be "
    "removed in a later release. It has no replacement.",
    category=CoreDeprecationWarning,
)
class MemoryConfigWarning(UserWarning):
    """The warning ``MemoryConfig`` gave before it was deprecated.

    ``MemoryConfig`` now gives a ``CoreDeprecationWarning``.
    """
