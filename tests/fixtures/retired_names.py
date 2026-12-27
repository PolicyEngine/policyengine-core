"""Filters for the warnings of retired names that existing tests still use.

Pass one to ``pytest.mark.filterwarnings``. Each names one retired name, so
pytest.ini still turns core's own use of any other deprecated name into an
error.
"""

#: For tests that give a simulation a ``MemoryConfig``.
ALLOW_MEMORY_CONFIG = (
    r"ignore:policyengine_core\.experimental\.MemoryConfig is deprecated"
    ":policyengine_core.CoreDeprecationWarning"
)

#: For tests in which core itself builds a ``LinearAverageRateTaxScale``: those
#: that call ``MarginalRateTaxScale.to_average``, or read a parameter scale
#: whose brackets have an ``average_rate``.
ALLOW_LINEAR_AVERAGE_SCALE = (
    r"ignore:policyengine_core\.taxscales\.LinearAverageRateTaxScale is deprecated"
    ":policyengine_core.CoreDeprecationWarning"
)
