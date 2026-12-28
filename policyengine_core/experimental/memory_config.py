import warnings
from typing import List

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.warnings import MemoryConfigWarning


@deprecated(
    "policyengine_core.experimental.MemoryConfig is deprecated and will be removed "
    "in a later release. It has no replacement.",
    category=CoreDeprecationWarning,
)
class MemoryConfig:
    def __init__(
        self,
        max_memory_occupation: float,
        priority_variables: list[str] = None,
        variables_to_drop: list[str] = None,
    ):
        message = [
            "Memory configuration is a feature that is still currently under experimentation.",
            "You are very welcome to use it and send us precious feedback,",
            "but keep in mind that the way it is used might change without any major version bump.",
        ]
        warnings.warn(" ".join(message), MemoryConfigWarning)

        self.max_memory_occupation = float(max_memory_occupation)
        if self.max_memory_occupation > 1:
            raise ValueError("max_memory_occupation must be <= 1")
        self.max_memory_occupation_pc = self.max_memory_occupation * 100
        self.priority_variables = (
            set(priority_variables) if priority_variables else set()
        )
        self.variables_to_drop = set(variables_to_drop) if variables_to_drop else set()
