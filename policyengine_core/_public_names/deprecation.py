"""Core's one way to deprecate a name.

The interface only: the next commit warns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import deprecated

if TYPE_CHECKING:
    from policyengine_core._public_names.deprecated_names import DeprecatedName

__all__ = [
    "CoreDeprecationWarning",
    "deprecated",
    "deprecated_names",
    "deprecation_message",
    "warn_deprecated",
]


class CoreDeprecationWarning(DeprecationWarning):
    """A name of policyengine-core that a later release removes."""


def deprecated_names() -> dict[str, DeprecatedName]:
    """Return the record of deprecated names."""
    return {}


def deprecation_message(name: str) -> str:
    """Return the warning's message for a recorded name."""
    del name
    return ""


def warn_deprecated(name: str, stacklevel: int = 2) -> None:
    """Warn that a recorded name is deprecated."""
    del name, stacklevel
