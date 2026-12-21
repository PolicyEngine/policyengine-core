"""Write the snapshot of core's public names: make public-names.

The interface only: the next commit collects the names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import types

CORE_PACKAGE = "policyengine_core"


def in_package(module_name: str | None, package: str = CORE_PACKAGE) -> bool:
    """Say whether a module name is ``package`` or one of its submodules."""
    if not module_name:
        return False
    return module_name == package or module_name.startswith(f"{package}.")


def module_names(module: types.ModuleType, package: str = CORE_PACKAGE) -> list[str]:
    """Return a public module's names, sorted."""
    del module, package
    return []


def class_members(cls: type, package: str = CORE_PACKAGE) -> list[str]:
    """Return a class's public members, sorted."""
    del cls, package
    return []


def differences(recorded: dict, current: dict) -> list[str]:
    """Return one line for each public name the two snapshots don't share."""
    del recorded, current
    return []
