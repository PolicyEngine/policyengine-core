"""The names that the installed policyengine-core defines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from policyengine_core._public_names import read_public_names
from policyengine_core.tools._usage_check.files import module_name, python_files
from policyengine_core.tools._usage_check.follow import ClassObject, Sources
from policyengine_core.tools._usage_check.source import (
    CORE_PACKAGE,
    Kind,
    Scope,
    is_private,
)

# The code of core's commands, such as this one. A package is never given its objects.
COMMANDS = f"{CORE_PACKAGE}.tools._"
# Core's example country and its extension use core as any country package does.
EXAMPLE_PACKAGES = (
    f"{CORE_PACKAGE}.country_template",
    f"{CORE_PACKAGE}.extension_template",
)


def in_core(module: str) -> bool:
    """Whether a module is core's own, and not its example country's."""
    return _is_inside(module, CORE_PACKAGE) and not any(
        _is_inside(module, example) for example in EXAMPLE_PACKAGES
    )


def _is_inside(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def is_core_class(scope: Scope) -> bool:
    """Whether a class is one of core's."""
    return in_core(scope.module.name)


@dataclass(frozen=True)
class CoreNames:
    """What the installed core defines, read from its files."""

    # Core's files, which those of the package being checked are added to.
    sources: Sources
    # Its public classes, in the order of their names.
    public_classes: tuple[Scope, ...]
    # The names starting with an underscore that its objects have.
    private_members: frozenset[str]
    # Those of them that none of its classes defines: functions set them on an object
    # that they are given.
    set_from_outside: frozenset[str]

    @classmethod
    def installed(cls) -> CoreNames:
        """Read the public names and the files of the core that is installed."""
        sources = Sources()
        folder = Path(__file__).resolve().parents[2]
        modules = []
        for file in python_files(folder):
            name = module_name(file, folder.parent)
            printed_path = file.relative_to(folder.parent).as_posix()
            sources.add(name, file, printed_path, is_example=not in_core(name))
            if in_core(name) and not name.startswith(COMMANDS):
                modules.append(name)
        defined, set_on_objects = _private_members(sources, modules)
        return cls(
            sources,
            tuple(_public_classes(sources)),
            private_members=frozenset(defined | set_on_objects),
            set_from_outside=frozenset(set_on_objects - defined),
        )


def _public_classes(sources: Sources) -> list[Scope]:
    """Return the class behind each name in core's record of its public names."""
    found: dict[Scope, None] = {}
    for module, names in read_public_names()["modules"].items():
        for name in names:
            for meaning in sources.member(module, name):
                if isinstance(meaning, ClassObject) and is_core_class(meaning.scope):
                    found[meaning.scope] = None
    return sorted(found, key=lambda scope: (scope.name, scope.module.name))


def _private_members(sources: Sources, modules: list[str]) -> tuple[set[str], set[str]]:
    """Return the private names that core's classes define, and those set on objects."""
    defined: set[str] = set()
    set_on_objects: set[str] = set()
    for name in modules:
        module = sources.module(name)
        for scope in module.scope.walk() if module else ():
            if scope.kind is Kind.CLASS:
                defined |= sources.members(scope).names
            for use in scope.uses:
                if use.changes:
                    set_on_objects |= sources.names_given(use, scope)
    return set(filter(is_private, defined)), set(filter(is_private, set_on_objects))
