"""The names that the installed policyengine-core defines."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core._public_names import deprecated_names, read_public_names
from policyengine_core.tools._usage_check.deprecated import (
    DeprecatedNames,
    Member,
    watched,
)
from policyengine_core.tools._usage_check.files import module_name, python_files
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    Instance,
    Sources,
)
from policyengine_core.tools._usage_check.source import (
    CORE_PACKAGE,
    Kind,
    Parameter,
    Scope,
    is_private,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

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
    # The members of its public classes that are marked @internal, by their names.
    internal_members: Mapping[str, Collection[Member]]
    # What it has deprecated.
    deprecated: DeprecatedNames
    # The full names of its modules.
    modules: tuple[str, ...]

    @classmethod
    def installed(cls) -> CoreNames:
        """Read the public and deprecated names and the files of the installed core."""
        sources = Sources()
        folder = Path(__file__).resolve().parents[2]
        modules = []
        for file in python_files(folder):
            name = module_name(file, folder.parent)
            printed_path = file.relative_to(folder.parent).as_posix()
            sources.add(name, file, printed_path, is_example=not in_core(name))
            if in_core(name) and not name.startswith(COMMANDS):
                modules.append(name)
        text = deprecated_names.RECORD_FILE.read_text(encoding="utf-8")
        record = deprecated_names.read_record(text)
        internal_members = _internal_members(sources)
        deprecated = watched(record.values(), sources)
        sources.watched = replace(
            deprecated, members=deprecated.members | internal_members.keys()
        )
        import_paths = deprecated_names.read_import_paths(text)
        defined, set_on_objects = _private_members(sources, modules)
        return cls(
            sources,
            tuple(_public_classes(sources)),
            private_members=frozenset(defined | set_on_objects),
            set_from_outside=frozenset(set_on_objects - defined),
            internal_members=internal_members,
            deprecated=DeprecatedNames(sources, record, import_paths),
            modules=tuple(modules),
        )

    @cached_property
    def names_of_objects(self) -> dict[str, set[Scope]]:
        """The classes of the objects that core's own functions take under each name.

        Core annotates its parameters, so ``parameters`` is a ``ParameterNode``. A
        package calls its objects by the names that core's public functions use. A
        private class counts only where no public one has the name: it can be a part
        that a public class is made of.
        """
        found: dict[str, set[Scope]] = defaultdict(set)
        for name in self.modules:
            module = self.sources.module(name)
            for scope in module.scope.walk() if module else ():
                if any(map(is_private, scope.name.split("."))):
                    continue
                for parameter, bindings in scope.bindings.items():
                    if any(
                        isinstance(each, Parameter) and each.annotation is not None
                        for each in bindings
                    ):
                        meanings = self.sources.meanings(
                            ast.Name(parameter, ast.Load()), scope
                        )
                        found[parameter] |= {
                            each.scope
                            for each in meanings
                            if isinstance(each, Instance)
                        }
        public = set(self.public_classes)
        return {name: each & public or each for name, each in found.items()}


def _public_classes(sources: Sources) -> list[Scope]:
    """Return the class behind each name in core's record of its public names."""
    found: dict[Scope, None] = {}
    for module, names in read_public_names()["modules"].items():
        for name in names:
            for meaning in sources.member(module, name):
                if isinstance(meaning, ClassObject) and is_core_class(meaning.scope):
                    found[meaning.scope] = None
    return sorted(found, key=lambda scope: (scope.name, scope.module.name))


def _internal_members(sources: Sources) -> dict[str, set[Member]]:
    """Return the members that core's record of public names has as core-internal."""
    snapshot = read_public_names()
    found: dict[str, set[Member]] = defaultdict(set)
    for module, names in snapshot["modules"].items():
        for class_name in snapshot["core_internal"].keys() & set(names):
            for meaning in sources.member(module, class_name):
                if isinstance(meaning, ClassObject) and is_core_class(meaning.scope):
                    for name in snapshot["core_internal"][class_name]:
                        found[name].add(Member(meaning.scope, name))
    return found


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
