"""The package being checked, and how its classes are based on core's."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.core_names import (
    CORE_PACKAGE,
    CoreNames,
    in_core,
    is_core_class,
)
from policyengine_core.tools._usage_check.source import (
    Kind,
    Module,
    Scope,
    SourceError,
    import_root,
    is_private,
    module_name,
    python_files,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.tools._usage_check.follow import Sources


def is_test_file(file: Path) -> bool:
    """Whether a path inside the package is a test, or a file that only tests use."""
    return (
        "tests" in file.parent.parts
        or file.name.startswith("test_")
        or file.name == "conftest.py"
    )


@dataclass(eq=False)
class Package:
    """The files being checked, and the core that they are checked against."""

    core: CoreNames
    modules: list[Module]

    @classmethod
    def read(cls, folder: Path, core: CoreNames, *, include_tests: bool) -> Package:
        """Read a folder's files. A test is read only if asked, or to follow a name."""
        path = Path(folder.name if folder.is_absolute() else folder)
        folder = folder.resolve()
        if not folder.is_dir():
            message = f"{path} isn't a folder"
            raise SourceError(message)
        root = import_root(folder)
        chosen = []
        for file in python_files(folder):
            inside = file.relative_to(folder)
            entry = (module_name(file, root), file, (path / inside).as_posix())
            core.sources.add(*entry)
            if include_tests or not is_test_file(inside):
                chosen.append(entry)
        if not chosen:
            message = f"{path} holds no Python file to check"
            raise SourceError(message)
        if any(in_core(name) for name, *_ in chosen):
            message = f"{path} is {CORE_PACKAGE}'s own code"
            raise SourceError(message)
        return cls(core, [core.sources.read(*entry) for entry in chosen])

    @property
    def sources(self) -> Sources:
        """The package's files and core's."""
        return self.core.sources

    def scopes(self) -> Iterator[Scope]:
        """Yield each module, and each class, function and expression inside it."""
        for module in self.modules:
            yield from module.scope.walk()

    @cached_property
    def classes(self) -> list[Scope]:
        """Every class of the package."""
        return [scope for scope in self.scopes() if scope.kind is Kind.CLASS]

    @cached_property
    def _orders(self) -> dict[Scope, list[list[Scope]]]:
        """The lookup orders that each class is part of: its own and its subclasses'."""
        found: dict[Scope, list[list[Scope]]] = defaultdict(list)
        for class_scope in self.classes:
            order = self.sources.lookup_order(class_scope)
            for each in order:
                if not is_core_class(each):
                    found[each].append(order)
        return found

    def core_classes_after(self, class_scope: Scope) -> list[Scope]:
        """Return core's classes in which Python looks after a package's class.

        They are its bases, and for a class that only adds methods to others (a
        mixin), those that follow it in the classes that list it as a base.
        """
        found = {
            each: None
            for order in self._orders[class_scope]
            for each in order[order.index(class_scope) + 1 :]
            if is_core_class(each)
        }
        return list(found) or self._joined_when_run(class_scope)

    def _joined_when_run(self, class_scope: Scope) -> list[Scope]:
        """Return the core class that a class is joined to while the package runs.

        ``type(name, (Mixin, type(system)), {})`` makes such a class. The files don't
        name core's class then, but the mixin's ``super().<name>`` calls tell it when
        only one of core's public classes, or those based on it, has all the names.
        """
        called = {
            use.member
            for scope in class_scope.walk()
            for use in scope.uses
            if use.is_on_super and scope.class_around is class_scope
        }
        called -= set(dir(object))
        if not called or not self.sources.has_unknown_base(class_scope):
            return []
        orders = [self.sources.lookup_order(each) for each in self.core.public_classes]
        fitting = [order for order in orders if called <= self._methods(order)]
        first = {order[0] for order in fitting}
        lowest = [order for order in fitting if first.isdisjoint(order[1:])]
        return lowest[0] if len(lowest) == 1 else []

    def _methods(self, classes: list[Scope]) -> set[str]:
        return {name for each in classes for name in self.sources.members(each).methods}

    def defines(self, classes: list[Scope], name: str) -> bool:
        """Whether one of the classes defines a member itself."""
        return any(name in self.sources.members(each).names for each in classes)

    def passes_on(self, class_scope: Scope, name: str) -> bool:
        """Whether a class's method calls the next class's method of the same name."""
        return any(
            use.is_on_super and use.member == name
            for method in class_scope.inner
            if method.name == f"{class_scope.name}.{name}"
            for scope in method.walk()
            for use in scope.uses
        )

    @cached_property
    def own_private_members(self) -> frozenset[str]:
        """Core's private names that classes of the package define for themselves."""
        own: set[str] = set()
        for class_scope in self.classes:
            names = set(filter(is_private, self.sources.members(class_scope).names))
            names &= self.core.private_members
            if names:
                after = self.core_classes_after(class_scope)
                own |= {
                    name
                    for name in names
                    if not self.defines(after, name)
                    and not self.passes_on(class_scope, name)
                }
        return frozenset(own)
