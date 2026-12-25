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
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    Instance,
    OtherObject,
    UnknownObject,
)
from policyengine_core.tools._usage_check.source import (
    Kind,
    Module,
    Scope,
    SourceError,
    module_name,
    outermost_package,
    python_files,
)

if TYPE_CHECKING:
    import ast
    from collections.abc import Iterable, Iterator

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
    """The files being checked, and the code that tells what their names stand for."""

    core: CoreNames
    # The files whose uses of core are reported.
    checked: list[Module]
    # The rest of the package that they are in, without its tests.
    others: list[Module]
    # The files that only tests use.
    tests: frozenset[Module]

    @classmethod
    def read(cls, folder: Path, core: CoreNames, *, include_tests: bool) -> Package:
        """Read a folder's files, and those of the package that the folder is in.

        A test is read only if asked, or to follow a name that is imported from it.
        """
        path = Path(folder.name if folder.is_absolute() else folder)
        folder = folder.resolve()
        if not folder.is_dir():
            message = f"{path} isn't a folder"
            raise SourceError(message)
        package = outermost_package(folder)
        root = folder if package is None else package.parent
        checked, others, tests = [], [], []
        for file in python_files(package or folder):
            is_test = is_test_file(file.relative_to(package or folder))
            is_inside = file.is_relative_to(folder)
            printed = (
                path / file.relative_to(folder) if is_inside else file.relative_to(root)
            )
            name = module_name(file, root)
            entry = (name, file, printed.as_posix())
            core.sources.add(*entry)
            if is_inside and (include_tests or not is_test):
                checked.append(entry)
                if is_test:
                    tests.append(entry)
            elif not is_test and not in_core(name):
                others.append(entry)
        if not checked:
            outside = "" if include_tests else " outside the tests"
            message = f"{path} holds no Python file to check{outside}"
            raise SourceError(message)
        if any(in_core(name) for name, *_ in checked):
            message = f"{path} is {CORE_PACKAGE}'s own code"
            raise SourceError(message)
        read = core.sources.read
        return cls(
            core,
            checked=[read(*entry) for entry in checked],
            others=[read(*entry) for entry in others],
            tests=frozenset(read(*entry) for entry in tests),
        )

    @property
    def sources(self) -> Sources:
        """The package's files and core's."""
        return self.core.sources

    def scopes(self) -> Iterator[Scope]:
        """Yield each module that is checked, and what it holds at any depth."""
        for module in self.checked:
            yield from module.scope.walk()

    @cached_property
    def _classes(self) -> list[Scope]:
        """Every class of the package, also outside the files that are checked."""
        return [
            scope
            for module in (*self.checked, *self.others)
            for scope in module.scope.walk()
            if scope.kind is Kind.CLASS
        ]

    @cached_property
    def _all_orders(self) -> dict[Scope, list[list[Scope]]]:
        """The lookup orders that each class is part of: its own and its subclasses'."""
        found: dict[Scope, list[list[Scope]]] = defaultdict(list)
        for class_scope in self._classes:
            order = self.sources.lookup_order(class_scope)
            for each in order:
                if not is_core_class(each):
                    found[each].append(order)
        return found

    def _orders(self, class_scope: Scope) -> list[list[Scope]]:
        """Return the lookup orders that a class is part of.

        What a test's class is based on tells nothing about the package's own classes.
        """
        orders = self._all_orders[class_scope]
        if class_scope.module in self.tests:
            return orders
        return [order for order in orders if order[0].module not in self.tests]

    def core_orders_after(self, class_scope: Scope) -> list[list[Scope]]:
        """Return core's classes in which Python looks after a package's class.

        They are its bases, and for a class that only adds methods to others (a
        mixin), those that follow it in each class that lists it as a base.
        """
        orders = [
            list(filter(is_core_class, order[order.index(class_scope) + 1 :]))
            for order in self._orders(class_scope)
        ]
        return list(filter(None, orders)) or [self._joined_when_run(class_scope)]

    def core_classes_after(self, class_scope: Scope) -> set[Scope]:
        """Return every class in ``core_orders_after``."""
        return {each for order in self.core_orders_after(class_scope) for each in order}

    def _joined_when_run(self, class_scope: Scope) -> list[Scope]:
        """Return the core class that a class is joined to while the package runs.

        ``type(name, (Mixin, type(system)), {})`` makes such a class. The files don't
        name core's class then, but the mixin's ``super().<name>`` calls tell it when
        only one of core's public classes, or those based on it, has all the names.
        """
        own_bases = self.sources.lookup_order(class_scope)[1:]
        called = {
            name
            for scope in class_scope.walk()
            if scope.class_around is class_scope
            for use in scope.uses
            if use.is_on_super
            for name in self.sources.names_given(use, scope)
            if not hasattr(object, name) and not self.defines(own_bases, name)
        }
        if not called or not self._may_be_joined(class_scope):
            return []
        orders = [self.sources.lookup_order(each) for each in self.core.public_classes]
        fitting = [order for order in orders if called <= self._methods(order)]
        first = {order[0] for order in fitting}
        lowest = [order for order in fitting if first.isdisjoint(order[1:])]
        return lowest[0] if len(lowest) == 1 else []

    def _may_be_joined(self, class_scope: Scope) -> bool:
        """Whether the files leave open what comes after a class in a lookup order.

        They don't where every class that lists it also has another library's base.
        """
        for order in self._orders(class_scope):
            is_a_base = len(self._orders(order[0])) > 1
            bases = [base for each in order for base in self.sources.bases(each)]
            if any(isinstance(base, UnknownObject) for base in bases):
                return True
            if not is_a_base and not any(
                isinstance(base, OtherObject) for base in bases
            ):
                return True
        return False

    def _methods(self, classes: Iterable[Scope]) -> set[str]:
        return {name for each in classes for name in self.sources.members(each).methods}

    def defines(self, classes: Iterable[Scope], name: str) -> bool:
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

    def owns(self, name: str, module: Module) -> bool:
        """Whether a private name of core's can be the package's own in one file.

        It can when one of the package's classes defines the name for itself. A class
        of the tests, such as a stand-in for a simulation, counts in its own file only.
        """
        return any(
            each is module or each not in self.tests
            for each in self._owners.get(name, ())
        )

    @cached_property
    def _owners(self) -> dict[str, set[Module]]:
        """The modules that give their own objects each private name of core's.

        A class of the package defines it, or a function sets it on such an object.
        """
        found: dict[str, set[Module]] = defaultdict(set)
        for class_scope in self._classes:
            names = self.sources.members(class_scope).names & self.core.private_members
            after = self.core_classes_after(class_scope) if names else set()
            for name in names:
                if not self.defines(after, name) and not self.passes_on(
                    class_scope, name
                ):
                    found[name].add(class_scope.module)
        for module in (*self.checked, *self.others):
            for scope in module.scope.walk():
                for use in scope.uses:
                    names = (
                        self.sources.names_given(use, scope) if use.changes else set()
                    )
                    names &= self.core.private_members
                    if names and self._is_own(use.holder, scope):
                        for name in names:
                            found[name].add(module)
        return found

    def _is_own(self, holder: ast.expr, scope: Scope) -> bool:
        """Whether the files tell that an object has nothing of core's."""
        return all(
            isinstance(meaning, (ClassObject, Instance))
            and not is_core_class(meaning.scope)
            and not self.core_classes_after(meaning.scope)
            for meaning in self.sources.meanings(holder, scope)
        )
