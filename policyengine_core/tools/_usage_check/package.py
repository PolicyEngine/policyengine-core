"""The package being checked, and how its classes are based on core's."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from policyengine_core.tools._rules.include import NoFilesError
from policyengine_core.tools._usage_check.core_names import (
    CORE_PACKAGE,
    CoreNames,
    in_core,
    is_core_class,
)
from policyengine_core.tools._usage_check.files import (
    SourceError,
    files_ending,
    module_name,
    outermost_package,
    python_files,
)
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    Instance,
    Meaning,
    ModuleObject,
    OtherObject,
    Place,
    UnknownObject,
)
from policyengine_core.tools._usage_check.source import Kind, Module, Scope

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from policyengine_core.tools._usage_check.follow import Sources


PARAMETER_FILES = (".yaml", ".yml")
# What an object that the files don't tell can be, beside those of core's classes.
OTHER_OBJECTS = (dict, list, set, str, np.ndarray, pd.DataFrame, pd.Series)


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
    # The checked files that can hold parameters, each with its path as the command
    # prints it.
    parameter_files: list[tuple[Path, str]]

    @classmethod
    def read(
        cls,
        folder: Path,
        core: CoreNames,
        *,
        include_tests: bool,
        printed_as: Path | None = None,
    ) -> Package:
        """Read a folder's files, and those of the package that the folder is in.

        A test is read only if asked, or to follow a name that is imported from it.
        ``printed_as`` starts the path of each file in the folder. When left out, it is
        the folder as given, or an absolute folder's name.
        """
        path = printed_as or Path(folder.name if folder.is_absolute() else folder)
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
        parameter_files = [
            (file, (path / file.relative_to(folder)).as_posix())
            for file in files_ending(folder, PARAMETER_FILES)
            if include_tests or not is_test_file(file.relative_to(package or folder))
        ]
        if not (checked or parameter_files):
            outside = "" if include_tests else " outside the tests"
            message = f"{path} holds no Python or parameter file to check{outside}"
            raise NoFilesError(message)
        if any(in_core(name) for name, *_ in checked):
            message = f"{path} is {CORE_PACKAGE}'s own code"
            raise SourceError(message)
        read = core.sources.read
        return cls(
            core,
            checked=[read(*entry) for entry in checked],
            others=[read(*entry) for entry in others],
            tests=frozenset(read(*entry) for entry in tests),
            parameter_files=parameter_files,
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
    def defines_a_system(self) -> bool:
        """Whether the package defines a country's tax-benefit system.

        Core's ``Reform`` is based on its system, but changes another one.
        """
        return any(
            "TaxBenefitSystem" in names and "Reform" not in names
            for class_scope in self._classes
            if class_scope.module not in self.tests
            for order in [self.sources.lookup_order(class_scope)]
            for names in [{each.name for each in order if is_core_class(each)}]
        )

    def places_read_from(
        self, core_module: str, module: Module, before: frozenset[str] = frozenset()
    ) -> set[Place]:
        """Return the names that a file reads from one of core's modules.

        They are read from the module by name, or handed over by a star import of it.
        A module inside it stands for the names that the file reads from that one.
        """
        found = set()
        before |= {core_module}
        for name in self._names_read_from(core_module, module):
            place = Place(core_module, name)
            inner = self.core.deprecated.definition(place)
            read: set[Place] = set()
            if (
                inner is not None
                and inner.name is None
                and in_core(inner.module)
                and inner.module not in before
            ):
                read = self.places_read_from(inner.module, module, before)
            found |= read or {place}
        return found

    def _names_read_from(self, core_module: str, module: Module) -> set[str]:
        read = {
            name
            for scope in module.scope.walk()
            for use in scope.uses
            if ModuleObject(core_module) in self.sources.meanings(use.holder, scope)
            for name in self.sources.names_given(use, scope)
            # Python gives every module names such as ``__file__``.
            if not name.startswith("__")
        }
        given = {
            name
            for name, _scope in module.reads
            if core_module in module.star_imports
            and Place(core_module, name) in self.sources.places(module.name, name)
        }
        return read | given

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
        # A class of the tests is followed also where the tests aren't checked.
        own_order = self.sources.lookup_order(class_scope)
        orders = self._all_orders.get(class_scope, [own_order])
        if class_scope.module in self.tests:
            return orders
        return [order for order in orders if order[0].module not in self.tests]

    def core_orders_after(self, class_scope: Scope) -> list[list[Scope]]:
        """Return core's classes in which Python looks after a package's class.

        They are its bases, and for a class that only adds methods to others (a
        mixin), those that follow it in each class that lists it as a base.
        """
        orders = [
            list(filter(is_core_class, order))
            for order in self.orders_after(class_scope)
        ]
        return list(filter(None, orders)) or [[]]

    def orders_after(self, class_scope: Scope) -> list[list[Scope]]:
        """Return the classes in which Python looks after a package's class."""
        orders = [
            order[order.index(class_scope) + 1 :] for order in self._orders(class_scope)
        ]
        if any(is_core_class(each) for order in orders for each in order):
            return orders
        return [self._joined_when_run(class_scope)]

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
        """Whether a class can be joined to one of core's while the package runs.

        It can where it has no base, or is based on the class of some object. A class
        that is listed beside another library's, or beside one that a function returns,
        is taken for a class of that kind.
        """
        if self.is_based_on_an_objects_class(class_scope):
            return True
        return any(
            not self._bases_outside(order)
            for order in self._orders(class_scope)
            if len(self._orders(order[0])) == 1
        )

    def is_based_on_an_objects_class(self, class_scope: Scope) -> bool:
        """Whether a base is ``type(simulation)``, for an object that isn't known."""
        return any(
            isinstance(base, UnknownObject) and base.is_class_of_an_object
            for base in self.bases_outside(class_scope)
        )

    def bases_outside(self, class_scope: Scope) -> list[Meaning]:
        """Return the bases that no file that is read defines.

        They are those of the class, of its own bases and of the classes listing it.
        """
        orders = self._orders(class_scope)
        return [base for order in orders for base in self._bases_outside(order)]

    def _bases_outside(self, order: list[Scope]) -> list[Meaning]:
        bases = [base for each in order for base in self.sources.bases(each)]
        return [base for base in bases if not isinstance(base, ClassObject)]

    def has_nothing_of_cores(self, class_scope: Scope) -> bool:
        """Whether the files tell that a class's objects have nothing of core's.

        They don't where a base is unknown, or is from another library, which can be
        built on core itself.
        """
        return not self.core_classes_after(class_scope) and all(
            isinstance(base, OtherObject) and base.is_standard
            for base in self.bases_outside(class_scope)
        )

    def gets_from_core(self, class_scope: Scope, name: str) -> bool:
        """Whether a class gets a private name from core's classes, or core sets it."""
        after = self.core_classes_after(class_scope)
        is_set = bool(after) and name in self.core.set_from_outside
        return is_set or self.defines(after, name)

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

    def only_sets(self, class_scope: Scope, name: str) -> bool:
        """Whether a class of the package has a name only from what its methods set.

        ``self.trace = True`` in a class based on core's sets the attribute of core's.
        """
        return (
            not is_core_class(class_scope)
            and name not in class_scope.bindings
            and name in self.sources.members(class_scope).names
        )

    def is_only_cores(self, core_class: Scope, name: str) -> bool:
        """Whether only the objects of one core class have a member of this name."""
        others = {
            scope
            for file in map(self.sources.module, self.core.modules)
            for scope in (file.scope.walk() if file else ())
            if scope.kind is Kind.CLASS and self.defines([scope], name)
        }
        # The class can be made of parts, which name the methods of each other.
        others -= set(self.sources.lookup_order(core_class))
        is_builtin = any(hasattr(each, name) for each in OTHER_OBJECTS)
        own = [
            each
            for each in self._classes
            if not self.only_sets(each, name)
            or core_class not in self.sources.lookup_order(each)
        ]
        return not (others or is_builtin or self.defines(own, name))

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
        for module in (*self.checked, *self.others):
            for scope in module.scope.walk():
                for name in self._names_given_to_own_objects(scope):
                    found[name].add(module)
        return found

    def _names_given_to_own_objects(self, scope: Scope) -> Iterator[str]:
        """Yield core's private names that a class or a function gives own objects."""
        if scope.kind is Kind.CLASS:
            for name in self.sources.members(scope).names & self.core.private_members:
                if self._is_own(scope, name):
                    yield name
        for use in scope.uses:
            names = self.sources.names_given(use, scope) if use.changes else set()
            names &= self.core.private_members
            meanings = self.sources.meanings(use.holder, scope) if names else ()
            if names and all(
                isinstance(each, (ClassObject, Instance))
                and not is_core_class(each.scope)
                and self.has_nothing_of_cores(each.scope)
                for each in meanings
            ):
                yield from names

    def _is_own(self, class_scope: Scope, name: str) -> bool:
        """Whether a private name that a class defines isn't core's."""
        if self.core_classes_after(class_scope):
            return not self.gets_from_core(class_scope, name)
        return self.has_nothing_of_cores(class_scope) and not self.passes_on(
            class_scope, name
        )
