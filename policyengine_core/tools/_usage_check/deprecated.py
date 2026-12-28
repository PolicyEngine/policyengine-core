"""What core has deprecated, by the places in core's files that define it.

The record of deprecated names says what replaces each name. Its rule on import paths
adds that core's names are imported from its public modules only.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from policyengine_core._public_names import (
    PUBLIC_MODULES,
    deprecated_names,
    read_public_names,
)
from policyengine_core.tools._usage_check.call_forms import (
    CALLS_BY_FORM,
    path_of,
)
from policyengine_core.tools._usage_check.follow import ClassObject, Place, Sources
from policyengine_core.tools._usage_check.source import (
    CORE_PACKAGE,
    Kind,
    Parameter,
    Scope,
    is_private,
)
from policyengine_core.tools._usage_check.watched import Watched

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping

    from policyengine_core._public_names.deprecated_names import DeprecatedName

APPLICATION, COUNTRY, FORMULAS = (
    CORE_PACKAGE,
    f"{CORE_PACKAGE}.country_api",
    f"{CORE_PACKAGE}.model_api",
)
# How many names an entry has after its module, at least: a call is named by its
# function and an argument.
_LEAST_NAMES = {"module": 0, "call": 2}
_CLASS_AND_MEMBER = 2
PARAMETER_KEY = "parameter key"


@dataclass(frozen=True, slots=True)
class Member:
    """A method, property or attribute of one of core's classes."""

    owner: Scope
    name: str


@dataclass(frozen=True, slots=True)
class Argument:
    """A parameter of one of core's functions, whose use is deprecated."""

    entry: DeprecatedName
    parameter: Parameter
    # Whether a method's first parameter is the object ("self") or the class ("cls").
    receiver: str | None
    # A function, by the place that defines it. A class stands for its constructor.
    function: Place | Member


def instead_of_entry(entry: DeprecatedName) -> str:
    """Say what the record has instead of a name, or that nothing replaces it."""
    if entry.replacement == deprecated_names.NO_REPLACEMENT:
        return "no replacement"
    return f"use {entry.replacement}"


def split(name: str, kind: str, sources: Sources) -> tuple[str, list[str]] | None:
    """Return the module of a name in the record, and the names after it.

    Return None for a name that isn't a path in core.
    """
    parts = name.split(".")
    for end in range(len(parts) - _LEAST_NAMES.get(kind, 1), 0, -1):
        module = ".".join(parts[:end])
        if sources.is_module(module):
            return module, parts[end:]
    return None


def watched(record: Iterable[DeprecatedName], sources: Sources) -> Watched:
    """Return the names to look for in the files of a package."""
    found: dict[str, set[str]] = defaultdict(set)
    for entry in record:
        _module, names = split(path_of(entry.name), entry.kind, sources) or ("", [])
        if entry.name in CALLS_BY_FORM and names:
            found["methods"].add(names[-1])
        elif entry.kind == "call" and names:
            found["arguments"].add(names[-1])
        elif len(names) == _CLASS_AND_MEMBER:
            found["members"].add(names[-1])
        elif names:
            found["names"].add(names[-1])
    return Watched(**{kind: frozenset(names) for kind, names in found.items()})


class DeprecatedNames:
    """The record's entries and its rule on import paths, ready to be looked up."""

    def __init__(
        self,
        sources: Sources,
        record: Mapping[str, DeprecatedName],
        import_paths: deprecated_names.ImportPaths,
    ) -> None:
        """Find the place in core's files that each entry is about."""
        self._sources = sources
        self._kept = import_paths.kept
        self._modules: dict[str, DeprecatedName] = {}
        self._paths: dict[Place, DeprecatedName] = {}
        self.members: dict[str, list[tuple[Member, DeprecatedName]]] = defaultdict(list)
        self.arguments: list[Argument] = []
        self.calls_by_form: list[tuple[Member, DeprecatedName]] = []
        self.parameter_keys = [
            entry for entry in record.values() if entry.kind == PARAMETER_KEY
        ]
        for entry in record.values():
            self._add(entry)
        self._exported = {
            Place(module, name)
            for module, names in read_public_names()["modules"].items()
            for name in names
        }
        # The public paths of each definition, without the deprecated ones.
        self._public: dict[Place, list[Place]] = defaultdict(list)
        for path in sorted(self._exported - set(self._paths), key=str):
            for definition in self._places(path)[-1:]:
                self._public[definition].append(path)
        # The entry of each object of core's that has no public path. One without a
        # covered_by has its own warning.
        self._objects: dict[Place, DeprecatedName] = {}
        for path, entry in sorted(
            self._paths.items(), key=lambda item: item[1].covered_by is not None
        ):
            for definition in self._places(path)[-1:]:
                if _is_inside(definition, CORE_PACKAGE) and not self._public.get(
                    definition
                ):
                    self._objects.setdefault(definition, entry)
        self._advice: dict[str, str] = {}
        self._advice_by_definition: dict[Place, str] = {}
        for path, advice in import_paths.no_public_path.items():
            module, _, name = path.rpartition(".")
            if sources.is_module(path):
                self._advice[path] = advice
            for definition in sources.places(module, name)[-1:]:
                self._advice_by_definition[definition] = advice

    def _add(self, entry: DeprecatedName) -> None:
        path = path_of(entry.name)
        module, names = split(path, entry.kind, self._sources) or ("", [])
        if not module or entry.kind == PARAMETER_KEY:
            return
        if entry.name in CALLS_BY_FORM:
            for owner in self._classes(module, names[0]):
                self.calls_by_form.append((Member(owner, names[-1]), entry))
        elif entry.kind == "call":
            self.arguments.extend(self._arguments(entry, module, names))
        elif not names:
            self._modules[module] = entry
        elif len(names) == 1:
            self._paths[Place(module, names[0])] = entry
        elif len(names) == _CLASS_AND_MEMBER:
            for owner in self._classes(module, names[0]):
                self.members[names[1]].append((Member(owner, names[1]), entry))

    def _classes(self, module: str, name: str) -> list[Scope]:
        found = self._sources.member(module, name)
        return [each.scope for each in found if isinstance(each, ClassObject)]

    def _arguments(
        self, entry: DeprecatedName, module: str, names: list[str]
    ) -> Iterator[Argument]:
        """Yield the parameter that an entry of the kind ``call`` ends with."""
        *path, argument = names
        definition = self._sources.places(module, path[0])[-1:]
        member = path[1] if len(path) == _CLASS_AND_MEMBER else "__init__"
        found: list[tuple[Place | Member, Scope]] = [
            (Member(owner, member), each)
            for owner in self._classes(module, path[0])
            for each in _functions(self._sources.definer(owner, member), member)
        ]
        if not found and len(path) == 1:
            defined_in = [
                (place, self._sources.module(place.module)) for place in definition
            ]
            found = [
                (place, function)
                for place, file in defined_in
                if file is not None and place.name is not None
                for function in _functions(file.scope, place.name)
            ]
        for function, scope in found:
            parameters = [
                each
                for bindings in scope.bindings.values()
                for each in bindings
                if isinstance(each, Parameter)
            ]
            receiver = next((each.receiver for each in parameters if each.receiver), "")
            for parameter in parameters:
                if parameter.name == argument:
                    yield Argument(entry, parameter, receiver or None, function)

    def _places(self, path: Place) -> list[Place]:
        if path.name is None:
            return [path] if self._sources.is_module(path.module) else []
        return self._sources.places(path.module, path.name)

    def definition(self, path: Place) -> Place | None:
        """Return the place that defines what an import path gives, if core has it."""
        return next(iter(self._places(path)[-1:]), None)

    # The record's own entries.

    def entry(self, path: Place) -> DeprecatedName | None:
        """Return the entry of what an import path gives, if it has one.

        A name that is deprecated in one public module only, such as
        ``model_api.period``, has it when the path leads through that module.
        """
        places = self._places(path)
        reached: list[Place] = []
        for place in places:
            if place in self._paths:
                return self._paths[place]
            reached.append(place)
            if place in self._exported:
                break
        if places and places[-1] in self._objects:
            return self._objects[places[-1]]
        # An entry of the kind ``module`` deprecates everything inside the module, also
        # a name that this core can't be seen to have.
        entries = (self._entry_of_module(str(place)) for place in (path, *reached))
        return next(filter(None, entries), None)

    def _entry_of_module(self, path: str) -> DeprecatedName | None:
        while path:
            if path in self._modules:
                return self._modules[path]
            path = path.rpartition(".")[0]
        return None

    # The rule on import paths.

    def is_deprecated_path(self, path: Place) -> bool:
        """Whether the rule deprecates an import path."""
        return (
            _is_inside(path, CORE_PACKAGE)
            and not any(_is_inside(path, kept) for kept in self._kept)
            and str(path) not in PUBLIC_MODULES
            and path not in self._exported
        )

    def is_module_of_core(self, path: str) -> bool:
        """Whether a path is a module of core's that isn't public."""
        return self._sources.is_module(path) and self.is_deprecated_path(Place(path))

    def instead_of(
        self, path: Place, read: Collection[Place], *, for_country: bool
    ) -> str:
        """Say what to use instead of an import path that the rule deprecates.

        For a module, or everything in it, that is told for each of the names in
        ``read``, which the file reads from it.
        """
        public = self.public_path(path, for_country=for_country)
        if public is not None:
            return f"use {public}"
        definition = self.definition(path)
        is_module = (
            definition is not None
            and definition.name is None
            and _is_inside(definition, CORE_PACKAGE)
        )
        if is_module and str(definition) in self._advice:
            # The module's own advice is for the names that have no public path.
            is_module = any(self.public_path(each, for_country=True) for each in read)
        if not is_module:
            return f"no public path: {self._what_to_do(path)}"
        if not read:
            return "no public path: import each name you use from a public module"
        return self._instead_of_each(read, for_country=for_country)

    def _instead_of_each(self, read: Collection[Place], *, for_country: bool) -> str:
        """Say what to use instead of each name that a file reads from a module."""
        found: dict[str, None] = {}
        missing: dict[str, dict[str, None]] = defaultdict(dict)
        for each in sorted(read, key=lambda each: (str(each.name), each.module)):
            public = self.public_path(each, for_country=for_country)
            if public is None:
                missing[self._what_to_do(each)][str(each.name)] = None
            else:
                found[str(public)] = None
        return "; ".join(
            [
                *([f"use {', '.join(found)}"] if found else []),
                *(
                    f"no public path for {', '.join(names)}: {what_to_do}"
                    for what_to_do, names in missing.items()
                ),
            ]
        )

    def public_path(self, path: Place, *, for_country: bool) -> Place | None:
        """Return the public path of what an import path gives, for its caller.

        That is a package that defines a country's system, or an application.
        """
        order = [APPLICATION, COUNTRY, FORMULAS]
        if for_country:
            order = [COUNTRY, APPLICATION, FORMULAS]
        public = [
            each
            for definition in self._places(path)[-1:]
            for each in self._public.get(definition, [])
        ]
        return min(
            public,
            key=lambda each: (order.index(each.module), each.name != path.name),
            default=None,
        )

    def _what_to_do(self, path: Place) -> str:
        """Say what to do without a public path."""
        entry = self.entry(path)
        if entry is not None:
            return instead_of_entry(entry)
        places = self._places(path)
        if not places:
            return "this core doesn't have it"
        definition = places[-1]
        advice = self._advice_by_definition.get(definition)
        if advice is None and any(map(is_private, str(path).split("."))):
            advice = "it is private to core"
        if advice is None:
            modules = (
                text
                for module, text in self._advice.items()
                if any(_is_inside(place, module) for place in places)
            )
            advice = next(modules, None)
        if advice is None and not _is_inside(definition, CORE_PACKAGE):
            advice = f"it is {definition}"
        return advice or "ask for a public name in core"


def _is_inside(path: Place, module: str) -> bool:
    return str(path) == module or str(path).startswith(f"{module}.")


def _functions(holder: Scope | None, name: str) -> list[Scope]:
    bindings = [] if holder is None else holder.bindings.get(name, [])
    return [
        each
        for each in bindings
        if isinstance(each, Scope) and each.kind is Kind.FUNCTION
    ]
