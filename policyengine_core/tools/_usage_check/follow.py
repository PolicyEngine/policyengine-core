"""Follow the names in Python files to the classes and modules that they stand for.

A name is followed through assignments, imports, re-exports, parameters and base
classes in the source text, across the files that a ``Sources`` holds: core's own and
those of the package being checked.
"""

from __future__ import annotations

import ast
import builtins
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.kept import keep_what_is_watched
from policyengine_core.tools._usage_check.source import (
    Annotated,
    Binding,
    BoundIn,
    ElementOf,
    ImportedName,
    Kind,
    Literal,
    MemberUse,
    Module,
    Parameter,
    Scope,
    Unknown,
    alternatives,
    elements,
    is_literal,
    is_private,
    owner_of_pairs,
    pairs,
    read_module,
)
from policyengine_core.tools._usage_check.watched import Watched

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path


# --- what an expression stands for ------------------------------------------


@dataclass(frozen=True, slots=True)
class ModuleObject:
    """A module, by its full name."""

    name: str


@dataclass(frozen=True, slots=True)
class ClassObject:
    """A class that one of the files defines."""

    scope: Scope


@dataclass(frozen=True, slots=True)
class Instance:
    """An object of a class that one of the files defines."""

    scope: Scope


@dataclass(frozen=True, slots=True)
class SuperOf:
    """``super()`` in a method of a class."""

    scope: Scope


@dataclass(frozen=True, slots=True)
class FunctionObject:
    """A function that one of the files defines, by the full name of its module."""

    module: str


@dataclass(frozen=True, slots=True)
class OtherObject:
    """A literal or a builtin, or what a module of another library holds."""

    # The library, or nothing for a literal or a builtin.
    library: str = ""

    @property
    def is_standard(self) -> bool:
        """Whether it comes with Python, so that it can't be based on core."""
        return not self.library or self.library in sys.stdlib_module_names


@dataclass(frozen=True, slots=True)
class UnknownObject:
    """Something that the files don't tell."""

    # Whether it is the class of an object that they don't tell: ``type(simulation)``.
    is_class_of_an_object: bool = False


Meaning = (
    ModuleObject
    | ClassObject
    | Instance
    | SuperOf
    | FunctionObject
    | OtherObject
    | UnknownObject
)
# Everything that an expression can stand for. A name that is bound in several places
# has the meanings of each.
Meanings = tuple[Meaning, ...]
OTHER: Meanings = (OtherObject(),)
UNKNOWN: Meanings = (UnknownObject(),)


@dataclass(frozen=True, slots=True)
class ClassMembers:
    """The names that one class defines itself, apart from those it inherits."""

    methods: frozenset[str]
    attributes: frozenset[str]

    @property
    def names(self) -> frozenset[str]:
        """Its methods and its attributes."""
        return self.methods | self.attributes


@dataclass(frozen=True, slots=True)
class Place:
    """A name in a module, or a module where there is no name."""

    module: str
    name: str | None = None

    def __str__(self) -> str:
        """Format it as an import path."""
        return self.module if self.name is None else f"{self.module}.{self.name}"


class Sources:
    """The files whose names can be followed, by their modules' full names."""

    def __init__(self) -> None:
        """Start with no file."""
        # The names whose reads are kept in the files that are read from now on.
        self.watched = Watched()
        self._files: dict[str, tuple[Path, str]] = {}
        # The installed files of core's example countries. A package that is checked can
        # be another copy of one, whose own files come first.
        self._example_files: dict[str, tuple[Path, str]] = {}
        self._modules: dict[Path, Module] = {}
        self._packages: set[str] = set()
        self._members: dict[Scope, ClassMembers] = {}
        self._lookup_orders: dict[Scope, list[Scope]] = {}
        # What each name stands for, while one question is being answered. A name
        # that leads back to itself finds nothing here, so following it ends.
        self._followed: dict[tuple[Scope | str, str], Meanings] = {}

    def add(
        self, name: str, file: Path, printed_path: str, *, is_example: bool = False
    ) -> None:
        """Make a file's names available under its module's full name."""
        files = self._example_files if is_example else self._files
        files.setdefault(name, (file, printed_path))
        while name:
            self._packages.add(name)
            name = name.rpartition(".")[0]

    def module(self, name: str) -> Module | None:
        """Return the module with this full name, or None when no file has it."""
        entry = self._files.get(name) or self._example_files.get(name)
        return None if entry is None else self.read(name, *entry)

    def read(self, name: str, file: Path, printed_path: str) -> Module:
        """Read a file, once."""
        if file not in self._modules:
            module = read_module(name, file, printed_path, self.watched)
            keep_what_is_watched(module)
            self._modules[file] = module
        return self._modules[file]

    # Where a module's name comes from.

    def is_module(self, name: str) -> bool:
        """Whether one of the files, or a folder of them, is the module."""
        return name in self._packages

    def places(self, module_name: str, name: str) -> list[Place]:
        """Return each place that a module's name passes through to its definition.

        The first is the name in the module itself, and the last is where a file
        defines it, a module, or a name of another library. There is none when the
        module doesn't have the name.
        """
        return self._places(Place(module_name, name), set())

    def _places(
        self, place: Place, searched: set[tuple[Place, bool]], *, by_star: bool = False
    ) -> list[Place]:
        """Follow a name that an import asks a module for, or that a star import gives.

        One that wasn't found by one way isn't searched for again by another.
        """
        if (place, by_star) in searched:
            return []
        searched.add((place, by_star))
        module = self.module(place.module)
        name = place.name
        if not (module or self.is_module(place.module)):
            # Another library's, or a module that a package doesn't have.
            package = place.module.partition(".")[0]
            return [] if self.is_module(package) else [place]
        if name is None:
            return [place]
        bindings = module.scope.bindings.get(name, []) if module else []
        sources = [
            source
            for binding in bindings
            if module and (source := self._source(binding, module)) is not None
        ]
        if len(sources) < len(bindings):
            return [place]
        # ``from . import helpers`` in a package names the module of that name.
        sources = [each for each in sources if each != place]
        if not sources and self.is_module(str(place)):
            sources = [Place(str(place))]
        found = (self._places(source, searched) for source in sources)
        rest = next(filter(None, found), None)
        if not sources and module and not is_private(name):
            rest = self._places_by_star(module, name, searched)
            # A module's ``__getattr__`` gives names that the module doesn't bind. A
            # star import asks it only for those in ``__all__``.
            is_asked = not by_star or self._is_listed(place.module, name)
            if rest is None and is_asked and "__getattr__" in module.scope.bindings:
                rest = []
        return [] if rest is None else [place, *rest]

    def _places_by_star(
        self, module: Module, name: str, searched: set[tuple[Place, bool]]
    ) -> list[Place] | None:
        """Follow a name to the last star import that has it.

        What another library's gives isn't known.
        """
        found = (
            self._places(Place(each, name), searched, by_star=True)
            for each in reversed(module.star_imports)
            if self.is_module(each) and self._is_listed(each, name) is not False
        )
        return next(filter(None, found), None)

    def _source(self, binding: Binding, module: Module) -> Place | None:
        """Return the place that a module's import, or another name for it, names."""
        match binding:
            case ImportedName(module=source, name=name):
                return Place(source, name)
            case ast.Attribute(value=ast.Name(id=holder), attr=name):
                # ``select = np.select``
                given = module.scope.bindings.get(holder, [])
                if len(given) == 1 and isinstance(given[0], ImportedName):
                    source = str(Place(given[0].module, given[0].name))
                    is_library = not self.is_module(source.partition(".")[0])
                    if is_library or self.is_module(source):
                        return Place(source, name)
        return None

    def _is_listed(self, module_name: str, name: str) -> bool | None:
        """Whether a module's ``__all__`` lists a name, or None when that isn't told."""
        module = self.module(module_name)
        listed = module.listed_names if module else []
        texts = [each.value for each in listed if isinstance(each, ast.Constant)]
        if name in texts:
            return True
        # The list can also grow afterwards: ``__all__ += others``.
        bindings = module.scope.bindings.get("__all__", []) if module else []
        given = [each for each in bindings if not isinstance(each, Annotated)]
        is_whole = len(given) == 1 and 0 < len(listed) == len(texts)
        return False if is_whole else None

    # What an expression stands for.

    def meanings(self, node: ast.expr, scope: Scope) -> Meanings:
        """Return everything that an expression in a scope can stand for."""
        return self._answer(self._expression, node, scope)

    def member(self, module_name: str, name: str) -> Meanings:
        """Return everything that a module's name can stand for."""
        return self._answer(self._member, module_name, name)

    def _answer(
        self, follow: Callable[..., Meanings], *question: Binding | str
    ) -> Meanings:
        """Start following names afresh, also while another question is open."""
        outer, self._followed = self._followed, {}
        try:
            return follow(*question) or UNKNOWN
        except RecursionError:
            # Too many names lead from one to the next to follow them all.
            return UNKNOWN
        finally:
            self._followed = outer

    def has_member(self, module_name: str, name: str) -> bool:
        """Whether a module binds a name itself, or holds a module of that name."""
        module = self.module(module_name)
        is_bound = module is not None and name in module.scope.bindings
        return is_bound or f"{module_name}.{name}" in self._packages

    def _once(
        self, key: tuple[Scope | str, str], follow: Callable[[], Meanings]
    ) -> Meanings:
        if key not in self._followed:
            self._followed[key] = ()
            self._followed[key] = follow()
        return self._followed[key]

    def _expression(self, node: ast.expr, scope: Scope) -> Meanings:
        found = UNKNOWN
        match node:
            case ast.Name(id=name):
                found = self._once((scope, name), lambda: self._name(name, scope))
            case ast.Attribute(value=holder, attr=name):
                found = _united(
                    self._attribute(meaning, name)
                    for meaning in self._expression(holder, scope)
                )
            case ast.Call():
                found = self._call(node, scope)
            case ast.IfExp(body=first, orelse=second):
                found = self._union([first, second], scope)
            case ast.BoolOp(values=values):
                found = self._union(values, scope)
            case ast.NamedExpr(value=value):
                found = self._expression(value, scope)
            case ast.Lambda():
                found = (FunctionObject(scope.module.name),)
            case _ if is_literal(node):
                found = OTHER
        return found

    def _name(self, name: str, scope: Scope) -> Meanings:
        found = scope.lookup(name)
        if found is not None and found[1] is not scope.module.scope:
            return self._union(*found)
        in_module = self._in_module(name, scope.module)
        if found is not None or in_module:
            return in_module
        if name in self._packages:
            # A dotted name that is given as text starts with its package.
            return (ModuleObject(name),)
        return OTHER if hasattr(builtins, name) else UNKNOWN

    def _in_module(self, name: str, module: Module) -> Meanings:
        """Return what a module's own code and its star imports give a name."""
        found = self._union(module.scope.bindings.get(name, []), module.scope)
        if found in {(), UNKNOWN}:
            # ``except ImportError: Simulation = None`` can follow a star import.
            return _united([self._from_star_imports(name, module), found])
        return found

    def _member(self, module_name: str, name: str) -> Meanings:
        """Return what a module's name stands for, followed through re-exports."""
        key = (module_name, name)
        return self._once(key, lambda: self._find_member(module_name, name))

    def _find_member(self, module_name: str, name: str) -> Meanings:
        module = self.module(module_name)
        if module is not None and name in module.scope.bindings:
            return self._in_module(name, module)
        if f"{module_name}.{name}" in self._packages:
            return (ModuleObject(f"{module_name}.{name}"),)
        if module is not None:
            return self._in_module(name, module) or UNKNOWN
        if module_name in self._packages:
            return UNKNOWN
        return (OtherObject(module_name.partition(".")[0]),)

    def _from_star_imports(self, name: str, module: Module) -> Meanings:
        """Return what star imports give a name, or nothing when none of them has it."""
        found = _united(self._member(each, name) for each in module.star_imports)
        return tuple(
            each for each in found if not isinstance(each, (OtherObject, UnknownObject))
        )

    def _union(self, bindings: Iterable[Binding], scope: Scope) -> Meanings:
        return _united(self._binding(binding, scope) for binding in bindings)

    def _binding(self, binding: Binding, scope: Scope) -> Meanings:
        found = OTHER if isinstance(binding, Literal) else UNKNOWN
        match binding:
            case ast.expr():
                found = self._expression(binding, scope)
            case Scope(kind=Kind.CLASS):
                found = (ClassObject(binding),)
            case Scope():
                found = (FunctionObject(binding.module.name),)
            case ImportedName(module=module, name=None):
                found = (ModuleObject(module),)
            case ImportedName(module=module, name=str() as name):
                found = self._member(module, name)
            case Parameter():
                found = self._parameter(binding, scope)
            case Annotated(annotation=annotation):
                found = self._annotation(annotation, scope) or UNKNOWN
            case ElementOf():
                looped = list(self._looped(binding, scope))
                found = _united(self._expression(*each) for each in looped)
                found = found if looped else UNKNOWN
            case BoundIn(function=function, binding=inner):
                found = self._binding(inner, function)
        return found

    def _parameter(self, parameter: Parameter, function: Scope) -> Meanings:
        """Tell a parameter from its method, its annotation or what it is given."""
        outside = function.outer or function
        if parameter.receiver is not None:
            is_class = parameter.receiver == "cls"
            return (ClassObject(outside) if is_class else Instance(outside),)
        if parameter.annotation is not None:
            annotated = self._annotation(parameter.annotation, outside)
            if annotated:
                return annotated
        # Without a call in the module, only another file can tell.
        found = [self._binding(*each) for each in self._passed(parameter, function)]
        found = found or [UNKNOWN]
        if parameter.default is not None:
            found.append(self._expression(parameter.default, outside))
        return _united(found)

    def _passed(
        self, parameter: Parameter, function: Scope
    ) -> Iterator[tuple[Binding, Scope]]:
        """Yield what the module's own calls give a parameter, with its names' scope."""
        name = function.name.rpartition(".")[2]
        for call, scope in function.module.calls.get(name, []):
            called = scope.lookup(name)
            if called is not None and function in called[0]:
                yield _argument(call, parameter) or Unknown(), scope

    def _annotation(self, node: ast.expr, scope: Scope) -> Meanings:
        """Return the objects that an annotation allows, where it names their class."""
        match node:
            case ast.Constant(value=str() as text):
                quoted = parsed(text)
                return () if quoted is None else self._annotation(quoted, scope)
            case ast.BinOp(left=first, op=ast.BitOr(), right=second):
                return _united(
                    self._annotation(each, scope) for each in (first, second)
                )
            case ast.Subscript(value=generic, slice=inner):
                name = _last_name(generic)
                if name in {"type", "Type"}:
                    return tuple(
                        ClassObject(each.scope)
                        for each in self._annotation(inner, scope)
                        if isinstance(each, Instance)
                    )
                if name in {"Annotated", "ClassVar", "Final", "Optional", "Union"}:
                    parts = inner.elts if isinstance(inner, ast.Tuple) else [inner]
                    return _united(self._annotation(part, scope) for part in parts)
                return ()
        return tuple(
            Instance(each.scope)
            for each in self._expression(node, scope)
            if isinstance(each, ClassObject)
        )

    def _attribute(self, holder: Meaning, name: str) -> Meanings:
        """Return what one attribute of an object stands for."""
        match holder:
            case ModuleObject(name=module_name):
                return self._member(module_name, name)
            case FunctionObject():
                return OTHER
            case OtherObject():
                return (holder,)
            case Instance(scope=class_scope) if name == "__class__":
                return (ClassObject(class_scope),)
            case ClassObject(scope=class_scope):
                key = (class_scope, f".{name}")
                return self._once(key, lambda: self._class_attribute(class_scope, name))
        return UNKNOWN

    def _class_attribute(self, class_scope: Scope, name: str) -> Meanings:
        """Return the class or function that a class's attribute is, if it is one.

        Anything else that a class body gives it can be set again on an instance.
        """
        for each in self.lookup_order(class_scope):
            if name in each.bindings:
                found = self._union(each.bindings[name], each)
                known = all(isinstance(m, (ClassObject, FunctionObject)) for m in found)
                return found if known else UNKNOWN
        return UNKNOWN

    def _call(self, node: ast.Call, scope: Scope) -> Meanings:
        """Return what a call gives: an object of a class, or a class."""
        match node:
            case ast.Call(func=ast.Name(id="super")):
                around = scope.class_around
                return UNKNOWN if around is None else (SuperOf(around),)
            case ast.Call(func=ast.Name(id="type"), args=[instance]):
                return tuple(
                    ClassObject(each.scope)
                    if isinstance(each, Instance)
                    else UnknownObject(is_class_of_an_object=True)
                    for each in self._expression(instance, scope)
                )
        return tuple(
            Instance(each.scope) if isinstance(each, ClassObject) else UnknownObject()
            for each in self._expression(node.func, scope)
        )

    # The names that a use is given as text.

    def names_given(self, use: MemberUse, scope: Scope) -> set[str]:
        """Return the member that a use names, or each one that a loop gives it."""
        if isinstance(use.member, str):
            return {use.member}
        values: list[Binding] = []
        for binding, holder in self._written(use.member, scope):
            if isinstance(binding, ElementOf):
                values.extend(value for value, _ in self._looped(binding, holder))
            else:
                values.append(binding)
        constants = [each.value for each in values if isinstance(each, ast.Constant)]
        return {each for each in constants if isinstance(each, str)}

    def _written(self, value: ast.expr, scope: Scope) -> list[tuple[Binding, Scope]]:
        """Return what a value can be, or what a name is bound to.

        Each comes with the scope of its names.
        """
        is_name = isinstance(value, ast.Name)
        found = self._bound_to(value.id, scope) if is_name else [(value, scope)]
        return [(each, place) for whole, place in found for each in alternatives(whole)]

    def _bound_to(self, name: str, scope: Scope) -> list[tuple[Binding, Scope]]:
        """Return what a name is bound to, here or in the file that it is imported from.

        Each binding comes with the scope that its own names are in.
        """
        found: list[tuple[Binding, Scope]] = []
        bindings, holder = scope.lookup(name) or ([], scope)
        for binding in bindings:
            match binding:
                case BoundIn(function=function, binding=inner):
                    found.append((inner, function))
                case Parameter(default=default):
                    found.extend(self._passed(binding, holder))
                    if default is not None:
                        found.append((default, holder.outer or holder))
                case ImportedName(module=module_name, name=str() as imported):
                    module = self.module(module_name)
                    if module is not None:
                        there = module.scope.bindings.get(imported, [])
                        found.extend((each, module.scope) for each in there)
                case _:
                    found.append((binding, holder))
        return found

    def _looped(
        self, binding: ElementOf, scope: Scope
    ) -> Iterator[tuple[ast.expr, Scope]]:
        """Yield each value that a loop gives a name, with the scope of its names."""
        for element, place in self._elements(binding.values, scope, frozenset()):
            if binding.position is None:
                yield element, place
            elif binding.position < len(parts := elements(element)):
                yield parts[binding.position], place

    def _elements(
        self, values: ast.expr, scope: Scope, inside: frozenset[str]
    ) -> Iterator[tuple[ast.expr, Scope]]:
        """Yield what a loop over a value goes through, with the scope of its names."""
        dictionary = owner_of_pairs(values)
        for binding, place in self._written(dictionary, scope) if dictionary else ():
            if isinstance(binding, ast.Dict):
                yield from ((pair, place) for pair in pairs(binding))
        if isinstance(values, ast.Name) and values.id not in inside:
            for binding, place in self._bound_to(values.id, scope):
                if isinstance(binding, ast.expr):
                    yield from self._elements(binding, place, inside | {values.id})
        for element in elements(values):
            if isinstance(element, ast.Starred):
                yield from self._elements(element.value, scope, inside)
            else:
                yield element, scope

    # Classes.

    def lookup_order(self, class_scope: Scope) -> list[Scope]:
        """Return the classes in which Python looks a member up, in order."""
        if class_scope not in self._lookup_orders:
            # What a class that is its own base would find.
            self._lookup_orders[class_scope] = [class_scope]
            meanings = self.bases(class_scope)
            bases = [each.scope for each in meanings if isinstance(each, ClassObject)]
            orders = [self.lookup_order(base) for base in bases]
            self._lookup_orders[class_scope] = [class_scope, *_merged([*orders, bases])]
        return self._lookup_orders[class_scope]

    def bases(self, class_scope: Scope) -> Meanings:
        """Return everything that a class's bases can stand for, without ``object``."""
        return _united(
            self._answer(self._base, base, class_scope)
            for base in class_scope.bases
            if _last_name(base) != "object"
        )

    def _base(self, base: ast.expr, class_scope: Scope) -> Meanings:
        outside = class_scope.outer or class_scope
        name = class_scope.name.rpartition(".")[2]
        if isinstance(base, ast.Subscript):
            # ``dict[str, float]`` is ``dict`` for a class that is based on it.
            base = base.value
        if not (isinstance(base, ast.Name) and base.id == name):
            return self._expression(base, outside)
        # ``class Simulation(Simulation)``: the base is what had the name before.
        before = self._union(class_scope.replaced, outside)
        if not before and outside.outer is not None:
            return self._expression(base, outside.outer)
        return before or self._from_star_imports(name, class_scope.module)

    def definer(self, class_scope: Scope, name: str) -> Scope | None:
        """Return the class whose own member an object of a class has."""
        return self.first_with(name, self.lookup_order(class_scope))

    def first_with(self, name: str, order: Iterable[Scope]) -> Scope | None:
        """Return the first of a few classes that defines a member itself."""
        return next((each for each in order if name in self.members(each).names), None)

    def members(self, class_scope: Scope) -> ClassMembers:
        """Return the methods, properties and attributes that a class defines itself.

        Its attributes are those that its body assigns or annotates, those that its
        ``__slots__`` lists and those that its methods set on ``self`` or ``cls``.
        """
        if class_scope not in self._members:
            methods = {
                name
                for name, bindings in class_scope.bindings.items()
                if any(self._is_method(binding, class_scope) for binding in bindings)
            }
            slots = class_scope.bindings.get("__slots__", [])
            attributes = {
                *class_scope.declared,
                *class_scope.bindings,
                *(name for slot in slots for name in _texts(slot)),
                *self._set_on_receiver(class_scope),
            }
            self._members[class_scope] = ClassMembers(
                frozenset(methods), frozenset(attributes - methods)
            )
        return self._members[class_scope]

    def _is_method(self, binding: Binding, class_scope: Scope) -> bool:
        """Whether a class body binds a name to a function or a property."""
        match binding:
            case ast.Call(
                func=ast.Name(id="property" | "classmethod" | "staticmethod")
            ):
                return True
            case Scope() | ast.Name() | ast.Attribute() | ast.Lambda():
                found = self._answer(self._binding, binding, class_scope)
                return any(isinstance(each, FunctionObject) for each in found)
        return False

    def _set_on_receiver(self, class_scope: Scope) -> set[str]:
        """Return the attributes that a class's methods set on ``self`` or ``cls``."""
        names: set[str] = set()
        for method in class_scope.inner:
            for scope in method.walk():
                for use in scope.uses:
                    if use.changes and _is_receiver(use.holder, scope, class_scope):
                        names |= self.names_given(use, scope)
        return names


def _united(groups: Iterable[Meanings]) -> Meanings:
    """Return each meaning of several groups once, in the order they come."""
    return tuple(dict.fromkeys(each for group in groups for each in group))


def _last_name(node: ast.expr) -> str:
    """Return ``name`` for ``name`` and ``module.name``."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return ""


def parsed(text: str) -> ast.expr | None:
    """Return the expression in a quoted annotation, if it is one."""
    try:
        return ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError):
        return None


def _is_receiver(node: ast.expr, scope: Scope, class_scope: Scope) -> bool:
    """Whether an expression is the ``self`` or ``cls`` of a class's method."""
    found = scope.lookup(node.id) if isinstance(node, ast.Name) else None
    if found is None or found[1].outer is not class_scope:
        return False
    return any(isinstance(each, Parameter) and each.receiver for each in found[0])


def _argument(call: ast.Call, parameter: Parameter) -> ast.expr | None:
    """Return what a call passes for one of the function's parameters."""
    for keyword in call.keywords:
        if keyword.arg == parameter.name:
            return keyword.value
    position = parameter.position
    if position is None or position >= len(call.args):
        return None
    before = call.args[: position + 1]
    is_unpacked = any(isinstance(each, ast.Starred) for each in before)
    return None if is_unpacked else call.args[position]


def _texts(binding: Binding) -> list[str]:
    nodes = ast.walk(binding) if isinstance(binding, ast.expr) else ()
    constants = [node.value for node in nodes if isinstance(node, ast.Constant)]
    return [value for value in constants if isinstance(value, str)]


def _merged(orders: list[list[Scope]]) -> list[Scope]:
    """Merge the lookup orders of a class's bases as Python's C3 rule does.

    Classes that no order satisfies follow in the order they come.
    """
    waiting = [order for order in orders if order]
    merged: list[Scope] = []
    while waiting:
        later = {scope for order in waiting for scope in order[1:]}
        first = [order[0] for order in waiting]
        chosen = next((scope for scope in first if scope not in later), first[0])
        merged.append(chosen)
        waiting = [[each for each in order if each is not chosen] for order in waiting]
        waiting = [order for order in waiting if order]
    return merged
