"""Follow the names in Python files to the classes and modules that they stand for.

A name is followed through assignments, imports, re-exports, parameters and base
classes in the source text, across the files that a ``Sources`` holds: core's own and
those of the package being checked.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.source import (
    LITERALS,
    Binding,
    ElementOf,
    ImportedName,
    Kind,
    Literal,
    MemberUse,
    Module,
    Parameter,
    Scope,
    read_module,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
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
    """A function that one of the files defines."""


@dataclass(frozen=True, slots=True)
class OtherObject:
    """A literal, or what a module of another library holds."""


Meaning = ModuleObject | ClassObject | Instance | SuperOf | FunctionObject | OtherObject


@dataclass(frozen=True, slots=True)
class ClassMembers:
    """The names that one class defines itself, apart from those it inherits."""

    methods: frozenset[str]
    attributes: frozenset[str]

    @property
    def names(self) -> frozenset[str]:
        """Its methods and its attributes."""
        return self.methods | self.attributes


class Sources:
    """The files whose names can be followed, by their modules' full names."""

    def __init__(self) -> None:
        """Start with no file."""
        self._files: dict[str, tuple[Path, str]] = {}
        self._modules: dict[Path, Module] = {}
        self._packages: set[str] = set()
        self._members: dict[Scope, ClassMembers] = {}
        self._lookup_orders: dict[Scope, list[Scope]] = {}
        # What each name stands for, while one question is being answered. A name
        # that leads back to itself finds None here, so following it ends.
        self._followed: dict[tuple[Scope | str, str], Meaning | None] = {}

    def add(self, name: str, file: Path, printed_path: str) -> None:
        """Make a file's names available under its module's full name."""
        self._files.setdefault(name, (file, printed_path))
        while name:
            self._packages.add(name)
            name = name.rpartition(".")[0]

    def module(self, name: str) -> Module | None:
        """Return the module with this full name, or None when no file has it."""
        entry = self._files.get(name)
        return None if entry is None else self.read(name, *entry)

    def read(self, name: str, file: Path, printed_path: str) -> Module:
        """Read a file, once."""
        if file not in self._modules:
            self._modules[file] = read_module(name, file, printed_path)
        return self._modules[file]

    # What an expression stands for.

    def meaning(self, node: ast.expr, scope: Scope) -> Meaning | None:
        """Return what an expression stands for, or None when the files don't tell."""
        self._followed.clear()
        return self._expression(node, scope)

    def member(self, module_name: str, name: str) -> Meaning | None:
        """Return what a module's name stands for, or None when the files don't tell."""
        self._followed.clear()
        return self._member(module_name, name)

    def has_member(self, module_name: str, name: str) -> bool:
        """Whether a module binds a name itself, or holds a module of that name."""
        module = self.module(module_name)
        is_bound = module is not None and name in module.scope.bindings
        return is_bound or f"{module_name}.{name}" in self._packages

    def _expression(self, node: ast.expr, scope: Scope) -> Meaning | None:
        meaning: Meaning | None = None
        match node:
            case ast.Name(id=name):
                meaning = self._name(name, scope)
            case ast.Attribute():
                meaning = self._attribute(node, scope)
            case ast.Call():
                meaning = self._call(node, scope)
            case ast.IfExp(body=first, orelse=second):
                meaning = self._first([first, second], scope)
            case ast.BoolOp(values=values):
                meaning = self._first(values, scope)
            case ast.NamedExpr(value=value):
                meaning = self._expression(value, scope)
            case ast.Lambda():
                meaning = FunctionObject()
            case _ if isinstance(node, LITERALS):
                meaning = OtherObject()
        return meaning

    def _name(self, name: str, scope: Scope) -> Meaning | None:
        key = (scope, name)
        if key not in self._followed:
            self._followed[key] = None
            found = scope.lookup(name)
            self._followed[key] = (
                self._from_star_imports(name, scope.module)
                if found is None
                else self._first(*found)
            )
        return self._followed[key]

    def _member(self, module_name: str, name: str) -> Meaning | None:
        """Return what a module's name stands for, followed through re-exports."""
        key = (module_name, name)
        if key not in self._followed:
            self._followed[key] = None
            self._followed[key] = self._find_member(module_name, name)
        return self._followed[key]

    def _find_member(self, module_name: str, name: str) -> Meaning | None:
        module = self.module(module_name)
        if module is not None and name in module.scope.bindings:
            return self._first(module.scope.bindings[name], module.scope)
        if f"{module_name}.{name}" in self._packages:
            return ModuleObject(f"{module_name}.{name}")
        if module is not None:
            return self._from_star_imports(name, module)
        return None if module_name in self._packages else OtherObject()

    def _from_star_imports(self, name: str, module: Module) -> Meaning | None:
        for imported in module.star_imports:
            found = self._member(imported, name)
            if found is not None and not isinstance(found, OtherObject):
                return found
        return None

    def _first(self, bindings: Iterable[Binding], scope: Scope) -> Meaning | None:
        """Return the first of a name's meanings that is a class, object or module.

        The name is known to stand for something else only when all of them are.
        """
        meanings = [self._binding(binding, scope) for binding in bindings]
        for meaning in meanings:
            if meaning is not None and not _is_other(meaning):
                return meaning
        return meanings[0] if meanings and all(meanings) else None

    def _binding(self, binding: Binding, scope: Scope) -> Meaning | None:
        meaning: Meaning | None = None
        match binding:
            case ast.expr():
                meaning = self._expression(binding, scope)
            case Scope(kind=Kind.CLASS):
                meaning = ClassObject(binding)
            case Scope():
                meaning = FunctionObject()
            case ImportedName(module=module, name=None):
                meaning = ModuleObject(module)
            case ImportedName(module=module, name=str() as name):
                meaning = self._member(module, name)
            case Parameter():
                meaning = self._parameter(binding, scope)
            case ElementOf():
                meaning = self._first(_elements(binding, scope), scope)
            case Literal():
                meaning = OtherObject()
        return meaning

    def _parameter(self, parameter: Parameter, function: Scope) -> Meaning | None:
        """Tell a parameter from its method, its annotation or the module's calls."""
        if parameter.receiver is not None and function.outer is not None:
            is_class = parameter.receiver == "cls"
            return (ClassObject if is_class else Instance)(function.outer)
        outside = function.outer or function
        if parameter.annotation is not None:
            meaning = self._expression(_annotated_class(parameter.annotation), outside)
            if isinstance(meaning, ClassObject):
                return Instance(meaning.scope)
        name = function.name.rpartition(".")[2]
        for call, scope in function.module.calls.get(name, []):
            called = scope.lookup(name)
            argument = _argument(call, parameter)
            if called is None or function not in called[0] or argument is None:
                continue
            meaning = self._expression(argument, scope)
            if meaning is not None and not _is_other(meaning):
                return meaning
        return None

    def _attribute(self, node: ast.Attribute, scope: Scope) -> Meaning | None:
        holder = self._expression(node.value, scope)
        match holder:
            case ModuleObject(name=module_name):
                return self._member(module_name, node.attr)
            case OtherObject():
                return holder
            case Instance(scope=class_scope) if node.attr == "__class__":
                return ClassObject(class_scope)
            case ClassObject(scope=class_scope):
                bindings = class_scope.bindings.get(node.attr, [])
                meaning = self._first(bindings, class_scope)
                return meaning if isinstance(meaning, ClassObject) else None
        return None

    def _call(self, node: ast.Call, scope: Scope) -> Meaning | None:
        match node:
            case ast.Call(func=ast.Name(id="super")):
                class_scope = scope.class_around
                return None if class_scope is None else SuperOf(class_scope)
            case ast.Call(func=ast.Name(id="type"), args=[instance]):
                meaning = self._expression(instance, scope)
                is_known = isinstance(meaning, Instance)
                return ClassObject(meaning.scope) if is_known else None
        function = self._expression(node.func, scope)
        return Instance(function.scope) if isinstance(function, ClassObject) else None

    def names_given(self, use: MemberUse, scope: Scope) -> set[str]:
        """Return the member that a use names, or each one that a loop gives it."""
        if isinstance(use.member, str):
            return {use.member}
        found = (
            scope.lookup(use.member.id) if isinstance(use.member, ast.Name) else None
        )
        bindings, holder = ([use.member], scope) if found is None else found
        names: set[str] = set()
        for binding in bindings:
            names |= {
                each.value
                for each in _elements(binding, holder)
                if isinstance(each, ast.Constant) and isinstance(each.value, str)
            }
        return names

    # Classes.

    def lookup_order(self, class_scope: Scope) -> list[Scope]:
        """Return the classes in which Python looks a member up, in order."""
        if class_scope not in self._lookup_orders:
            # What a class that is its own base would find.
            self._lookup_orders[class_scope] = [class_scope]
            bases = self._bases(class_scope)
            orders = [self.lookup_order(base) for base in bases]
            self._lookup_orders[class_scope] = [class_scope, *_merged([*orders, bases])]
        return self._lookup_orders[class_scope]

    def _bases(self, class_scope: Scope) -> list[Scope]:
        outside = class_scope.outer or class_scope
        meanings = [self.meaning(base, outside) for base in class_scope.bases]
        return [each.scope for each in meanings if isinstance(each, ClassObject)]

    def has_unknown_base(self, class_scope: Scope) -> bool:
        """Whether a class has no base, or one that the files don't tell."""
        outside = class_scope.outer or class_scope
        bases = [base for base in class_scope.bases if not _is_name(base, "object")]
        return not bases or any(
            self.meaning(base, outside) is None and not _is_builtin(base)
            for base in bases
        )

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
            case Scope() | ast.Name() | ast.Lambda():
                self._followed.clear()
                meaning = self._binding(binding, class_scope)
                return isinstance(meaning, FunctionObject)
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


def _is_other(meaning: Meaning) -> bool:
    return isinstance(meaning, (FunctionObject, OtherObject))


def _is_name(node: ast.expr, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _is_builtin(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and hasattr(builtins, node.id)


def _is_receiver(node: ast.expr, scope: Scope, class_scope: Scope) -> bool:
    """Whether an expression is the ``self`` or ``cls`` of a class's method."""
    found = scope.lookup(node.id) if isinstance(node, ast.Name) else None
    if found is None or found[1].outer is not class_scope:
        return False
    return any(isinstance(each, Parameter) and each.receiver for each in found[0])


def _annotated_class(annotation: ast.expr) -> ast.expr:
    """Return the class that an annotation names, without quotes and ``None``."""
    match annotation:
        case ast.Constant(value=str() as text):
            try:
                return _annotated_class(ast.parse(text, mode="eval").body)
            except SyntaxError:
                return annotation
        case (
            ast.BinOp(left=named, op=ast.BitOr(), right=ast.Constant(value=None))
            | ast.BinOp(left=ast.Constant(value=None), op=ast.BitOr(), right=named)
            | ast.Subscript(value=ast.Name(id="Optional"), slice=named)
        ):
            return _annotated_class(named)
    return annotation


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


def _elements(binding: Binding, scope: Scope) -> list[Binding]:
    """Return a value, or each of the values that a loop's variable stands for."""
    if not isinstance(binding, ElementOf):
        return [binding]
    values: list[Binding] = [binding.values]
    if isinstance(binding.values, ast.Name):
        found = scope.lookup(binding.values.id)
        values = [] if found is None else found[0]
    return [
        element
        for each in values
        if isinstance(each, (ast.Tuple, ast.List))
        for element in each.elts
    ]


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
