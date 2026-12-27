"""Find where a package uses core's names in a way that core doesn't support."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.core_names import in_core, is_core_class
from policyengine_core.tools._usage_check.extension_points import is_extension_point
from policyengine_core.tools._usage_check.files import SourceError
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    FunctionObject,
    Instance,
    Meaning,
    ModuleObject,
    OtherObject,
    SuperOf,
)
from policyengine_core.tools._usage_check.source import (
    Kind,
    MemberUse,
    Scope,
    is_private,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.tools._usage_check.package import Package

MODULE_LEVEL = "<module>"


@dataclass(frozen=True, order=True)
class Finding:
    """One use of core, as ``<path> :: <function> :: <expression>``.

    It has no line number, so it stays the same when the code around it moves.
    """

    path: str
    function: str
    expression: str

    def __str__(self) -> str:
        """Format as the command prints it."""
        return f"{self.path} :: {self.function} :: {self.expression}"


def _finding(scope: Scope, expression: ast.AST) -> Finding:
    try:
        text = ast.unparse(expression)
    except RecursionError as error:
        message = f"can't read {scope.module.path}: an expression is nested too deeply"
        raise SourceError(message) from error
    return Finding(scope.module.path, scope.name or MODULE_LEVEL, text)


# --- private names ----------------------------------------------------------


def imports(package: Package) -> Iterator[Finding]:
    """Yield each import of a private name or a private module of core."""
    for scope in package.scopes():
        for node in scope.imports:
            for alias in node.names:
                if isinstance(node, ast.Import):
                    imported = alias.name
                    statement: ast.AST = ast.Import([alias])
                else:
                    module = scope.module.absolute(node.module, node.level)
                    imported = f"{module}.{alias.name}"
                    statement = ast.ImportFrom(node.module, [alias], node.level)
                if in_core(imported) and any(map(is_private, imported.split("."))):
                    yield _finding(scope, statement)


def private_names(package: Package) -> Iterator[Finding]:
    """Yield each expression that reads, sets or calls a private name of core."""
    for scope in package.scopes():
        for use in scope.uses:
            names = package.sources.names_given(use, scope)
            if any(
                is_private(name) and _is_cores(package, use, name, scope)
                for name in names
            ):
                yield _finding(scope, _shown(use))


def _is_cores(package: Package, use: MemberUse, name: str, scope: Scope) -> bool:
    """Whether a private name used on an object is one of core's.

    Where the files tell what the object is, its classes decide. Where they don't,
    the name does: one of core's objects has it, and no class of the package defines
    a name of its own like it.
    """
    answers = {
        _is_on_core(package, meaning, name)
        for meaning in package.sources.meanings(use.holder, scope)
    }
    if True in answers or None not in answers:
        return True in answers
    return name in package.core.private_members and not package.owns(name, scope.module)


def _is_on_core(package: Package, holder: Meaning, name: str) -> bool | None:
    """Whether an object has a private name from core, or None when that isn't told."""
    match holder:
        case ModuleObject(name=module):
            return in_core(module) and package.sources.has_member(module, name)
        case FunctionObject() | OtherObject():
            return False
        case ClassObject() | Instance() | SuperOf():
            return _is_from_core(package, holder, name)
    return None


def _is_from_core(
    package: Package, holder: ClassObject | Instance | SuperOf, name: str
) -> bool | None:
    """Whether a class gets a private name from core, or None when that isn't told."""
    order = package.sources.lookup_order(holder.scope)
    if is_core_class(holder.scope):
        return True if package.defines(order, name) else None
    if package.gets_from_core(holder.scope, name):
        return True
    own = order[1:] if isinstance(holder, SuperOf) else order
    defining = [each for each in own if package.defines([each], name)]
    if defining and package.passes_on(defining[-1], name):
        # The files don't name the class that the last one passes it on to.
        return True
    if defining:
        return None if package.is_based_on_an_objects_class(holder.scope) else False
    # A class without a base can be joined to core's while the package runs.
    has_other_bases = bool(package.bases_outside(holder.scope))
    is_told = has_other_bases and package.has_nothing_of_cores(holder.scope)
    return False if is_told else None


# --- assignments ------------------------------------------------------------


def assignments(package: Package) -> Iterator[Finding]:
    """Yield each assignment onto one of core's classes, modules or functions."""
    for scope in package.scopes():
        for use in scope.uses:
            if use.changes and any(
                map(_is_defined_by_core, package.sources.meanings(use.holder, scope))
            ):
                yield _finding(scope, _shown(use))


def _is_defined_by_core(meaning: Meaning) -> bool:
    match meaning:
        case ClassObject(scope=class_scope):
            return is_core_class(class_scope)
        case ModuleObject(name=module) | FunctionObject(module=module):
            return in_core(module)
    return False


# --- overrides --------------------------------------------------------------


def overrides(package: Package) -> Iterator[Finding]:
    """Yield each method that replaces one of core's, outside the extension points."""
    for class_scope in package.scopes():
        if class_scope.kind is not Kind.CLASS:
            continue
        orders = package.core_orders_after(class_scope)
        if not any(orders):
            continue
        for name in package.sources.members(class_scope).methods:
            replaced = _replaced_class(package, orders, name)
            if replaced is not None:
                yield Finding(
                    class_scope.module.path,
                    f"{class_scope.name}.{name}",
                    f"{replaced}.{name}",
                )


def _replaced_class(
    package: Package, orders: list[list[Scope]], name: str
) -> str | None:
    """Return the core class whose method or private name a method replaces.

    Where that differs between the classes that a method is used in, it is the one
    that the others are based on, so that a row doesn't depend on their order. A class
    of core's that isn't public counts as the public class that has it as a base.
    """
    if any(is_extension_point(each.name, name) for order in orders for each in order):
        return None
    sources = package.sources
    found: list[Scope] = []
    for order in orders:
        replaced = next((each for each in order if _has(package, each, name)), None)
        if replaced is not None:
            found.extend(
                each
                for each in order
                if each in package.core.public_classes
                and replaced in sources.lookup_order(each)
            )
            found.append(replaced)
    public = [each for each in found if each in package.core.public_classes]
    names = [(len(sources.lookup_order(each)), each.name) for each in public or found]
    return min(names)[1] if names else None


def _has(package: Package, core_class: Scope, name: str) -> bool:
    """Whether a core class defines a method, or a private name of any kind."""
    members = package.sources.members(core_class)
    return name in members.methods or (is_private(name) and name in members.names)


# --- text -------------------------------------------------------------------


def _shown(use: MemberUse) -> ast.AST:
    """Return a use's expression, with ``...`` for a value that it sets."""
    match use.expression:
        case ast.Call(func=function, args=[holder, member, _, *_]) if use.changes:
            return ast.Call(function, [holder, member, ast.Constant(...)], [])
        case ast.Call(
            func=ast.Attribute(attr="setattr" | "__setattr__") as function,
            args=[member, _],
        ):
            return ast.Call(function, [member, ast.Constant(...)], [])
    return use.expression
