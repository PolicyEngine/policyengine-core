"""Find where a package uses core's names in a way that core doesn't support."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.core_names import in_core, is_core_class
from policyengine_core.tools._usage_check.extension_points import is_extension_point
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    FunctionObject,
    Instance,
    ModuleObject,
    OtherObject,
    SuperOf,
)
from policyengine_core.tools._usage_check.source import MemberUse, Scope, is_private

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
    name = scope.name or MODULE_LEVEL
    return Finding(scope.module.path, name, ast.unparse(expression))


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
    the name does: one of core's classes defines it, and no class of the package
    defines a name of its own like it.
    """
    meaning = package.sources.meaning(use.holder, scope)
    if isinstance(meaning, ModuleObject):
        return in_core(meaning.name) and package.sources.has_member(meaning.name, name)
    if isinstance(meaning, (FunctionObject, OtherObject)):
        return False
    if name not in package.core.private_members:
        return False
    if meaning is not None:
        answer = _is_from_core(package, meaning, name)
        if answer is not None:
            return answer
    return name not in package.own_private_members


def _is_from_core(
    package: Package, holder: ClassObject | Instance | SuperOf, name: str
) -> bool | None:
    """Whether a class gets a private name from core, or None when no class has it."""
    order = package.sources.lookup_order(holder.scope)
    if is_core_class(holder.scope):
        return True if package.defines(order, name) else None
    if package.defines(package.core_classes_after(holder.scope), name):
        return True
    own = order[1:] if isinstance(holder, SuperOf) else order
    defining = [each for each in own if package.defines([each], name)]
    # The last one can still pass it on to a class that the files don't name.
    return package.passes_on(defining[-1], name) if defining else None


# --- assignments ------------------------------------------------------------


def assignments(package: Package) -> Iterator[Finding]:
    """Yield each assignment onto one of core's classes or modules."""
    for scope in package.scopes():
        for use in scope.uses:
            if not use.changes:
                continue
            match package.sources.meaning(use.holder, scope):
                case ClassObject(scope=class_scope) if is_core_class(class_scope):
                    yield _finding(scope, _shown(use))
                case ModuleObject(name=module) if in_core(module):
                    yield _finding(scope, _shown(use))


# --- overrides --------------------------------------------------------------


def overrides(package: Package) -> Iterator[Finding]:
    """Yield each method that replaces one of core's, outside the extension points."""
    for class_scope in package.classes:
        core_classes = package.core_classes_after(class_scope)
        if not core_classes:
            continue
        for name in package.sources.members(class_scope).methods:
            replaced = _replaced_class(package, core_classes, name)
            if replaced is not None:
                yield Finding(
                    class_scope.module.path,
                    f"{class_scope.name}.{name}",
                    f"{replaced}.{name}",
                )


def _replaced_class(
    package: Package, core_classes: list[Scope], name: str
) -> str | None:
    """Return the core class whose method or private name a method replaces.

    It is the public class that the others are based on, where there is one.
    """
    if any(is_extension_point(each.name, name) for each in core_classes):
        return None
    replaced = [
        each
        for each in core_classes
        if name in package.sources.members(each).methods
        or (is_private(name) and package.defines([each], name))
    ]
    if not replaced:
        return None
    public = [
        each
        for each in core_classes
        if each in package.core.public_classes
        and package.defines(package.sources.lookup_order(each), name)
    ]
    lowest = [
        each
        for each in public
        if not set(package.sources.lookup_order(each)[1:]) & set(public)
    ]
    return (lowest or replaced)[0].name


# --- text -------------------------------------------------------------------


def _shown(use: MemberUse) -> ast.AST:
    """Return a use's expression, with ``...`` for a value that it sets."""
    match use.expression:
        case ast.Call(func=function, args=[holder, member, _, *_]) if use.changes:
            return ast.Call(function, [holder, member, ast.Constant(...)], [])
    return use.expression
