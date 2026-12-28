"""Lets go of what a file reads that can't be of a name of core's."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.source import (
    CORE_PACKAGE,
    BoundIn,
    Parameter,
    Scope,
    alternatives,
    is_private,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.tools._usage_check.source import Binding, MemberUse, Module


def keep_what_is_watched(module: Module) -> None:
    """Let go of the reads that can't be of a name of core's.

    An import can follow the code that uses it, so they are told once a file is read.
    """
    given = {*_names_given_by_a_binding(module), *_names_given_by_a_call(module)}
    imported = _also_named(module.imported, given)
    from_core = _also_named(module.imported_from_core, given)
    for scope in module.scope.walk():
        scope.uses = [
            use
            for use in scope.uses
            if _is_always_kept(use)
            or use.member in module.watched.members
            or (root := _root_name(use.holder)) in from_core
            or (root in imported and use.member in module.watched.names)
        ]
    stars = {star.partition(".")[0] for star in module.star_imports}
    if CORE_PACKAGE not in stars:
        names = module.watched.names if module.star_imports else frozenset()
        module.reads = [read for read in module.reads if read[0] in names]
    module.reads = [
        (name, scope)
        for name, scope in dict.fromkeys(module.reads)
        if scope.lookup(name) is None
    ]


def _is_always_kept(use: MemberUse) -> bool:
    """Whether a use matters for any object, and not only for one of core's."""
    return (
        not isinstance(use.expression, ast.Attribute)
        or is_private(use.expression.attr)
        or use.changes
        or use.is_on_super
    )


def _root_name(holder: ast.expr) -> str:
    """Return the name that a chain of attributes starts with, if it starts with one."""
    while isinstance(holder, ast.Attribute):
        holder = holder.value
    return holder.id if isinstance(holder, ast.Name) else ""


def _also_named(names: set[str], given: set[tuple[str, str]]) -> set[str]:
    """Add the names that a file gives what it has under one of a few names.

    Each pair in ``given`` has a name, and the one that starts the value it is given.
    ``dates = periods`` gives a module another one, and so does a parameter's default
    or a call that passes the module. The scopes aren't told apart: a read that is kept
    in vain changes nothing.
    """
    found = set(names)
    while more := {name for name, root in given if root in found} - found:
        found |= more
    return found


def _names_given_by_a_binding(module: Module) -> Iterator[tuple[str, str]]:
    for scope in module.scope.walk():
        for name, bindings in scope.bindings.items():
            for binding in bindings:
                yield from ((name, root) for root in _roots(binding))


def _names_given_by_a_call(module: Module) -> Iterator[tuple[str, str]]:
    for name, calls in module.calls.items():
        for call, scope in calls:
            values = [*call.args, *(keyword.value for keyword in call.keywords)]
            roots = [root for value in values for root in _roots(value)]
            functions, _holder = scope.lookup(name) or ([], scope)
            for function in functions if roots else ():
                if isinstance(function, Scope):
                    for parameter in function.bindings:
                        yield from ((parameter, root) for root in roots)


def _roots(binding: Binding | None) -> Iterator[str]:
    """Yield the first name of each value that a binding can have."""
    match binding:
        case BoundIn(binding=inner) | Parameter(default=inner):
            yield from _roots(inner)
        case ast.IfExp() | ast.BoolOp():
            for each in alternatives(binding):
                yield from _roots(each)
        case ast.Name() | ast.Attribute():
            yield _root_name(binding)
