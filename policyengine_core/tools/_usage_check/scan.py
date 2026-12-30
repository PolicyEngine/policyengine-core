"""Find where a package uses core in a way that it doesn't support or has deprecated."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.call_forms import CALLS_BY_FORM
from policyengine_core.tools._usage_check.core_names import (
    CORE_PACKAGE,
    in_core,
    is_core_class,
)
from policyengine_core.tools._usage_check.deprecated import instead_of_entry
from policyengine_core.tools._usage_check.extension_points import is_extension_point
from policyengine_core.tools._usage_check.files import SourceError
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    FunctionObject,
    Instance,
    Meaning,
    ModuleObject,
    OtherObject,
    Place,
    SuperOf,
)
from policyengine_core.tools._usage_check.objects import (
    calls,
    is_member,
    passes_argument,
)
from policyengine_core.tools._usage_check.parameter_files import (
    DeprecatedKey,
    deprecated_keys,
)
from policyengine_core.tools._usage_check.source import (
    Kind,
    MemberUse,
    Scope,
    is_private,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core._public_names.deprecated_names import DeprecatedName
    from policyengine_core.tools._usage_check.package import Package
    from policyengine_core.tools._usage_check.source import Module

MODULE_LEVEL = "<module>"


@dataclass(frozen=True, order=True)
class Finding:
    """One use of core, as ``<path> :: <function> :: <expression>``.

    It has no line number, so it stays the same when the code around it moves. A
    deprecated name is followed by ``:: <what to use instead>``.
    """

    path: str
    function: str
    expression: str
    instead: str = ""

    def __str__(self) -> str:
        """Format as the command prints it."""
        parts = [self.path, self.function, self.expression, self.instead]
        return " :: ".join(filter(None, parts))


def _finding(scope: Scope, expression: ast.AST, instead: str = "") -> Finding:
    try:
        text = ast.unparse(expression)
    except RecursionError as error:
        message = f"can't read {scope.module.path}: an expression is nested too deeply"
        raise SourceError(message) from error
    return Finding(scope.module.path, scope.name or MODULE_LEVEL, text, instead)


def _imported(scope: Scope) -> Iterator[tuple[Place, ast.AST]]:
    """Yield each name or module that a scope imports, with its own statement.

    A star import gives the module.
    """
    for node in scope.imports:
        for alias in node.names:
            if isinstance(node, ast.Import):
                yield Place(alias.name), ast.Import([alias])
            else:
                module = scope.module.absolute(node.module, node.level)
                name = None if alias.name == "*" else alias.name
                statement = ast.ImportFrom(node.module, [alias], node.level)
                yield Place(module, name), statement


# --- private names ----------------------------------------------------------


def imports(package: Package) -> Iterator[Finding]:
    """Yield each import of a private name or a private module of core."""
    for scope in package.scopes():
        for place, statement in _imported(scope):
            path = str(place)
            if in_core(path) and any(map(is_private, path.split("."))):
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


# --- names for core's own use -----------------------------------------------


def internal_names(package: Package) -> Iterator[Finding]:
    """Yield each expression that reads, sets or calls a method marked ``@internal``."""
    members = package.core.internal_members
    for scope in package.scopes():
        for use in scope.uses:
            if any(
                is_member(package, member, use.holder, scope)
                for name in package.sources.names_given(use, scope)
                for member in members.get(name, ())
            ):
                yield _finding(scope, _shown(use))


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


# --- deprecated names -------------------------------------------------------


def deprecated_names(package: Package) -> Iterator[Finding]:
    """Yield each import, read and assignment of a name in core's record.

    Each has what replaces the name. ``star_import_names`` has those that a star import
    hands over.
    """
    names = package.core.deprecated
    for scope in package.scopes():
        for place, statement in _imported(scope):
            entry = names.entry(place)
            if entry is not None:
                yield _finding(scope, statement, instead_of_entry(entry))
        for use in scope.uses:
            entry = _entry_of_use(package, use, scope)
            if entry is not None:
                yield _finding(scope, _shown(use), instead_of_entry(entry))


def deprecated_calls(package: Package) -> Iterator[Finding]:
    """Yield each call that passes what core's record has as deprecated."""
    names = package.core.deprecated
    for module in package.checked:
        for call, scope in module.watched_calls:
            for argument in names.arguments:
                if passes_argument(package, call, argument, scope):
                    value = ast.keyword(argument.parameter.name, ast.Constant(...))
                    shown = ast.Call(call.func, [], [value])
                    yield _finding(scope, shown, instead_of_entry(argument.entry))
            for method, entry in names.calls_by_form:
                if calls(package, method, call, scope) and CALLS_BY_FORM[entry.name](
                    package.sources, call, scope
                ):
                    yield _finding(scope, call, instead_of_entry(entry))


def deprecated_parameter_keys(package: Package) -> Iterator[Finding]:
    """Yield each key of a parameter file that is in core's record."""
    keys = [DeprecatedKey.of(each) for each in package.core.deprecated.parameter_keys]
    for file, printed_path in package.parameter_files if keys else ():
        for (*above, key), entry in deprecated_keys(file, printed_path, keys):
            holder = ".".join(above) or MODULE_LEVEL
            yield Finding(printed_path, holder, key, instead_of_entry(entry))


def class_body_names(package: Package) -> Iterator[Finding]:
    """Yield each member in core's record that a class body gives a value of its own.

    A country package sets the attributes of core's classes in this way.
    """
    recorded = package.core.deprecated.members
    for class_scope in package.scopes():
        if class_scope.kind is not Kind.CLASS:
            continue
        for name in recorded.keys() & class_scope.bindings.keys():
            replaced = package.core_classes_after(class_scope)
            for member, entry in recorded[name]:
                if member.owner in replaced:
                    path, holder = class_scope.module.path, class_scope.name
                    yield Finding(path, holder, name, instead_of_entry(entry))


def star_import_names(package: Package) -> Iterator[Finding]:
    """Yield each deprecated name that a star import hands to a function.

    The import can be of the package's own module, which star-imports core's.
    """
    names = package.core.deprecated
    for module in package.checked:
        found = {
            _finding(scope, ast.Name(name), instead_of_entry(entry))
            for name, scope in module.reads
            if name in module.watched.names
            and (entry := names.entry(Place(module.name, name))) is not None
        }
        yield from found


def _entry_of_use(
    package: Package, use: MemberUse, scope: Scope
) -> DeprecatedName | None:
    """Return the entry of the name that an expression reads or sets, if it has one."""
    names = package.core.deprecated
    watched = scope.module.watched
    for name in package.sources.names_given(use, scope):
        if name in watched.names:
            for meaning in package.sources.meanings(use.holder, scope):
                if isinstance(meaning, ModuleObject):
                    entry = names.entry(Place(meaning.name, name))
                    if entry is not None:
                        return entry
        for member, entry in names.members.get(name, ()):
            if is_member(package, member, use.holder, scope):
                return entry
    return None


# --- import paths -----------------------------------------------------------


def import_paths(package: Package) -> Iterator[Finding]:
    """Yield each import from a module of core's that isn't public.

    Each has the name's path in a public module, or says that it has none. An import
    that has an entry in core's record is left to ``deprecated_names``.
    """
    names = package.core.deprecated
    for scope in package.scopes():
        for place, statement in _imported(scope):
            if not names.is_deprecated_path(place) or names.entry(place) is not None:
                continue
            outermost = _outermost(place.module, statement)
            instead = _instead_of_path(package, place, scope, outermost)
            yield _finding(scope, statement, instead)


def modules_of_core(package: Package) -> Iterator[Finding]:
    """Yield each read of a module of core's that isn't public and has no import.

    ``import policyengine_core`` gives every module that another import loads.
    """
    for module in package.checked:
        if not module.imported_from_core:
            continue
        imported = _imported_modules(package, module)
        for scope in module.scope.walk():
            for use in scope.uses:
                path = f"{CORE_PACKAGE}.{use.member}"
                if (
                    path not in imported
                    and package.core.deprecated.is_module_of_core(path)
                    and ModuleObject(CORE_PACKAGE)
                    in package.sources.meanings(use.holder, scope)
                ):
                    place = Place(CORE_PACKAGE, str(use.member))
                    instead = _instead_of_path(package, place, scope)
                    yield _finding(scope, use.expression, instead)


def _imported_modules(package: Package, module: Module) -> set[str]:
    """Return core's modules that a file imports, whose rows tell what it reads."""
    found = set()
    for scope in module.scope.walk():
        for place, statement in _imported(scope):
            definition = package.core.deprecated.definition(place)
            if definition is not None and definition.name is None:
                found.add(definition.module)
                found.add(_outermost(definition.module, statement))
    return found


def _outermost(module: str, statement: ast.AST) -> str:
    """Return the module below core's top level that an import gives with another.

    ``import core.simulations.helpers`` gives ``core.simulations`` too.
    """
    if isinstance(statement, ast.Import) and not statement.names[0].asname:
        return ".".join(module.split(".")[:2])
    return ""


def _instead_of_path(
    package: Package, path: Place, scope: Scope, outermost: str = ""
) -> str:
    """Say what to use instead of an import path that isn't public.

    A module is told by the names that the file reads from it, or from ``outermost``,
    a module above it that the import gives too.
    """
    names = package.core.deprecated
    read: set[Place] = set()
    imported = names.definition(path)
    if imported is not None and imported.name is None:
        read = package.places_read_from(outermost or imported.module, scope.module)
    return names.instead_of(path, read, for_country=package.defines_a_system)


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
