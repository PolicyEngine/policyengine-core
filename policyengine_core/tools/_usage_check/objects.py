"""Tell whether an object, or a called function, is one that core defines."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.core_names import is_core_class
from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    FunctionObject,
    Instance,
    Meaning,
    ModuleObject,
    OtherObject,
    Place,
    SuperOf,
    parsed,
)
from policyengine_core.tools._usage_check.source import ImportedName, Parameter, Scope

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.tools._usage_check.deprecated import Argument, Member
    from policyengine_core.tools._usage_check.package import Package


# The libraries whose names say nothing of an object that is annotated with them, such
# as ``collections.abc.Callable``.
LIBRARIES_OF_ANNOTATIONS = frozenset({"typing", "collections"})


def is_member(package: Package, member: Member, holder: ast.expr, scope: Scope) -> bool:
    """Whether an object's member is one that a class of core's defines."""
    answers = {
        _has_member(package, member, meaning)
        for meaning in package.sources.meanings(holder, scope)
    }
    if True in answers or None not in answers:
        return True in answers
    return _is_member_by_name(package, member, holder, scope)


def _has_member(package: Package, member: Member, holder: Meaning) -> bool | None:
    """Whether an object has a member from a class, or None when that isn't told."""
    if isinstance(holder, ModuleObject | FunctionObject | OtherObject):
        return False
    if not isinstance(holder, ClassObject | Instance | SuperOf):
        return None
    sources, scope = package.sources, holder.scope
    orders = [sources.lookup_order(scope)]
    if isinstance(holder, SuperOf):
        orders = package.orders_after(scope)
    is_defined = False
    for order in orders:
        is_unrelated = member.owner not in order
        definer = sources.first_with(
            member.name,
            [
                each
                for each in order
                if is_unrelated or not package.only_sets(each, member.name)
            ],
        )
        is_defined |= definer is not None
        if definer is None or not is_core_class(definer):
            continue
        # A core class that replaces another's method passes the call on.
        if member.owner in order or definer is sources.definer(
            member.owner, member.name
        ):
            return True
    is_told = is_core_class(scope) or package.has_nothing_of_cores(scope)
    return False if is_defined or is_told else None


def _is_member_by_name(
    package: Package, member: Member, holder: ast.expr, scope: Scope
) -> bool:
    """Tell an object that the files don't by its name, or else by its member's.

    Core's functions take a ``ParameterNode`` as ``parameters``. An object that has a
    name of its own counts only if nothing else has such a member.
    """
    given, scope = _given(holder, scope)
    if _is_annotated_as_anothers(package, given, scope):
        return False
    name = ""
    match given:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            pass
    classes = package.core.names_of_objects.get(name)
    if not classes:
        return package.is_only_cores(member.owner, member.name)
    answers = {
        _has_member(package, member, Instance(each))
        for each in classes
        if package.sources.definer(each, member.name) is not None
    }
    return answers == {True}


def _given(holder: ast.expr, scope: Scope) -> tuple[ast.expr | None, Scope]:
    """Return the expression that gave an object its name, with its scope.

    There is none when several did, or something that isn't an expression.
    """
    followed: set[tuple[Scope, str]] = set()
    while True:
        match holder:
            case ast.Call(func=function):
                # ``parameters(period)`` has the values on a date, with the same
                # members.
                holder = function
            case ast.Name(id=name) if (found := scope.lookup(name)) is not None:
                bindings, scope = found
                if any(isinstance(each, Parameter) for each in bindings):
                    return holder, scope
                if (scope, name) in followed or len(bindings) != 1:
                    return None, scope
                followed.add((scope, name))
                if not isinstance(bindings[0], ast.expr):
                    return None, scope
                holder = bindings[0]
            case _:
                return holder, scope


def _is_annotated_as_anothers(
    package: Package, given: ast.expr | None, scope: Scope
) -> bool:
    """Whether a parameter's annotation names only classes that come with Python.

    Another library's class can be based on core's, as a country package's are.
    """
    if not isinstance(given, ast.Name):
        return False
    match scope.bindings.get(given.id):
        case [Parameter(annotation=ast.expr() as annotation)]:
            classes = list(_classes_in(annotation))
        case _:
            return False
    return bool(classes) and all(
        isinstance(meaning, OtherObject)
        and meaning.is_standard
        and meaning.library not in LIBRARIES_OF_ANNOTATIONS
        and ast.unparse(each) != "object"
        for each in classes
        for meaning in package.sources.meanings(each, scope.outer or scope)
    )


def _classes_in(annotation: ast.expr) -> Iterator[ast.expr]:
    """Yield each class that an annotation allows, except for None."""
    match annotation:
        case ast.Constant(value=str() as text):
            quoted = parsed(text)
            yield from () if quoted is None else _classes_in(quoted)
        case ast.BinOp(left=first, op=ast.BitOr(), right=second):
            yield from _classes_in(first)
            yield from _classes_in(second)
        case ast.Subscript(value=generic, slice=inner):
            parts = inner.elts if isinstance(inner, ast.Tuple) else [inner]
            is_choice = ast.unparse(generic).rpartition(".")[2] in {"Optional", "Union"}
            for each in parts if is_choice else [generic]:
                yield from _classes_in(each)
        case ast.Constant(value=None):
            pass
        case _:
            yield annotation


def calls(package: Package, method: Member, call: ast.Call, scope: Scope) -> bool:
    """Whether a call reaches a method of core's.

    A class of the package can have a method of its own that passes the call on.
    """
    called = call.func
    if not isinstance(called, ast.Attribute) or called.attr != method.name:
        return False
    return is_member(package, method, called.value, scope) or any(
        isinstance(each, ClassObject | Instance)
        and _is_passed_on(package, method, each.scope)
        for each in package.sources.meanings(called.value, scope)
    )


def _is_passed_on(package: Package, method: Member, class_scope: Scope) -> bool:
    """Whether a class based on core's passes a call of its method on to core's."""
    order = package.sources.lookup_order(class_scope)
    return method.owner in order and all(
        _passes_its_argument_on(package, each, method.name)
        for each in order[: order.index(method.owner)]
        if not is_core_class(each) and package.defines([each], method.name)
    )


def _passes_its_argument_on(package: Package, class_scope: Scope, name: str) -> bool:
    """Whether a method gives the next class's method what it is given, unchanged."""
    given = [
        [
            scope.lookup(each.id) if isinstance(each, ast.Name) else None
            for each in values
        ]
        for call, scope in class_scope.module.watched_calls
        if scope.name == f"{class_scope.name}.{name}"
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == name
        and any(
            isinstance(each, SuperOf)
            for each in package.sources.meanings(call.func.value, scope)
        )
        for values in [[*call.args, *(keyword.value for keyword in call.keywords)]]
    ]
    return bool(given) and all(
        found is not None and all(isinstance(each, Parameter) for each in found[0])
        for values in given
        for found in values
    )


def passes_argument(
    package: Package, call: ast.Call, argument: Argument, scope: Scope
) -> bool:
    """Whether a call passes an argument to the function that has deprecated it."""
    function = argument.function
    called, scope = _called(call, scope)
    if isinstance(function, Place):
        is_called = _place_of(package, called, scope) == function
    elif isinstance(called, ast.Attribute) and called.attr == function.name:
        is_called = is_member(package, function, called.value, scope)
    else:
        is_constructor = function.name == "__init__"
        is_called = is_constructor and _makes(package, function, called, scope)
    parameter = argument.parameter
    if not is_called:
        return False
    if any(keyword.arg == parameter.name for keyword in call.keywords):
        return True
    if parameter.position is None:
        return False
    # The object or class that a method is called on takes its first parameter.
    is_bound = argument.receiver == "cls" or (
        argument.receiver == "self"
        and not _is_on_class(package, function, called, scope)
    )
    position = parameter.position - is_bound
    before = call.args[: position + 1]
    return len(before) > position and not any(
        isinstance(each, ast.Starred) for each in before
    )


def _makes(
    package: Package, constructor: Member, called: ast.expr, scope: Scope
) -> bool:
    """Whether a call makes an object with the constructor of a core class."""
    return any(
        isinstance(each, ClassObject)
        and constructor.owner in package.sources.lookup_order(each.scope)
        and _has_member(package, constructor, each) is True
        for each in package.sources.meanings(called, scope)
    )


def _called(call: ast.Call, scope: Scope) -> tuple[ast.expr, Scope]:
    """Return what a call names, with its scope: ``period`` after ``make = period``."""
    called, followed = call.func, {""}
    while isinstance(called, ast.Name) and called.id not in followed:
        followed.add(called.id)
        match scope.lookup(called.id):
            case [ast.Name() | ast.Attribute() as given], holder:
                called, scope = given, holder
    return called, scope


def _is_on_class(
    package: Package, function: Place | Member, called: ast.expr, scope: Scope
) -> bool:
    """Whether a method is called on its class, and is passed its object."""
    if not isinstance(called, ast.Attribute) or called.attr != function.name:
        return False
    meanings = package.sources.meanings(called.value, scope)
    return any(isinstance(each, ClassObject) for each in meanings)


def _place_of(package: Package, called: ast.expr, scope: Scope) -> Place | None:
    """Return the place that defines a module's function, by the name of a call."""
    places: list[Place] = []
    match called:
        case ast.Name(id=name):
            bindings, holder = scope.lookup(name) or ([], scope.module.scope)
            if holder is scope.module.scope:
                places = package.sources.places(scope.module.name, name)
            elif isinstance(bindings[0], ImportedName) and bindings[0].name:
                places = package.sources.places(bindings[0].module, bindings[0].name)
        case ast.Attribute(value=holder, attr=name):
            for meaning in package.sources.meanings(holder, scope):
                if isinstance(meaning, ModuleObject):
                    places = package.sources.places(meaning.name, name)
    return places[-1] if places else None
