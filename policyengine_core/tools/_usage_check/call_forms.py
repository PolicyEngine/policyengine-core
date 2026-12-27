"""Find the calls that an entry of the record describes in words.

Such an entry is about what a call passes, and not about an argument by its name.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.follow import (
    ClassObject,
    Instance,
    ModuleObject,
)
from policyengine_core.tools._usage_check.source import ImportedName, Kind, Scope

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from policyengine_core.tools._usage_check.follow import Sources


def functions_named(holder: Scope | None, name: str) -> list[Scope]:
    """Return the functions that a module or class defines under a name."""
    bindings = [] if holder is None else holder.bindings.get(name, [])
    return [
        each
        for each in bindings
        if isinstance(each, Scope) and each.kind is Kind.FUNCTION
    ]


def _passes_a_function_that_returns_nothing(
    sources: Sources, call: ast.Call, scope: Scope
) -> bool:
    values = [*call.args, *(keyword.value for keyword in call.keywords)]
    return any(
        function.returns_nothing
        for value in values
        for function in _functions(sources, value, scope)
    )


def _functions(sources: Sources, value: ast.expr, scope: Scope) -> Iterator[Scope]:
    """Yield each function that a name, or an attribute, stands for."""
    match value:
        case ast.Name(id=name):
            bindings, holder = scope.lookup(name) or ([], scope)
            yield from functions_named(holder, name)
            for each in bindings:
                if isinstance(each, ImportedName) and each.name:
                    yield from _functions_of_module(sources, each.module, each.name)
        case ast.Attribute(value=holder, attr=name):
            for meaning in sources.meanings(holder, scope):
                if isinstance(meaning, ModuleObject):
                    yield from _functions_of_module(sources, meaning.name, name)
                elif isinstance(meaning, ClassObject | Instance):
                    yield from functions_named(
                        sources.definer(meaning.scope, name), name
                    )


def _functions_of_module(sources: Sources, module: str, name: str) -> list[Scope]:
    for place in sources.places(module, name)[-1:]:
        file = sources.module(place.module)
        if file is not None and place.name is not None:
            return functions_named(file.scope, place.name)
    return []


# The entries of the kind ``call`` that have a name in words, which starts with the
# method's path: whether a call of the method is deprecated.
CALLS_BY_FORM: dict[str, Callable[[Sources, ast.Call, Scope], bool]] = {
    "policyengine_core.TaxBenefitSystem.modify_parameters with a function that "
    "returns no parameter tree": _passes_a_function_that_returns_nothing,
}


def path_of(name: str) -> str:
    """Return the path in core that an entry's name is, or starts with."""
    return name.partition(" ")[0] if name in CALLS_BY_FORM else name
