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
    from collections.abc import Callable

    from policyengine_core.tools._usage_check.follow import Meaning, Sources
    from policyengine_core.tools._usage_check.source import Binding


def _passes_a_function_that_returns_nothing(
    sources: Sources, call: ast.Call, scope: Scope
) -> bool:
    values = [*call.args, *(keyword.value for keyword in call.keywords)]
    given = [_functions(sources, value, scope) for value in values]
    return any(
        functions
        and all(each is not None and each.returns_nothing for each in functions)
        for functions in given
    )


def _functions(sources: Sources, value: ast.expr, scope: Scope) -> list[Scope | None]:
    """Return each function that a value can be, and None for anything else."""
    match value:
        case ast.Name(id=name):
            bindings, _holder = scope.lookup(name) or ([], scope)
            return [
                function
                for each in bindings
                for function in (
                    _functions_of_module(sources, each.module, each.name)
                    if isinstance(each, ImportedName) and each.name
                    else _as_functions([each])
                )
            ]
        case ast.Attribute(value=holder, attr=name):
            return [
                function
                for meaning in sources.meanings(holder, scope)
                for function in _functions_of_object(sources, meaning, name)
            ]
    return [None]


def _functions_of_object(
    sources: Sources, holder: Meaning, name: str
) -> list[Scope | None]:
    if isinstance(holder, ModuleObject):
        return _functions_of_module(sources, holder.name, name)
    if isinstance(holder, ClassObject | Instance):
        definer = sources.definer(holder.scope, name)
        if definer is not None:
            return _as_functions(definer.bindings.get(name, []))
    return [None]


def _functions_of_module(
    sources: Sources, module: str, name: str
) -> list[Scope | None]:
    for place in sources.places(module, name)[-1:]:
        file = sources.module(place.module)
        if file is not None and place.name is not None:
            return _as_functions(file.scope.bindings.get(place.name, []))
    return [None]


def _as_functions(bindings: list[Binding]) -> list[Scope | None]:
    return [
        each if isinstance(each, Scope) and each.kind is Kind.FUNCTION else None
        for each in bindings
    ] or [None]


# The entries of the kind ``call`` that have a name in words, which starts with the
# method's path: whether a call of the method is deprecated.
CALLS_BY_FORM: dict[str, Callable[[Sources, ast.Call, Scope], bool]] = {
    "policyengine_core.TaxBenefitSystem.modify_parameters with a function that "
    "returns no parameter tree": _passes_a_function_that_returns_nothing,
}


def path_of(name: str) -> str:
    """Return the path in core that an entry's name is, or starts with."""
    return name.partition(" ")[0] if name in CALLS_BY_FORM else name
