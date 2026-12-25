"""Tell what an expression in formula code is, such as a simulation or a parameter.

A formula's own parameters are known by position. Everything else is followed from
there: through attributes and calls, local names, the arguments that a helper is
called with, and what a helper returns. A name that leads nowhere counts as what the
country packages use that name for, such as ``simulation``.
"""

from __future__ import annotations

import ast
from enum import Enum, auto
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules.modules import (
    SYSTEM_CLASS,
    Element,
    ImportedName,
    Origin,
    Parameter,
    Place,
    Scope,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from policyengine_core.tools._formula_rules.modules import (
        FormulaCode,
        FormulaFunction,
        Value,
    )


class Kind(Enum):
    """What an expression in formula code can be."""

    POPULATION = auto()
    SIMULATION = auto()
    SYSTEM = auto()
    CURRENT_LAW_SYSTEM = auto()
    # The whole parameter tree, and a part of it, before a date is given.
    PARAMETERS = auto()
    PARAMETER = auto()
    # The same two at a date.
    DATED_PARAMETERS = auto()
    DATED_PARAMETER = auto()
    # Every value a parameter has had, with its dates.
    PARAMETER_HISTORY = auto()
    HOLDER = auto()
    VARIABLES = auto()
    VARIABLE = auto()
    # None of these, as the code shows: a calculated value, or an object of a class
    # of the package. Its name then says nothing.
    OTHER = auto()


SYSTEMS = frozenset({Kind.SYSTEM, Kind.CURRENT_LAW_SYSTEM})
UNDATED = frozenset({Kind.PARAMETERS, Kind.PARAMETER})
DATED = frozenset({Kind.DATED_PARAMETERS, Kind.DATED_PARAMETER})
PARAMETER_KINDS = UNDATED | DATED | {Kind.PARAMETER_HISTORY}

SIMULATION_CLASSES = frozenset({"Simulation", "Microsimulation"})
SYSTEM_CLASSES = frozenset({SYSTEM_CLASS, "TaxBenefitSystem"})
_COPIES = frozenset({"copy", "deepcopy", "copy.copy", "copy.deepcopy"})
# Expressions that give a value of their own, whatever their parts are.
_VALUES = (
    ast.BinOp,
    ast.Compare,
    ast.Dict,
    ast.DictComp,
    ast.JoinedStr,
    ast.List,
    ast.ListComp,
    ast.Set,
    ast.SetComp,
    ast.Tuple,
    ast.UnaryOp,
)
_PLAIN_CLASSES = frozenset({"bool", "dict", "float", "int", "list", "str", "tuple"})
# What core's model_api gives formulas to calculate values with.
_VALUE_FUNCTIONS = frozenset(
    {
        "add",
        "amount_between",
        "amount_over",
        "and_",
        "any_",
        "apply_thresholds",
        "between",
        "concat",
        "for_each_variable",
        "is_in",
        "max_",
        "min_",
        "not_",
        "or_",
        "random",
        "round_",
        "select",
        "switch",
        "where",
        *_PLAIN_CLASSES,
    }
)

_ATTRIBUTE_OF_ANYTHING = {
    "simulation": Kind.SIMULATION,
    "parent_branch": Kind.SIMULATION,
    "tax_benefit_system": Kind.SYSTEM,
    "current_law_system": Kind.CURRENT_LAW_SYSTEM,
    "base_tax_benefit_system": Kind.CURRENT_LAW_SYSTEM,
    "default_tax_benefit_system_instance": Kind.CURRENT_LAW_SYSTEM,
}
_ATTRIBUTE_OF_A_SYSTEM = {
    "parameters": Kind.PARAMETERS,
    "variables": Kind.VARIABLES,
}
_METHOD_OF_ANYTHING = {
    "get_branch": Kind.SIMULATION,
    "temporary_branch": Kind.SIMULATION,
    "current_law_simulation": Kind.SIMULATION,
    "get_holder": Kind.HOLDER,
    "get_variable": Kind.VARIABLE,
    "get_parameters_at_instant": Kind.DATED_PARAMETERS,
}
HISTORY = "values_list"
# Methods that give the parts of a parameter node, or of its dictionary of children.
ENUMERATIONS = frozenset({"get_descendants", "items", "keys", "values"})
_NAMES = {
    "simulation": Kind.SIMULATION,
    "sim": Kind.SIMULATION,
    "system": Kind.SYSTEM,
    "tax_benefit_system": Kind.SYSTEM,
    "tbs": Kind.SYSTEM,
    "parameters": Kind.PARAMETERS,
    "holder": Kind.HOLDER,
}
_NAME_ENDINGS = {
    "_simulation": Kind.SIMULATION,
    "_sim": Kind.SIMULATION,
    "_system": Kind.SYSTEM,
    "_tbs": Kind.SYSTEM,
    "_holder": Kind.HOLDER,
}


def attribute_read(node: ast.AST) -> tuple[ast.expr, str] | None:
    """Return the object and the attribute's name, for ``x.name`` or ``getattr``."""
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        return node.value, node.attr
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        return node.args[0], node.args[1].value
    return None


def is_dynamic_read(node: ast.AST) -> bool:
    """Whether a node is ``getattr`` with a name that the source text doesn't give."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and attribute_read(node) is None
    )


class Kinds:
    """The kind of each expression in a package's formula code."""

    def __init__(self, code: FormulaCode) -> None:
        self._code = code
        self._package = code.package
        self._of_names: dict[tuple[Scope, str], Kind | None] = {}
        self._of_returns: dict[Scope, Kind | None] = {}
        self._of_instances: dict[Scope, Kind | None] = {}

    def of(self, expression: ast.expr, scope: Scope) -> Kind | None:
        """Return what an expression in a scope's code is, or None if unknown."""
        read = attribute_read(expression)
        if read is not None:
            return self._of_attribute(expression, *read, scope)
        if isinstance(expression, ast.Name):
            return self._of_name(expression.id, scope)
        if isinstance(expression, ast.Call):
            return self._of_call(expression, scope)
        if isinstance(expression, ast.Subscript):
            return self._of_item(expression.value, scope)
        if isinstance(expression, _VALUES) or (
            isinstance(expression, ast.Constant) and expression.value is not None
        ):
            return Kind.OTHER
        parts: list[ast.expr] = []
        if isinstance(expression, ast.IfExp):
            parts = [expression.body, expression.orelse]
        elif isinstance(expression, ast.BoolOp):
            parts = expression.values
        elif isinstance(expression, ast.NamedExpr):
            parts = [expression.value]
        return _combined(self.of(part, scope) for part in parts)

    def _of_origin(self, origin: Origin) -> Kind | None:
        if not isinstance(origin, Place):
            return None
        if self._code.own_system.holds(origin):
            kind = self._of_value(origin.value, origin.scope)
            return Kind.CURRENT_LAW_SYSTEM if kind is Kind.SYSTEM else kind
        return self._of_value(origin.value, origin.scope)

    def _of_value(self, value: Value, scope: Scope) -> Kind | None:
        if isinstance(value, Parameter):
            return self._of_parameter(value, scope)
        if isinstance(value, Element):
            return self._of_element(value.of, scope)
        if isinstance(value, ImportedName):
            module = self._package.module(value.module)
            if module is None or value.name is None:
                return None
            return _combined(
                self._of_origin(origin)
                for origin in self._package.member(module, value.name)
            )
        return self.of(value, scope) if isinstance(value, ast.expr) else None

    def _of_name(self, name: str, scope: Scope) -> Kind | None:
        visible = scope.visible(name)
        if visible is None:
            origins = self._package.origins(ast.Name(name, ast.Load()), scope)
            return _combined(map(self._of_origin, origins)) or _by_convention(name)
        owner, values = visible
        key = (owner, name)
        if key not in self._of_names:
            # A value can use the name's earlier value: p = p(period).
            self._of_names[key] = None
            for value in values:
                kind = self._of_value(value, owner)
                self._of_names[key] = _combined((self._of_names[key], kind))
            if self._of_names[key] is None and not _is_definition(values):
                self._of_names[key] = _by_convention(name)
        return self._of_names[key]

    def _of_parameter(self, parameter: Parameter, scope: Scope) -> Kind | None:
        function = self._code.functions.get(scope)
        if function is None:
            return _by_convention(parameter.name)
        if function.is_formula and parameter.position in {0, 2}:
            return Kind.PARAMETERS if parameter.position else Kind.POPULATION
        passed = [
            self.of(argument, caller)
            for argument, caller in arguments_for(function, parameter)
        ]
        return (
            _combined(passed)
            or self._of_annotation(parameter, scope)
            or _by_convention(parameter.name)
        )

    def _of_annotation(self, parameter: Parameter, scope: Scope) -> Kind | None:
        annotation = parameter.annotation
        if annotation is None:
            return None
        built = self.instance_of(annotation, scope)
        if built is not None:
            return built
        plain = any(
            origin == "numpy.ndarray" or origin in _PLAIN_CLASSES
            if isinstance(origin, str)
            else isinstance(origin, Scope) and origin.is_class
            for origin in self._package.origins(annotation, scope)
        )
        return Kind.OTHER if plain else None

    def _of_element(self, whole: ast.expr, scope: Scope) -> Kind | None:
        return Kind.DATED_PARAMETER if self.of(whole, scope) in DATED else None

    def _of_attribute(
        self, node: ast.expr, owner: ast.expr, name: str, scope: Scope
    ) -> Kind | None:
        kind = self.of(owner, scope)
        if name in _ATTRIBUTE_OF_ANYTHING and kind not in PARAMETER_KINDS:
            return _ATTRIBUTE_OF_ANYTHING[name]
        if name == "baseline" and kind not in {Kind.PARAMETER, Kind.DATED_PARAMETER}:
            return Kind.CURRENT_LAW_SYSTEM if kind is Kind.SYSTEM else kind
        if kind is not None:
            return _attribute_of(kind, name)
        if not isinstance(node, ast.Attribute):
            return None
        origins = self._package.origins(node, scope)
        return _combined(
            self._of_origin(origin)
            for origin in origins
            if not (isinstance(origin, Place) and origin.value is node)
        )

    def _of_item(self, whole: ast.expr, scope: Scope) -> Kind | None:
        read = attribute_read(whole)
        if read is not None and read[1] == "branches":
            return Kind.SIMULATION
        kind = self.of(whole, scope)
        if kind is Kind.VARIABLES:
            return Kind.VARIABLE
        if kind in UNDATED:
            return Kind.PARAMETER
        return Kind.DATED_PARAMETER if kind in DATED else None

    def _of_call(self, call: ast.Call, scope: Scope) -> Kind | None:
        if is_dynamic_read(call) and call.args:
            return self._of_item(call.args[0], scope)
        read = attribute_read(call.func)
        if read is not None:
            kind = self._of_method_call(*read, scope)
            if kind is not None:
                return kind
        else:
            kind = self.of(call.func, scope)
            if kind in UNDATED or kind is Kind.DATED_PARAMETERS:
                return dated(kind)
            if kind is Kind.POPULATION:
                return Kind.OTHER
        return _combined(
            self._of_result(origin, call, scope)
            for origin in self._package.origins(call.func, scope)
        )

    def _of_method_call(self, owner: ast.expr, name: str, scope: Scope) -> Kind | None:
        kind = self.of(owner, scope)
        if name in _METHOD_OF_ANYTHING and kind not in PARAMETER_KINDS:
            return _METHOD_OF_ANYTHING[name]
        if name == "clone":
            return kind
        if name == "get":
            return self._of_item(owner, scope)
        if kind in UNDATED:
            return _of_parameter_method(kind, name)
        if kind in SYSTEMS and name == "parameters":
            return Kind.DATED_PARAMETERS
        gives_a_value = kind is Kind.POPULATION or kind in DATED
        return Kind.OTHER if gives_a_value and name not in ENUMERATIONS else None

    def _of_result(self, origin: Origin, call: ast.Call, scope: Scope) -> Kind | None:
        if isinstance(origin, Scope):
            if origin.is_class:
                return self._of_instance(origin) or Kind.OTHER
            return self._of_return(origin)
        if not isinstance(origin, str):
            return None
        if origin in _COPIES:
            return self.of(call.args[0], scope) if call.args else None
        if origin in _VALUE_FUNCTIONS or origin.startswith(("numpy.", "pandas.")):
            return Kind.OTHER
        return _built_by(origin)

    def _of_return(self, function: Scope) -> Kind | None:
        if function not in self._of_returns:
            self._of_returns[function] = None
            if isinstance(function.node, ast.Lambda):
                returned = [function.node.body]
            else:
                returned = [
                    node.value
                    for node in function.nodes
                    if isinstance(node, ast.Return) and node.value is not None
                ]
            self._of_returns[function] = _combined(
                self.of(value, function) for value in returned
            )
        return self._of_returns[function]

    def _of_instance(self, built: Scope) -> Kind | None:
        """Return the kind of a class's instances, by its name or its bases' names."""
        if built not in self._of_instances and isinstance(built.node, ast.ClassDef):
            self._of_instances[built] = _built_by(built.node.name)
            for base in built.node.bases:
                self._of_instances[built] = _combined(
                    (self._of_instances[built], self.instance_of(base, built))
                )
        return self._of_instances.get(built)

    def instance_of(self, called: ast.expr, scope: Scope) -> Kind | None:
        """Return what calling a class builds, if a simulation or a system."""
        return _combined(
            self._of_instance(origin)
            if isinstance(origin, Scope)
            else _built_by(origin)
            for origin in self._package.origins(called, scope)
            if isinstance(origin, str)
            or (isinstance(origin, Scope) and origin.is_class)
        )


def _of_parameter_method(kind: Kind | None, name: str) -> Kind | None:
    if name == "get_child":
        return Kind.PARAMETER
    if name in ENUMERATIONS:
        return None
    # Any other name is a child, and the call gives it a date.
    return dated(kind) if name == "get_at_instant" else Kind.DATED_PARAMETER


def dated(kind: Kind | None) -> Kind:
    """Return what an undated part of the parameter tree is once it has a date."""
    whole = kind in {Kind.PARAMETERS, Kind.DATED_PARAMETERS}
    return Kind.DATED_PARAMETERS if whole else Kind.DATED_PARAMETER


def arguments_for(
    function: FormulaFunction, parameter: Parameter
) -> Iterator[tuple[ast.expr, Scope]]:
    """Yield what each known call of a function passes for one of its parameters."""
    # A class method's call doesn't pass the class.
    names = function.scope.parameter_names
    position = parameter.position - (1 if names[:1] == ["cls"] else 0)
    for site in function.call_sites:
        positional = site.call.args
        if 0 <= position < len(positional) and not any(
            isinstance(argument, ast.Starred) for argument in positional
        ):
            yield positional[position], site.scope
        for keyword in site.call.keywords:
            if keyword.arg == parameter.name:
                yield keyword.value, site.scope


def _is_definition(values: Iterable[Value]) -> bool:
    return any(isinstance(value, Scope) for value in values)


def _built_by(class_name: str) -> Kind | None:
    name = class_name.rpartition(".")[2]
    if name in SIMULATION_CLASSES:
        return Kind.SIMULATION
    return Kind.SYSTEM if name in SYSTEM_CLASSES else None


def _by_convention(name: str) -> Kind | None:
    if name in _NAMES:
        return _NAMES[name]
    return next(
        (kind for ending, kind in _NAME_ENDINGS.items() if name.endswith(ending)), None
    )


def _attribute_of(kind: Kind, name: str) -> Kind | None:
    """Return what an attribute of an object of a known kind is."""
    if kind in SYSTEMS:
        return _ATTRIBUTE_OF_A_SYSTEM.get(name)
    if kind in UNDATED:
        return Kind.PARAMETER_HISTORY if name == HISTORY else Kind.PARAMETER
    if kind in DATED:
        return Kind.DATED_PARAMETER
    if kind is Kind.POPULATION:
        # Another entity's population, such as person.household.
        return Kind.POPULATION
    return Kind.VARIABLE if kind is Kind.HOLDER and name == "variable" else None


def _combined(kinds: Iterable[Kind | None]) -> Kind | None:
    """Return the first kind known, or its dated form if any of the kinds is dated."""
    found = [kind for kind in kinds if kind is not None]
    known = [kind for kind in found if kind is not Kind.OTHER]
    if not known:
        return Kind.OTHER if found else None
    if known[0] in UNDATED and any(kind in DATED for kind in known):
        return dated(known[0])
    return known[0]
