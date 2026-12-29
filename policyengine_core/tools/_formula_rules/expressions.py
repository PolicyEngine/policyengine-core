"""Tell what an expression in formula code is, such as a simulation or a parameter.

A formula's own parameters are known by position. Everything else is followed from
there: through attributes and calls, local names, the arguments that a helper is
called with, its annotations, and what a helper returns. A name that leads nowhere
counts as what the country packages use that name for, such as ``simulation``.
"""

from __future__ import annotations

import ast
import builtins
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
    # None of these, as the code shows, so its name says nothing. A calculated value,
    # which gives only such values, and an object that can hold anything.
    VALUE = auto()
    OBJECT = auto()


SYSTEMS = frozenset({Kind.SYSTEM, Kind.CURRENT_LAW_SYSTEM})
UNDATED = frozenset({Kind.PARAMETERS, Kind.PARAMETER})
DATED = frozenset({Kind.DATED_PARAMETERS, Kind.DATED_PARAMETER})
PARAMETER_KINDS = UNDATED | DATED | {Kind.PARAMETER_HISTORY}
OTHERS = frozenset({Kind.VALUE, Kind.OBJECT})

# What an item of each kind is. An item of any other kind can be anything.
_ITEM_OF = {
    Kind.VARIABLES: Kind.VARIABLE,
    Kind.PARAMETERS: Kind.PARAMETER,
    Kind.PARAMETER: Kind.PARAMETER,
    Kind.DATED_PARAMETERS: Kind.DATED_PARAMETER,
    Kind.DATED_PARAMETER: Kind.DATED_PARAMETER,
    Kind.VALUE: Kind.VALUE,
}

SIMULATION_CLASSES = frozenset({"Simulation", "Microsimulation"})
SYSTEM_CLASSES = frozenset({SYSTEM_CLASS, "TaxBenefitSystem"})
_COPIES = frozenset(
    {"copy", "deepcopy", "copy.copy", "copy.deepcopy", "dataclasses.replace"}
)
_CALCULATIONS = (ast.BinOp, ast.Compare, ast.JoinedStr, ast.UnaryOp)
_COLLECTIONS = (
    ast.Dict,
    ast.DictComp,
    ast.GeneratorExp,
    ast.List,
    ast.ListComp,
    ast.Set,
    ast.SetComp,
    ast.Tuple,
)
_VALUE_CLASSES = frozenset({"bool", "float", "int", "str"})
_COLLECTION_CLASSES = frozenset({"dict", "list", "set", "tuple"})
# Classes that say nothing about an object.
_ANY_CLASS = frozenset(
    {
        "object",
        "collections.abc.Callable",
        "typing.Any",
        "typing.Callable",
        "typing.Protocol",
        "typing_extensions.Protocol",
    }
)
_LIBRARIES_OF_VALUES = ("numpy.", "pandas.")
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
        *_VALUE_CLASSES,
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


def _has_a_value_of_its_own(expression: ast.expr) -> bool:
    """Whether an expression gives a new value, whatever its parts are."""
    if isinstance(expression, ast.Constant):
        return expression.value is not None
    return isinstance(expression, (*_CALCULATIONS, *_COLLECTIONS))


def values_given_by(expression: ast.expr) -> list[ast.expr]:
    """Return the expressions that one gives as they are, such as ``a or b``'s two."""
    values: list[ast.expr] = []
    if isinstance(expression, ast.IfExp):
        values = [expression.body, expression.orelse]
    elif isinstance(expression, ast.BoolOp):
        values = expression.values
    elif isinstance(expression, ast.NamedExpr):
        values = [expression.value]
    return [value for value in values if not is_none(value)]


def is_none(value: Value) -> bool:
    """Whether a value is ``None``, which says nothing about what a name is for."""
    return isinstance(value, ast.Constant) and value.value is None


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
        self._following: set[Origin] = set()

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
        if _has_a_value_of_its_own(expression):
            return Kind.OBJECT if isinstance(expression, _COLLECTIONS) else Kind.VALUE
        return _combined(self.of(part, scope) for part in values_given_by(expression))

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
            kinds: list[Kind | None] = []
            for value in values:
                if not is_none(value):
                    kinds.append(self._of_value(value, owner))
                    self._of_names[key] = _combined(kinds)
            if not any(kinds) and not _is_settled(values):
                self._of_names[key] = _by_convention(name)
        return self._of_names[key]

    def _of_parameter(self, parameter: Parameter, scope: Scope) -> Kind | None:
        function = self._code.functions.get(scope)
        if function is None:
            return _by_convention(parameter.name)
        if function.is_formula and parameter.position in {0, 2}:
            return Kind.PARAMETERS if parameter.position else Kind.POPULATION
        annotated = None
        if parameter.annotation is not None:
            annotated = self._of_annotation(parameter.annotation, scope)
        if annotated in OTHERS:
            # What a call passes can be known by its name only.
            return annotated
        passed = [
            self.of(argument, caller) or _by_name(argument, parameter)
            for argument, caller in arguments_for(function, parameter)
            if not is_none(argument)
        ]
        if passed:
            return _combined(passed) or annotated
        return annotated or _by_convention(parameter.name)

    def _of_annotation(self, annotation: ast.expr, scope: Scope) -> Kind | None:
        """Return what an annotation says that an argument is."""
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                quoted = ast.parse(annotation.value, mode="eval").body
            except (SyntaxError, ValueError):
                return None
            return self._of_annotation(quoted, scope)
        parts = []
        if isinstance(annotation, ast.BinOp):
            parts = [annotation.left, annotation.right]
        elif isinstance(annotation, ast.Subscript):
            origins = self._package.origins_of_annotation(annotation.value, scope)
            if not {"typing.Optional", "typing.Union"} & set(origins):
                return self._of_annotation(annotation.value, scope)
            inside = annotation.slice
            parts = inside.elts if isinstance(inside, ast.Tuple) else [inside]
        if not parts:
            origins = self._package.origins_of_annotation(annotation, scope)
            return self._of_instances_of(origins)
        return _combined(
            self._of_annotation(part, scope) for part in parts if not is_none(part)
        )

    def _of_element(self, whole: ast.expr, scope: Scope) -> Kind | None:
        kind = self.of(whole, scope)
        return _ITEM_OF[kind] if kind in {*DATED, Kind.VALUE} else None

    def _of_attribute(
        self, node: ast.expr, owner: ast.expr, name: str, scope: Scope
    ) -> Kind | None:
        kind = self.of(owner, scope)
        if name in _ATTRIBUTE_OF_ANYTHING and kind not in PARAMETER_KINDS:
            return _ATTRIBUTE_OF_ANYTHING[name]
        has_a_baseline = kind not in {Kind.PARAMETER, Kind.DATED_PARAMETER, *OTHERS}
        if name == "baseline" and has_a_baseline:
            return Kind.CURRENT_LAW_SYSTEM if kind is Kind.SYSTEM else kind
        if kind is not None:
            return _attribute_of(kind, name)
        if not isinstance(node, ast.Attribute):
            return None
        return _combined(
            self._of_member(origin)
            for origin in self._package.origins(node, scope)
            if not (isinstance(origin, Place) and origin.value is node)
        )

    def _of_member(self, origin: Origin) -> Kind | None:
        """Return what a member of a module or class is.

        It can be made from itself: ``adds = replaced_class.adds[1:]``.
        """
        if origin in self._following:
            return None
        self._following.add(origin)
        try:
            return self._of_origin(origin)
        finally:
            self._following.remove(origin)

    def _of_item(self, whole: ast.expr, scope: Scope) -> Kind | None:
        read = attribute_read(whole)
        if read is not None and read[1] == "branches":
            return Kind.SIMULATION
        kind = self.of(whole, scope)
        return None if kind is None else _ITEM_OF.get(kind)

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
                return Kind.VALUE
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
        gives_a_value = kind in {Kind.POPULATION, Kind.VALUE, *DATED}
        return Kind.VALUE if gives_a_value and name not in ENUMERATIONS else None

    def _of_result(self, origin: Origin, call: ast.Call, scope: Scope) -> Kind | None:
        if isinstance(origin, Scope):
            is_class = origin.is_class
            return self._of_instance(origin) if is_class else self._of_return(origin)
        if isinstance(origin, Place) and _is_own_class(origin):
            return self._of_instance(origin.scope.outer)
        if not isinstance(origin, str):
            return None
        if origin in _COPIES:
            return self.of(call.args[0], scope) if call.args else None
        return _of_outside_call(origin)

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
                self.of(value, function) for value in returned if not is_none(value)
            )
        return self._of_returns[function]

    def _of_instance(self, built: Scope | None) -> Kind | None:
        """Return the kind of a class's instances, by its name or its bases' names."""
        if built is None or not isinstance(built.node, ast.ClassDef):
            return None
        if built not in self._of_instances:
            self._of_instances[built] = None
            bases = [self.instance_of(base, built) for base in built.node.bases]
            self._of_instances[built] = _built_by(built.node.name) or (
                _combined(bases) if bases else Kind.OBJECT
            )
        return self._of_instances[built]

    def instance_of(self, named: ast.expr, scope: Scope) -> Kind | None:
        """Return what an instance of the class that an expression names is."""
        return self._of_instances_of(self._package.origins(named, scope))

    def _of_instances_of(self, classes: Iterable[Origin]) -> Kind | None:
        return _combined(
            self._of_instance(origin)
            if isinstance(origin, Scope)
            else _instance_of_outside_class(origin)
            for origin in classes
            if isinstance(origin, (str, Scope))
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


def _is_own_class(origin: Place) -> bool:
    """Whether a name is the class that a class method is given."""
    parameter = origin.value
    return (
        isinstance(parameter, Parameter)
        and parameter.position == 0
        and parameter.name == "cls"
    )


def _is_settled(values: Iterable[Value]) -> bool:
    """Whether a name is a definition's, or an argument's, whose calls tell more."""
    return any(isinstance(value, (Scope, Parameter)) for value in values)


def _built_by(class_name: str) -> Kind | None:
    name = class_name.rpartition(".")[2]
    if name in SIMULATION_CLASSES:
        return Kind.SIMULATION
    return Kind.SYSTEM if name in SYSTEM_CLASSES else None


def _of_outside_call(name: str) -> Kind | None:
    """Return what a function or class from outside the package gives."""
    if name in _COLLECTION_CLASSES:
        return Kind.OBJECT
    if name in _VALUE_FUNCTIONS or name.startswith(_LIBRARIES_OF_VALUES):
        return Kind.VALUE
    return _built_by(name)


def _instance_of_outside_class(name: str) -> Kind | None:
    """Return what an instance of a class from outside the package is.

    Core has classes for every kind, and a name without a module can come from core's
    ``model_api``, so only a simulation and a system are known among those.
    """
    built = _built_by(name)
    from_core = name.startswith("policyengine_core.") or not (
        "." in name or name in vars(builtins)
    )
    if built is not None or from_core or name in _ANY_CLASS:
        return built
    is_value = name in _VALUE_CLASSES or name.startswith(_LIBRARIES_OF_VALUES)
    return Kind.VALUE if is_value else Kind.OBJECT


def _by_name(argument: ast.expr, parameter: Parameter) -> Kind | None:
    """Return what a call passes, by name, when nothing else in the code says it.

    An attribute's own name decides, so ``record.history_parameters`` isn't the
    parameters.
    """
    read = attribute_read(argument)
    return _by_convention(parameter.name if read is None else read[1])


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
    if kind in {Kind.POPULATION, Kind.VALUE}:
        # Another entity's population, such as person.household, or a value.
        return kind
    return Kind.VARIABLE if kind is Kind.HOLDER and name == "variable" else None


def _combined(kinds: Iterable[Kind | None]) -> Kind | None:
    """Return what something is that can be of any of these kinds.

    That's the first one that the rules are about, or its dated form if any of them is
    dated. It's another value or object only if every kind is.
    """
    found = list(kinds)
    known = [kind for kind in found if kind is not None and kind not in OTHERS]
    if not known:
        if None in found:
            return None
        return Kind.OBJECT if Kind.OBJECT in found else next(iter(found), None)
    if known[0] in UNDATED and any(kind in DATED for kind in known):
        return dated(known[0])
    return known[0]
