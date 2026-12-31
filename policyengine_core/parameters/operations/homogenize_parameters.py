"""Adding a child to parameter nodes for each value of their breakdown metadata."""

import ast
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Dict, List, Type

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.enums import Enum
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.variables import Variable

if TYPE_CHECKING:
    from policyengine_core.parameters._direct_edits import TreeMember

log = logging.getLogger(__name__)

MAX_DYNAMIC_BREAKDOWN_VALUES = 10_000


@_timed_step(counted_tree=_returned_tree)
def homogenize_parameter_structures(
    root: ParameterNode, variables: dict[str, Variable], default_value: object = 0
) -> ParameterNode:
    """Homogenize a parameter tree's structure to match the structure of the variables.

    Args:
        root (ParameterNode): The root of the parameter tree.
        variables (Dict[str, Variable]): The variables to match the structure to.
        default_value (Any, optional): The default value to use for missing parameters.
            Defaults to 0.

    Returns:
        ParameterNode: The root of the homogenized parameter tree.

    """
    for node in root.get_descendants():
        if isinstance(node, ParameterNode):
            breakdown = get_breakdown_variables(node)
            # The node is homogenized in place; the result is the same node.
            homogenize_parameter_node(node, breakdown, variables, default_value)
    return root


def get_breakdown_variables(node: ParameterNode) -> list[str]:
    """Return the list of variables that are used to break down the parameter."""
    breakdown = node.metadata.get("breakdown")
    if breakdown is not None:
        if isinstance(breakdown, str):
            # Single element, cast to list.
            breakdown = [breakdown]
        if not isinstance(breakdown, list):
            # Not a list, skip process and warn.
            log.warning(
                "Invalid breakdown metadata for parameter %s: %s",
                node.name,
                type(breakdown),
            )
            return None
        if len(breakdown) == 0:
            log.warning(
                "Invalid breakdown metadata for parameter %s: empty list", node.name
            )
            return None
        return breakdown
    return None


def homogenize_parameter_node(
    node: ParameterNode,
    breakdown: list[str],
    variables: dict[str, Variable],
    default_value: object,
) -> ParameterNode:
    """Give ``node`` a child for each value of each breakdown in ``breakdown``.

    The first breakdown is a literal list of values, the name of an Enum or bool
    variable in ``variables`` (whose item names, or ``True`` and ``False``, are the
    values) or an expression that ``evaluate_dynamic_breakdown`` reads. A
    ``Parameter`` given as ``node`` is replaced by a ``ParameterNode``. Each missing
    child is a ``Parameter`` set to ``default_value`` from 0000-01-01. The rest of
    ``breakdown`` is applied to each child in turn. Returns ``node``, or the node
    that replaces it; returns ``node`` unchanged when ``breakdown`` is ``None``.
    Raises ``ValueError`` for a variable of another value type, or for a child
    that is not one of the values.
    """
    if breakdown is None:
        return node
    first_breakdown = breakdown[0]
    possible_values = _breakdown_possible_values(node, first_breakdown, variables)
    if not isinstance(node, ParameterNode):
        node = ParameterNode(
            node.name,
            data={
                child: {
                    "0000-01-01": default_value,
                    "2040-01-01": default_value,
                }
                for child in possible_values
            },
        )
    _add_missing_breakdown_children(node, possible_values, default_value)
    _check_breakdown_children(node, possible_values, first_breakdown)
    if len(breakdown) > 1:
        _homogenize_child_nodes(node, breakdown[1:], variables, default_value)
    return node


def has_breakdown_children(
    node: ParameterNode, variables: Mapping[str, Variable]
) -> bool:
    """Whether a node has exactly the children that its breakdown metadata asks for.

    :func:`homogenize_parameter_structures` would then leave it as it is. A node
    without such metadata has them all.
    """
    breakdown = get_breakdown_variables(node)
    return breakdown is None or _has_children_for(node, breakdown, variables)


def _has_children_for(
    node: "TreeMember",
    breakdown: list[str],
    variables: Mapping[str, Variable],
) -> bool:
    """Whether a member has them for each of the breakdown levels given."""
    if not isinstance(node, ParameterNode):
        return False
    names = {
        str(value)
        for value in _breakdown_possible_values(node, breakdown[0], variables)
    }
    if not names.issuperset(name.split(".")[-1] for name in node.children):
        return False
    return names <= node.children.keys() and (
        len(breakdown) == 1
        or all(
            _has_children_for(child, breakdown[1:], variables)
            for child in node.children.values()
        )
    )


def _breakdown_possible_values(
    node: ParameterNode,
    first_breakdown: str | list[Any],
    variables: Mapping[str, Variable],
) -> list[Any]:
    """Return the values a breakdown level lists, or its variable's or expression's."""
    if isinstance(first_breakdown, list):
        return first_breakdown
    if first_breakdown in variables:
        dtype = variables[first_breakdown].value_type
        if dtype == Enum:
            return [enum.name for enum in variables[first_breakdown].possible_values]
        if dtype is bool:
            return [True, False]
        type_name = getattr(dtype, "__name__", str(dtype))
        msg = (
            f"Parameter {node.name} uses breakdown variable '{first_breakdown}' "
            f"with unsupported value type '{type_name}'. "
            "Use an Enum or bool variable, a literal list, or a range(...) "
            "expression."
        )
        raise ValueError(msg)
    return evaluate_dynamic_breakdown(first_breakdown)


def _add_missing_breakdown_children(
    node: ParameterNode, possible_values: list[Any], default_value: object
) -> None:
    """Add a placeholder parameter for each possible value the node lacks."""
    missing_values = set(possible_values) - set(node.children)
    for value in missing_values:
        if str(value) not in node.children:
            # Integers behave strangely, this fixes it.
            node.add_child(
                str(value),
                Parameter(
                    node.name + "." + str(value),
                    {"0000-01-01": default_value, "2040-01-01": default_value},
                ),
            )


def _check_breakdown_children(
    node: ParameterNode, possible_values: list[Any], first_breakdown: str
) -> None:
    """Raise a ValueError if the node has a child that is no possible value."""
    possible_values_str = {str(v) for v in possible_values}
    extra_children = []
    for child in node.children:
        child_key = child.split(".")[-1]
        if (
            child_key not in possible_values_str
            and str(child_key) not in possible_values_str
        ):
            extra_children.append(child_key)
    if extra_children:
        msg = (
            f"Parameter {node.name} has children {extra_children} "
            f"that are not in the possible values of the breakdown "
            f"variable '{first_breakdown}'. Check that the breakdown "
            f"metadata references the correct variable and that all "
            f"parameter keys are valid enum values."
        )
        raise ValueError(msg)


def _homogenize_child_nodes(
    node: ParameterNode,
    breakdown: list[str],
    variables: dict[str, Variable],
    default_value: object,
) -> None:
    """Homogenize each child of the node with the remaining breakdown levels."""
    for child in list(node.children):
        homogenized_child = homogenize_parameter_node(
            node.children[child], breakdown, variables, default_value
        )
        if homogenized_child is not node.children[child]:
            # A placeholder Parameter became a ParameterNode: link the
            # replacement as add_child would.
            node._replace_child(child, homogenized_child)


def evaluate_dynamic_breakdown(expression: str) -> list[Any]:
    """Safely evaluate a dynamic breakdown expression.

    The parameter metadata only needs literal collections and the documented
    ``range(...)`` / ``list(range(...))`` forms. Anything else is rejected.
    """
    parsed = ast.parse(expression, mode="eval")
    evaluated = evaluate_dynamic_breakdown_node(parsed.body)
    if isinstance(evaluated, range):
        validate_dynamic_breakdown_range_cardinality(evaluated, expression)
        return list(evaluated)
    if isinstance(evaluated, (list, tuple)):
        validate_dynamic_breakdown_cardinality(len(evaluated), expression)
        return list(evaluated)
    if isinstance(evaluated, set):
        validate_dynamic_breakdown_cardinality(len(evaluated), expression)
        return list(evaluated)
    msg = (
        f"Invalid dynamic breakdown expression '{expression}'. "
        "Only literal collections and range() calls are allowed."
    )
    raise ValueError(msg)


def validate_dynamic_breakdown_cardinality(count: int, expression: str) -> None:
    """Raise ``ValueError`` if ``count`` is over ``MAX_DYNAMIC_BREAKDOWN_VALUES``.

    ``count`` is the number of values the breakdown ``expression`` gives.
    """
    if count > MAX_DYNAMIC_BREAKDOWN_VALUES:
        msg = (
            f"Dynamic breakdown expression '{expression}' produces {count} values, "
            f"which exceeds the maximum of {MAX_DYNAMIC_BREAKDOWN_VALUES}."
        )
        raise ValueError(msg)


def validate_dynamic_breakdown_range_cardinality(
    values: range, expression: str
) -> None:
    """Raise ``ValueError`` if the range ``values`` is too long for a breakdown.

    That is, longer than ``MAX_DYNAMIC_BREAKDOWN_VALUES``, or too long for ``len``.
    ``expression`` is the breakdown expression, for the message.
    """
    try:
        count = len(values)
    except OverflowError as exc:
        msg = f"Dynamic breakdown expression '{expression}' produces too many values."
        raise ValueError(msg) from exc
    validate_dynamic_breakdown_cardinality(count, expression)


def evaluate_dynamic_breakdown_node(node: ast.AST) -> Any:  # noqa: ANN401  # literal, collection or range
    """Return the value of ``node``, a node of a parsed breakdown expression.

    Allows constants; lists, tuples and sets of allowed nodes; a sign (``+`` or
    ``-``) in front of an allowed node; ``range(...)`` with positional arguments;
    and ``list(...)`` around a range or a literal collection, which it returns
    unchanged. Raises ``ValueError`` for anything else, and for a collection or
    range with more than ``MAX_DYNAMIC_BREAKDOWN_VALUES`` values. An allowed form
    with values of the wrong type raises Python's own ``TypeError`` instead, as
    ``-[1]`` and ``range(1.5)`` do.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return _evaluate_breakdown_collection(node)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = evaluate_dynamic_breakdown_node(node.operand)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "range":
            return _evaluate_breakdown_range_call(node)
        if node.func.id == "list":
            return _evaluate_breakdown_list_call(node)
    msg = (
        "Unsupported dynamic breakdown expression: "
        f"{ast.unparse(node) if hasattr(ast, 'unparse') else type(node).__name__}"
    )
    raise ValueError(msg)


def _evaluate_breakdown_collection(
    node: ast.List | ast.Tuple | ast.Set,
) -> list[Any] | tuple[Any, ...] | set[Any]:
    """Evaluate a literal list, tuple or set, after checking its length."""
    validate_dynamic_breakdown_cardinality(len(node.elts), ast.unparse(node))
    if isinstance(node, ast.List):
        return [evaluate_dynamic_breakdown_node(element) for element in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(evaluate_dynamic_breakdown_node(element) for element in node.elts)
    return {evaluate_dynamic_breakdown_node(element) for element in node.elts}


def _evaluate_breakdown_range_call(node: ast.Call) -> range:
    """Evaluate a ``range(...)`` call with positional arguments only."""
    args = [evaluate_dynamic_breakdown_node(arg) for arg in node.args]
    if node.keywords:
        msg = "range() keyword arguments are not allowed"
        raise ValueError(msg)
    result = range(*args)
    validate_dynamic_breakdown_range_cardinality(result, ast.unparse(node))
    return result


def _evaluate_breakdown_list_call(
    node: ast.Call,
) -> range | list[Any] | tuple[Any, ...] | set[Any]:
    """Evaluate a ``list(...)`` call of a range or a literal collection, unchanged."""
    if len(node.args) != 1 or node.keywords:
        msg = "list() must contain a single positional argument"
        raise ValueError(msg)
    evaluated = evaluate_dynamic_breakdown_node(node.args[0])
    if isinstance(evaluated, (range, list, tuple, set)):
        return evaluated
    msg = "list() only supports range() and literal collection expressions"
    raise ValueError(msg)
