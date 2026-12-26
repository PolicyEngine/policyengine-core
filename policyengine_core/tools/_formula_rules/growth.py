"""Find a value that a formula grows by one parameter's values at two dates."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules.expressions import (
    DATED,
    UNDATED,
    attribute_read,
)
from policyengine_core.tools._formula_rules.modules import Place

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.tools._formula_rules.function_code import FunctionCode
    from policyengine_core.tools._rules.include import Finding

GROWTH = "core.formulas.growth"
_GROWTH_READERS = frozenset({"_latest_input_key", "_uprating_index_value"})


def find_growth(function: FunctionCode) -> Iterator[Finding]:
    """Find a value grown by one parameter's values at two dates."""
    for node in function.nodes:
        if _is_product(node) and not _is_product(function.parent(node)):
            above, below = _factors(function, node)
            if any(
                path == other_path and date != other_date
                for path, date in above
                for other_path, other_date in below
            ):
                yield function.finding(GROWTH, node)
    for call in function.calls:
        read = attribute_read(call.func)
        names = {read[1]} if read else set()
        names |= {name.rpartition(".")[2] for name in function.called_names(call)}
        if names & _GROWTH_READERS:
            yield function.finding(GROWTH, call)


def _is_product(node: ast.AST | None) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div))


def _factors(
    function: FunctionCode, node: ast.AST
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the dated parameters that a product multiplies and divides by."""
    if isinstance(node, ast.BinOp) and _is_product(node):
        above, below = _factors(function, node.left)
        above_right, below_right = _factors(function, node.right)
        if isinstance(node.op, ast.Div):
            above_right, below_right = below_right, above_right
        return above + above_right, below + below_right
    found = _dated_parameter(function, node) if isinstance(node, ast.expr) else None
    return ([found] if found else []), []


def _dated_parameter(
    function: FunctionCode, node: ast.expr, followed: frozenset[ast.expr] = frozenset()
) -> tuple[str, str] | None:
    """Return a dated parameter's path, and the text of the date it's read at."""
    if node in followed:
        # A name can be made from itself: rate = rate[state].
        return None
    followed |= {node}
    if isinstance(node, ast.Name):
        found = {
            _dated_parameter(function, origin.value, followed)
            for origin in function.origins(node)
            if isinstance(origin, Place)
            and isinstance(origin.value, ast.expr)
            and not isinstance(origin.value, ast.Name)
        }
        return found.pop() if len(found) == 1 else None
    if function.kind(node) not in DATED:
        return None
    path: list[str] = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        if isinstance(node, ast.Subscript):
            path.insert(0, f"[{ast.unparse(node.slice)}]")
        else:
            path.insert(0, node.attr)
        node = node.value
    if isinstance(node, ast.Call):
        date = ", ".join(map(ast.unparse, node.args))
        if function.kind(node.func) in UNDATED:
            return ".".join([ast.unparse(node.func), *path]), date
    if isinstance(node, ast.Name):
        start = _dated_parameter(function, node, followed)
        if start is not None:
            return ".".join([start[0], *path]), start[1]
    return None
