"""Tell from a function's statements that it returns no value."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# The decorators that change how a function is called, and not what it returns.
_SAME_RESULT = frozenset({"staticmethod", "classmethod"})


def returns_nothing(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a function can be run to an end, and never returns a value there.

    That isn't told of one with a decorator, which can return something else, or of one
    without any code, which another class's method replaces.
    """
    if _is_empty(function) or any(
        ast.unparse(each) not in _SAME_RESULT for each in function.decorator_list
    ):
        return False
    returned = [
        each.value
        for each in _statements(function.body)
        if isinstance(each, ast.Return)
    ]
    if any(not isinstance(each, ast.Constant | None) for each in returned):
        return False
    return bool(returned) or not _is_left_early(function.body)


def _is_empty(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a function has only a docstring, ``...`` or ``pass``."""
    return all(
        isinstance(each, ast.Pass)
        or (isinstance(each, ast.Expr) and isinstance(each.value, ast.Constant))
        for each in function.body
    )


def _statements(
    block: Iterable[ast.AST], *, in_loops: bool = True
) -> Iterator[ast.AST]:
    """Yield each statement of a block, without those of the functions inside it."""
    for each in block:
        yield each
        if isinstance(each, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        if in_loops or not isinstance(each, ast.For | ast.AsyncFor | ast.While):
            inner = ast.iter_child_nodes(each)
            blocks = ast.stmt | ast.ExceptHandler | ast.match_case
            yield from _statements(
                (child for child in inner if isinstance(child, blocks)),
                in_loops=in_loops,
            )


def _is_left_early(block: list[ast.stmt]) -> bool:
    """Whether the end of a block is never reached."""
    return any(map(_leaves, block))


def _leaves(statement: ast.stmt) -> bool:
    """Whether what follows a statement in its block is never run."""
    leaves = False
    match statement:
        case ast.Raise() | ast.Return() | ast.Break() | ast.Continue():
            leaves = True
        case ast.If(body=body, orelse=other):
            leaves = _is_left_early(body) and _is_left_early(other)
        case ast.With(body=body) | ast.AsyncWith(body=body):
            leaves = _is_left_early(body)
        case ast.While(test=ast.Constant(value=value), body=body) if value:
            leaves = not any(
                isinstance(each, ast.Break)
                for each in _statements(body, in_loops=False)
            )
        case ast.Try() | ast.TryStar():
            leaves = _is_left_early(statement.finalbody) or (
                _is_left_early([*statement.body, *statement.orelse])
                and all(_is_left_early(each.body) for each in statement.handlers)
            )
        case ast.Match(cases=cases):
            leaves = any(map(_matches_anything, cases)) and all(
                _is_left_early(each.body) for each in cases
            )
    return leaves


def _matches_anything(case: ast.match_case) -> bool:
    return (
        case.guard is None
        and isinstance(case.pattern, ast.MatchAs)
        and case.pattern.pattern is None
    )
