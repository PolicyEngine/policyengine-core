"""One formula, or function that a formula reaches, as the rules read it."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules.expressions import (
    OTHERS,
    PARAMETER_KINDS,
    Kind,
    attribute_read,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.tools._formula_rules.expressions import Kinds
    from policyengine_core.tools._formula_rules.modules import (
        FormulaCode,
        Origin,
        Scope,
    )


@dataclass(frozen=True)
class Finding:
    """One access that a rule refuses, with the expression's text and no position."""

    rule: str
    path: str
    function: str
    expression: str

    def __str__(self) -> str:
        """Return the place and the expression, as the command prints them."""
        place = f"{self.path}, in {self.function}" if self.function else self.path
        return f"{place}: {self.expression}"


@dataclass(frozen=True)
class Read:
    """An attribute that the code reads, as ``x.name`` or ``getattr(x, "name")``."""

    node: ast.expr
    owner: ast.expr
    name: str


class FunctionCode:
    """The code of one function, without the functions defined inside it."""

    def __init__(self, code: FormulaCode, kinds: Kinds, scope: Scope) -> None:
        self.code = code
        self.scope = scope
        self._kinds = kinds

    @property
    def nodes(self) -> list[ast.AST]:
        """The function's syntax nodes, in the order of the source text."""
        return self.scope.nodes

    @cached_property
    def reads(self) -> list[Read]:
        """The attributes that the function reads."""
        return [
            Read(node, *read)
            for node in self.nodes
            if isinstance(node, ast.expr) and (read := attribute_read(node))
        ]

    @cached_property
    def member_reads(self) -> list[Read]:
        """The attributes read from what can be a simulation, a system or a part of one.

        A parameter's own parts can have any name, such as ``formula``, and so can
        those of an object that is known to be something else.
        """
        named_freely = PARAMETER_KINDS | OTHERS
        return [
            read for read in self.reads if self.kind(read.owner) not in named_freely
        ]

    @cached_property
    def calls(self) -> list[ast.Call]:
        """The function's calls."""
        return [node for node in self.nodes if isinstance(node, ast.Call)]

    def reads_of(self, names: frozenset[str]) -> Iterator[Read]:
        """Yield the reads of an attribute with one of these names."""
        return (read for read in self.member_reads if read.name in names)

    def kind(self, expression: ast.expr, scope: Scope | None = None) -> Kind | None:
        """Return what an expression of the function, or of another scope, is."""
        return self._kinds.of(expression, scope or self.scope)

    def instance_of(self, called: ast.expr) -> Kind | None:
        """Return what calling a class gives."""
        return self._kinds.instance_of(called, self.scope)

    def origins(self, expression: ast.expr) -> tuple[Origin, ...]:
        """Return what a name or a member of a module leads to."""
        return self.code.package.origins(expression, self.scope)

    def called_names(self, call: ast.Call) -> set[str]:
        """Return the dotted names of what a call runs from outside the package."""
        return {name for name in self.origins(call.func) if isinstance(name, str)}

    def parent(self, node: ast.AST) -> ast.AST | None:
        """Return the node around a node."""
        return self.scope.parents.get(id(node))

    def with_call(self, node: ast.expr) -> ast.expr:
        """Return the call of an expression, or the expression where it isn't called."""
        parent = self.parent(node)
        if isinstance(parent, ast.Call) and parent.func is node:
            return parent
        return node

    def finding(self, rule: str, node: ast.AST) -> Finding:
        """Return a finding for one of the function's nodes."""
        return Finding(
            rule, self.scope.module.path, self.scope.dotted_name, ast.unparse(node)
        )
