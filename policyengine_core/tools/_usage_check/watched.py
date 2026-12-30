"""Keep the reads and calls that can be of a name that core tells packages not to use.

That is a deprecated name, or a method marked ``@internal`` for core's own use.

A package reads far more names and attributes than those. The rest are let go once
their file is read.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.tools._usage_check.source import Module


@dataclass(frozen=True, slots=True)
class Watched:
    """The last part of each name to look for."""

    # The deprecated members of a class, and those for core's own use.
    members: frozenset[str] = frozenset()
    # The names of a module.
    names: frozenset[str] = frozenset()
    # The arguments of a function or class.
    arguments: frozenset[str] = frozenset()
    # The methods that have an entry about what a call passes them.
    methods: frozenset[str] = frozenset()


def can_have_an_entry(call: ast.Call, module: Module) -> bool:
    """Whether a call is of a watched method, or can pass a watched argument.

    It passes one by its name, or any value by its position. A function can have another
    name in the file, so its name isn't compared.
    """
    if isinstance(call.func, ast.Attribute) and (
        call.func.attr in module.watched.methods
    ):
        return True
    watched = module.watched.arguments
    return bool(watched) and (
        bool(call.args) or any(keyword.arg in watched for keyword in call.keywords)
    )
