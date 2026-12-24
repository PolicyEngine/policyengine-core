"""Read a typed arithmetic expression, and indent text for printing.

``holders``, ``variables``, ``parameters`` and ``taxscales`` use these two
functions, so they live here rather than in ``policyengine_core.tools``, which
also holds the YAML test runner. This module imports ``os`` and ``numexpr``,
and nothing from ``policyengine_core``. ``policyengine_core.tools`` still
provides both names.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numexpr

if TYPE_CHECKING:
    import numpy as np


def indent(text: str) -> str:
    """Indent each line of ``text`` by two spaces."""
    return "  {}".format(text.replace(os.linesep, f"{os.linesep}  "))


def eval_expression(expression: str) -> np.ndarray | str:
    """Calculate an arithmetic expression such as ``"3+4"`` with numexpr.

    When numexpr raises ``KeyError`` (the text names something it doesn't
    know, such as a word) or ``TypeError``, the text comes back unchanged.
    Other errors, such as ``SyntaxError``, reach the caller.
    """
    try:
        return numexpr.evaluate(expression)
    except (KeyError, TypeError):
        return expression
