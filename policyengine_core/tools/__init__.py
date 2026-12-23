"""Helpers that check test results, and tools for tests, data files and comparisons."""

import json
import os
from typing import Protocol
from urllib.parse import urlencode

import numexpr
import numpy as np
from numpy.typing import ArrayLike

from policyengine_core.enums import EnumArray

from .test_from_situation import generate_test_from_situation


def assert_near(
    value: object,
    target_value: object,
    absolute_error_margin: float | None = None,
    message: str = "",
    relative_error_margin: float | None = None,
) -> None:
    """Assert that ``value`` is within the error margins of ``target_value``.

    With neither margin given, the absolute margin is 0. An ``EnumArray`` is
    compared by item name (``assert_enum_equals``), datetime values must also
    be equal (``assert_datetime_equals``), and a string ``target_value`` is
    first evaluated with ``eval_expression``. Values are compared as float32
    when ``value`` is float32, and as float64 otherwise. A value outside a
    margin raises ``AssertionError``.

    :param value: Value returned by the test
    :param target_value: Value that the test should return to pass
    :param absolute_error_margin: Absolute error margin authorized
    :param message: Error message to be displayed if the test fails
    :param relative_error_margin: Relative error margin authorized

    Limit : This function cannot be used to assert near periods.

    """
    import numpy as np

    if absolute_error_margin is None and relative_error_margin is None:
        absolute_error_margin = 0
    if not isinstance(value, np.ndarray):
        value = np.array(value)
    if isinstance(value, EnumArray):
        return assert_enum_equals(value, target_value, message)
    if np.issubdtype(value.dtype, np.datetime64):
        target_value = np.array(target_value, dtype=value.dtype)
        assert_datetime_equals(value, target_value, message)
    if isinstance(target_value, str):
        target_value = eval_expression(target_value)

    # Choose comparison dtype:
    # - Default to float64 so we don't silently lose precision on values
    #   above ~16M (float32 only carries ~7 decimal digits). Under
    #   float32, ``25_000_001`` and ``25_000_000`` round to the same
    #   number and a test expecting one would pass on the other (bug H6).
    # - But if ``value`` is already float32 (because it came out of a
    #   float-typed Variable, which PolicyEngine stores as float32),
    #   promoting to float64 would surface the float32 rounding that's
    #   baked into storage — ``8.91`` stored as float32 compares unequal
    #   to the Python-literal ``8.91``. That rounding is not a regression
    #   surfaced by the H6 fix; it's a property of the storage dtype.
    #   Compare at float32 in that case to keep H6's coverage for real
    #   precision bugs (float64/int operands) without surfacing
    #   pre-existing float32 storage artefacts.
    _value_array = np.asarray(value)
    _compare_dtype = np.float32 if _value_array.dtype == np.float32 else np.float64
    target_value = np.array(target_value).astype(_compare_dtype)
    value = _value_array.astype(_compare_dtype)
    diff = abs(target_value - value)
    if absolute_error_margin is not None and not (diff <= absolute_error_margin).all():
        msg = (
            f"{message}{value} differs from {target_value} with an "
            f"absolute margin {diff} > {absolute_error_margin}"
        )
        raise AssertionError(msg)
    if (
        relative_error_margin is not None
        and not (diff <= abs(relative_error_margin * target_value)).all()
    ):
        msg = (
            f"{message}{value} differs from {target_value} with a relative "
            f"margin {diff} > {abs(relative_error_margin * target_value)}"
        )
        raise AssertionError(msg)
    return None


def assert_datetime_equals(
    value: np.ndarray, target_value: ArrayLike, message: str = ""
) -> None:
    """Assert that every element of ``value`` equals ``target_value``.

    The ``AssertionError`` message starts with ``message``.
    """
    if not (value == target_value).all():
        msg = f"{message}{value} differs from {target_value}."
        raise AssertionError(msg)


def assert_enum_equals(
    value: EnumArray, target_value: object, message: str = ""
) -> None:
    """Assert that the item names of the ``EnumArray`` ``value`` equal ``target_value``.

    The ``AssertionError`` message starts with ``message``.
    """
    decoded = value.decode_to_str()
    if not (decoded == target_value).all():
        msg = f"{message}{decoded} differs from {target_value}."
        raise AssertionError(msg)


def indent(text: str) -> str:
    """Return ``text`` with two spaces added at the start of each of its lines."""
    return "  {}".format(text.replace(os.linesep, f"{os.linesep}  "))


class _JsonScenario(Protocol):
    """A scenario that gives its JSON form."""

    def to_json(self) -> object:
        """Return the scenario as JSON-ready values."""
        ...


def get_trace_tool_link(
    scenario: _JsonScenario,
    variables: list[str],
    api_url: str,
    trace_tool_url: str,
) -> str:
    """Build a link to a trace tool for ``scenario`` and ``variables``.

    The link is ``trace_tool_url`` with a query string holding the scenario
    and variables as JSON (``simulation``) and ``api_url``. The function calls
    ``urllib.urlencode``, which Python 3 does not have, so a call raises
    ``AttributeError``.
    """
    scenario_json = scenario.to_json()
    simulation_json = {
        "scenarios": [scenario_json],
        "variables": variables,
    }
    return (
        trace_tool_url
        + "?"
        + urlencode(
            {
                "simulation": json.dumps(simulation_json),
                "api_url": api_url,
            }
        )
    )


def eval_expression(expression: str) -> np.ndarray | str:
    """Evaluate the text ``expression`` with ``numexpr``.

    Return ``expression`` unchanged if ``numexpr`` raises ``KeyError`` or
    ``TypeError`` (for a name it does not know, for instance).
    """
    try:
        return numexpr.evaluate(expression)
    except (KeyError, TypeError):
        return expression
