"""Results of ``homogenize_parameter_node`` and ``evaluate_dynamic_breakdown_node``.

These tests record the children ``homogenize_parameter_node`` adds for each
kind of breakdown, the node it returns, and the exception type and message of
each failure, and the value ``evaluate_dynamic_breakdown_node`` gives for each
kind of expression, so that a change to how the functions are organised can be
checked against today's results.
"""

import ast
import re
from typing import Any

import pytest

from policyengine_core.country_template.entities import Person
from policyengine_core.enums import Enum
from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.parameters.operations.homogenize_parameters import (
    evaluate_dynamic_breakdown_node,
    homogenize_parameter_node,
)
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable

PLACEHOLDER = [("2040-01-01", 0), ("0000-01-01", 0)]


class Region(Enum):
    NORTH = "North"
    SOUTH = "South"


class RegionVariable(Variable):
    value_type = Enum
    possible_values = Region
    default_value = Region.NORTH
    entity = Person
    definition_period = YEAR
    label = "Region"


class IsAdult(Variable):
    value_type = bool
    entity = Person
    definition_period = YEAR
    label = "Adult"


class Age(Variable):
    value_type = int
    entity = Person
    definition_period = YEAR
    label = "Age"


VARIABLES = {"region": RegionVariable(), "is_adult": IsAdult(), "age": Age()}


def contents(item: Any) -> object:
    if isinstance(item, ParameterNode):
        for key, child in item.children.items():
            assert getattr(child, "parent", None) is item
            assert getattr(item, key) is child
        return (
            item.name,
            {key: contents(child) for key, child in sorted(item.children.items())},
        )
    return (
        item.name,
        [(value.instant_str, value.value) for value in item.values_list],
    )


def amount_node(children: dict) -> ParameterNode:
    return ParameterNode("gov.amount", data=children)


@pytest.mark.parametrize(
    ("children", "breakdown", "default_value", "expected"),
    [
        (
            {"NORTH": {"2020-01-01": 1}},
            None,
            0,
            {"NORTH": ("gov.amount.NORTH", [("2020-01-01", 1)])},
        ),
        (
            {"NORTH": {"2020-01-01": 1}},
            ["region"],
            0,
            {
                "NORTH": ("gov.amount.NORTH", [("2020-01-01", 1)]),
                "SOUTH": ("gov.amount.SOUTH", PLACEHOLDER),
            },
        ),
        (
            {"True": {"2020-01-01": 1}},
            ["is_adult"],
            5,
            {
                "False": ("gov.amount.False", [("2040-01-01", 5), ("0000-01-01", 5)]),
                "True": ("gov.amount.True", [("2020-01-01", 1)]),
            },
        ),
        (
            {"1": {"2020-01-01": 1}},
            [[1, 2, 3]],
            0,
            {
                "1": ("gov.amount.1", [("2020-01-01", 1)]),
                "2": ("gov.amount.2", PLACEHOLDER),
                "3": ("gov.amount.3", PLACEHOLDER),
            },
        ),
        (
            {"1": {"2020-01-01": 1}},
            ["range(1, 3)"],
            0,
            {
                "1": ("gov.amount.1", [("2020-01-01", 1)]),
                "2": ("gov.amount.2", PLACEHOLDER),
            },
        ),
        (
            {},
            [[1, 2]],
            3,
            {
                "1": ("gov.amount.1", [("2040-01-01", 3), ("0000-01-01", 3)]),
                "2": ("gov.amount.2", [("2040-01-01", 3), ("0000-01-01", 3)]),
            },
        ),
        (
            {"NORTH": {"1": {"2020-01-01": 1}}},
            ["region", [1, 2]],
            0,
            {
                "NORTH": (
                    "gov.amount.NORTH",
                    {
                        "1": ("gov.amount.NORTH.1", [("2020-01-01", 1)]),
                        "2": ("gov.amount.NORTH.2", PLACEHOLDER),
                    },
                ),
                "SOUTH": (
                    "gov.amount.SOUTH",
                    {
                        "1": ("gov.amount.SOUTH.1", PLACEHOLDER),
                        "2": ("gov.amount.SOUTH.2", PLACEHOLDER),
                    },
                ),
            },
        ),
    ],
    ids=[
        "no-breakdown",
        "enum",
        "bool",
        "literal-list",
        "range-expression",
        "empty-node",
        "two-levels",
    ],
)
def test_node_gains_a_child_for_each_missing_value(
    children: dict, breakdown: Any, default_value: int, expected: dict
):
    node = amount_node(children)

    result = homogenize_parameter_node(node, breakdown, VARIABLES, default_value)

    assert result is node
    assert contents(result) == ("gov.amount", expected)


def test_parameter_becomes_a_node_of_placeholders():
    parameter: Any = Parameter("gov.amount.x", data={"2020-01-01": 1})
    breakdown: Any = [["a", "b"]]

    result = homogenize_parameter_node(parameter, breakdown, VARIABLES, 7)

    assert isinstance(result, ParameterNode)
    assert contents(result) == (
        "gov.amount.x",
        {
            "a": ("gov.amount.x.a", [("2040-01-01", 7), ("0000-01-01", 7)]),
            "b": ("gov.amount.x.b", [("2040-01-01", 7), ("0000-01-01", 7)]),
        },
    )
    assert [(value.instant_str, value.value) for value in parameter.values_list] == [
        ("2020-01-01", 1)
    ]


def test_extra_child_raises_after_missing_children_are_added():
    node = amount_node({"EAST": {"2020-01-01": 1}})
    message = (
        "Parameter gov.amount has children ['EAST'] that are not in the possible "
        "values of the breakdown variable 'region'. Check that the breakdown "
        "metadata references the correct variable and that all parameter keys "
        "are valid enum values."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        homogenize_parameter_node(node, ["region"], VARIABLES, 0)

    assert sorted(node.children) == ["EAST", "NORTH", "SOUTH"]


@pytest.mark.parametrize(
    ("children", "breakdown", "error", "message"),
    [
        (
            {"1": {"2020-01-01": 1}},
            ["age"],
            ValueError,
            (
                "Parameter gov.amount uses breakdown variable 'age' with unsupported "
                "value type 'int'. Use an Enum or bool variable, a literal list, or a "
                "range(...) expression."
            ),
        ),
        (
            {"1": {"2020-01-01": 1}},
            ["range(1, 3)", "age"],
            ValueError,
            (
                "Parameter gov.amount.1 uses breakdown variable 'age' with unsupported "
                "value type 'int'. Use an Enum or bool variable, a literal list, or a "
                "range(...) expression."
            ),
        ),
        (
            {"NORTH": {"1": {"2020-01-01": 1}}},
            ["region", "is_adult"],
            ValueError,
            (
                "Parameter gov.amount.NORTH has children ['1'] that are not in the "
                "possible values of the breakdown variable 'is_adult'. Check that the "
                "breakdown metadata references the correct variable and that all "
                "parameter keys are valid enum values."
            ),
        ),
        (
            {"1": {"2020-01-01": 1}},
            ["unknown_variable"],
            ValueError,
            "Unsupported dynamic breakdown expression: unknown_variable",
        ),
        (
            {"NORTH": {"2020-01-01": 1}},
            [],
            IndexError,
            "list index out of range",
        ),
    ],
    ids=[
        "unsupported-type",
        "unsupported-type-at-second-level",
        "extra-child-at-second-level",
        "unknown-expression",
        "empty-breakdown",
    ],
)
def test_homogenize_raises(
    children: dict, breakdown: list, error: type[Exception], message: str
):
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        homogenize_parameter_node(amount_node(children), breakdown, VARIABLES, 0)


def evaluate(expression: str) -> object:
    return evaluate_dynamic_breakdown_node(ast.parse(expression, mode="eval").body)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("5", 5),
        ("'a'", "a"),
        ("None", None),
        ("[1, 2]", [1, 2]),
        ("(1, 2)", (1, 2)),
        ("{1, 2}", {1, 2}),
        ("-3", -3),
        ("+3", 3),
        ("-(-3)", 3),
        ("+'a'", "a"),
        ("range(1, 4)", range(1, 4)),
        ("list(range(3))", range(3)),
        ("list([1])", [1]),
        ("list((1,))", (1,)),
        ("list({1})", {1}),
        ("list(list([1]))", [1]),
        ("[(1, 2), -1]", [(1, 2), -1]),
        ("[range(3)]", [range(3)]),
    ],
)
def test_expression_value(expression: str, expected: object):
    result = evaluate(expression)

    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("expression", "error", "message"),
    [
        ("-'a'", TypeError, "bad operand type for unary -: 'str'"),
        ("not 1", ValueError, "Unsupported dynamic breakdown expression: not 1"),
        ("range(stop=3)", ValueError, "range() keyword arguments are not allowed"),
        (
            "range(x, stop=3)",
            ValueError,
            "Unsupported dynamic breakdown expression: x",
        ),
        (
            "range(20000)",
            ValueError,
            (
                "Dynamic breakdown expression 'range(20000)' produces 20000 values, "
                "which exceeds the maximum of 10000."
            ),
        ),
        (
            "range(100000000000000000000000)",
            ValueError,
            (
                "Dynamic breakdown expression 'range(100000000000000000000000)' "
                "produces too many values."
            ),
        ),
        (
            "list(range(20000))",
            ValueError,
            (
                "Dynamic breakdown expression 'range(20000)' produces 20000 values, "
                "which exceeds the maximum of 10000."
            ),
        ),
        ("range('a')", TypeError, "'str' object cannot be interpreted as an integer"),
        (
            "list()",
            ValueError,
            "list() must contain a single positional argument",
        ),
        (
            "list(1, 2)",
            ValueError,
            "list() must contain a single positional argument",
        ),
        (
            "list(x=1)",
            ValueError,
            "list() must contain a single positional argument",
        ),
        (
            "list(5)",
            ValueError,
            "list() only supports range() and literal collection expressions",
        ),
        (
            "sorted([1])",
            ValueError,
            "Unsupported dynamic breakdown expression: sorted([1])",
        ),
        ("x", ValueError, "Unsupported dynamic breakdown expression: x"),
        ("a.b()", ValueError, "Unsupported dynamic breakdown expression: a.b()"),
        ("1 + 2", ValueError, "Unsupported dynamic breakdown expression: 1 + 2"),
        (
            "range(3)()",
            ValueError,
            "Unsupported dynamic breakdown expression: range(3)()",
        ),
    ],
)
def test_expression_raises(expression: str, error: type[Exception], message: str):
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        evaluate(expression)


@pytest.mark.parametrize(
    ("opening", "closing"),
    [("[", "]"), ("(", ")"), ("{", "}")],
    ids=["list", "tuple", "set"],
)
def test_collection_with_too_many_items_raises_before_reading_them(
    opening: str, closing: str
):
    expression = opening + "x, " * 10_001 + closing
    unparsed = ast.unparse(ast.parse(expression, mode="eval").body)
    message = (
        f"Dynamic breakdown expression '{unparsed}' produces 10001 values, "
        "which exceeds the maximum of 10000."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        evaluate(expression)
