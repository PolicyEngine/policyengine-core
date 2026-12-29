"""Results of ``Variable.__init__`` for each kind of variable definition.

These tests record every attribute ``Variable.__init__`` sets, in the order it
sets them, for variables of each value type, for a variable that inherits
attributes from a parent class or from a baseline variable, and the exception
type and message for each invalid definition, so that a change to how the
method is organised can be checked against today's results.
"""

import datetime
import re
from typing import Any

import numpy as np
import pytest
from numpy.random import default_rng

from policyengine_core.country_template.entities import Household, Person
from policyengine_core.enums import Enum
from policyengine_core.errors import NonDeterministicFormulaError
from policyengine_core.periods import DAY, ETERNITY, MONTH, YEAR
from policyengine_core.variables import Variable


class Tenure(Enum):
    OWNER = "Owner"
    TENANT = "Tenant"


def formula(person: Any, period: Any, parameters: Any) -> Any:
    return person("x", period)


def formula_2020(person: Any, period: Any, parameters: Any) -> Any:
    return 1


def random_formula(person: Any, period: Any, parameters: Any) -> Any:
    return default_rng(0).random()


def custom_set_input(holder: Any, period: Any, array: Any) -> None:
    return None


def custom_output(simulation: Any, name: str, period: Any) -> None:
    return None


BASIC = {
    "value_type": float,
    "entity": Person,
    "definition_period": MONTH,
    "label": "Amount",
}

# The attributes every variable gets, in the order ``__init__`` sets them.
ATTRIBUTE_ORDER = [
    "name",
    "_explicit_attribute_names",
    "baseline_variable",
    "value_type",
    "dtype",
    "json_type",
    "default_value",
    "entity",
    "definition_period",
    "label",
    "end",
    "reference",
    "cerfa_field",
    "unit",
    "quantity_type",
    "documentation",
    "set_input",
    "calculate_output",
    "is_period_size_independent",
    "defined_for",
    "metadata",
    "category",
    "module_name",
    "index_in_module",
    "adds",
    "subtracts",
    "_uprating",
    "hidden_input",
    "current_law_read",
    "requires_computation_after",
    "exhaustive_parameter_dependencies",
    "min_value",
    "max_value",
    "formulas",
    "is_neutralized",
]

DEFAULTS = {
    "baseline_variable": None,
    "value_type": float,
    "dtype": np.float32,
    "json_type": "number",
    "default_value": 0,
    "entity": "person",
    "definition_period": "month",
    "label": "Amount",
    "end": None,
    "reference": None,
    "cerfa_field": None,
    "unit": None,
    "quantity_type": "flow",
    "documentation": None,
    "set_input": "set_input_divide_by_period",
    "calculate_output": None,
    "is_period_size_independent": False,
    "defined_for": None,
    "metadata": None,
    "category": None,
    "module_name": None,
    "index_in_module": None,
    "adds": None,
    "subtracts": None,
    "_uprating": None,
    "hidden_input": False,
    "current_law_read": False,
    "requires_computation_after": None,
    "exhaustive_parameter_dependencies": None,
    "min_value": None,
    "max_value": None,
    "formulas": [],
    "is_neutralized": False,
}


def snapshot(variable: Variable) -> dict[str, Any]:
    """Return each attribute the variable holds, with objects named."""
    attributes = {}
    for key, value in vars(variable).items():
        if key == "formulas":
            attributes[key] = list(value)
        elif key == "entity":
            attributes[key] = value.key
        elif key == "baseline_variable":
            attributes[key] = None if value is None else value.name
        elif key == "_explicit_attribute_names":
            attributes[key] = sorted(value)
        elif callable(value) and not isinstance(value, type):
            attributes[key] = value.__name__
        else:
            attributes[key] = value
    return attributes


def variable_class(name: str, attributes: dict, base: type = Variable) -> type:
    return type(name, (base,), attributes)


def attribute_order(after_json_type: list[str], uprating_name: str) -> list[str]:
    position = ATTRIBUTE_ORDER.index("json_type") + 1
    order = [
        *ATTRIBUTE_ORDER[:position],
        *after_json_type,
        *ATTRIBUTE_ORDER[position:],
    ]
    return [uprating_name if key == "_uprating" else key for key in order]


AMOUNT_ATTRIBUTES = {
    **BASIC,
    "formula": formula,
    "formula_2020_01": formula_2020,
    "reference": "https://law",
    "documentation": "\n    Indented\n    text\n",
    "unit": "currency-GBP",
    "cerfa_field": {"a": 1},
    "metadata": {"m": 1},
    "category": "tax",
    "end": "2030-12-31",
    "min_value": 0,
    "max_value": 10,
    "defined_for": "is_adult",
    "hidden_input": True,
    "exhaustive_parameter_dependencies": "gov.x",
    "requires_computation_after": "y",
}
AMOUNT_EXPECTED = {
    "end": datetime.date(2030, 12, 31),
    "reference": ["https://law"],
    "cerfa_field": {"a": 1},
    "unit": "currency-GBP",
    "documentation": "\nIndented\ntext\n",
    "defined_for": "is_adult",
    "metadata": {"m": 1},
    "category": "tax",
    "hidden_input": True,
    "requires_computation_after": "y",
    "exhaustive_parameter_dependencies": ["gov.x"],
    "min_value": 0,
    "max_value": 10,
    "formulas": ["0001-01-01", "2020-01-01"],
}

CASES = [
    (
        "amount",
        AMOUNT_ATTRIBUTES,
        [],
        "_uprating",
        {
            **AMOUNT_EXPECTED,
            "_explicit_attribute_names": sorted(
                key for key, value in AMOUNT_ATTRIBUTES.items() if value is not None
            ),
        },
    ),
    (
        "tenure",
        {
            "value_type": Enum,
            "possible_values": Tenure,
            "default_value": Tenure.TENANT,
            "entity": Household,
            "definition_period": YEAR,
            "label": "Tenure",
            "reference": ("a", "b"),
        },
        ["possible_values"],
        "_uprating",
        {
            "_explicit_attribute_names": [
                "default_value",
                "definition_period",
                "entity",
                "label",
                "possible_values",
                "reference",
                "value_type",
            ],
            "value_type": Enum,
            "dtype": np.int16,
            "json_type": "string",
            "possible_values": Tenure,
            "default_value": Tenure.TENANT,
            "entity": "household",
            "definition_period": "year",
            "label": "Tenure",
            "reference": ["a", "b"],
            "quantity_type": "stock",
            "set_input": "set_input_dispatch_by_period",
            "is_period_size_independent": True,
        },
    ),
    (
        "code",
        {
            "value_type": str,
            "max_length": 10,
            "entity": Person,
            "definition_period": ETERNITY,
            "label": "Code",
            "reference": ["x"],
        },
        ["max_length"],
        "_uprating",
        {
            "_explicit_attribute_names": [
                "definition_period",
                "entity",
                "label",
                "max_length",
                "reference",
                "value_type",
            ],
            "value_type": str,
            "dtype": "|S10",
            "json_type": "string",
            "max_length": 10,
            "default_value": "",
            "definition_period": "eternity",
            "label": "Code",
            "reference": ["x"],
            "quantity_type": "stock",
            "set_input": None,
            "is_period_size_independent": True,
        },
    ),
    (
        "name_text",
        {
            "value_type": str,
            "entity": Person,
            "definition_period": DAY,
            "label": "Name",
            "reference": {"title": "t"},
        },
        ["max_length"],
        "_uprating",
        {
            "_explicit_attribute_names": [
                "definition_period",
                "entity",
                "label",
                "reference",
                "value_type",
            ],
            "value_type": str,
            "dtype": object,
            "json_type": "string",
            "max_length": None,
            "default_value": "",
            "definition_period": "day",
            "label": "Name",
            "reference": [{"title": "t"}],
            "quantity_type": "stock",
            "set_input": None,
            "is_period_size_independent": True,
        },
    ),
    (
        "flag",
        {
            "value_type": bool,
            "entity": Person,
            "definition_period": YEAR,
            "label": "Flag",
            "set_input": custom_set_input,
            "calculate_output": custom_output,
            "unit": "/1",
            "quantity_type": "flow",
        },
        [],
        "_uprating",
        {
            "_explicit_attribute_names": [
                "calculate_output",
                "definition_period",
                "entity",
                "label",
                "quantity_type",
                "set_input",
                "unit",
                "value_type",
            ],
            "value_type": bool,
            "dtype": np.bool_,
            "json_type": "boolean",
            "default_value": False,
            "definition_period": "year",
            "label": "Flag",
            "unit": "/1",
            "set_input": "custom_set_input",
            "calculate_output": "custom_output",
            "is_period_size_independent": True,
        },
    ),
    (
        "ratio",
        {
            "value_type": float,
            "entity": Person,
            "definition_period": YEAR,
            "label": "Ratio",
            "unit": "/1",
            "uprating": "gov.index",
            "adds": None,
            "default_value": 2,
            "exhaustive_parameter_dependencies": ["a", "b"],
            "current_law_read": True,
            "index_in_module": 3,
            "module_name": "m",
            "is_period_size_independent": True,
        },
        [],
        "uprating",
        {
            "_explicit_attribute_names": [
                "current_law_read",
                "default_value",
                "definition_period",
                "entity",
                "exhaustive_parameter_dependencies",
                "index_in_module",
                "is_period_size_independent",
                "label",
                "module_name",
                "unit",
                "uprating",
                "value_type",
            ],
            "default_value": 2.0,
            "definition_period": "year",
            "label": "Ratio",
            "unit": "/1",
            "quantity_type": "stock",
            "set_input": "set_input_dispatch_by_period",
            "is_period_size_independent": True,
            "module_name": "m",
            "index_in_module": 3,
            "uprating": "gov.index",
            "current_law_read": True,
            "exhaustive_parameter_dependencies": ["a", "b"],
        },
    ),
    (
        "summed",
        {
            "value_type": int,
            "entity": Person,
            "definition_period": YEAR,
            "label": "Summed",
            "adds": ["a"],
            "subtracts": ["b"],
        },
        [],
        "_uprating",
        {
            "_explicit_attribute_names": [
                "adds",
                "definition_period",
                "entity",
                "label",
                "subtracts",
                "value_type",
            ],
            "value_type": int,
            "dtype": np.int32,
            "json_type": "integer",
            "definition_period": "year",
            "label": "Summed",
            "quantity_type": "stock",
            "set_input": "set_input_dispatch_by_period",
            "adds": ["a"],
            "subtracts": ["b"],
        },
    ),
    (
        "born",
        {
            "value_type": datetime.date,
            "entity": Person,
            "definition_period": ETERNITY,
            "label": "Born",
        },
        [],
        "_uprating",
        {
            "_explicit_attribute_names": [
                "definition_period",
                "entity",
                "label",
                "value_type",
            ],
            "value_type": datetime.date,
            "dtype": "datetime64[D]",
            "json_type": "string",
            "default_value": datetime.date(1970, 1, 1),
            "definition_period": "eternity",
            "label": "Born",
            "quantity_type": "stock",
            "set_input": None,
            "is_period_size_independent": True,
        },
    ),
]


@pytest.mark.parametrize(
    ("name", "attributes", "after_json_type", "uprating_name", "expected"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_variable_attributes(
    name: str,
    attributes: dict,
    after_json_type: list[str],
    uprating_name: str,
    expected: dict,
):
    variable = variable_class(name, attributes)()

    assert list(vars(variable)) == attribute_order(after_json_type, uprating_name)
    expected_snapshot = {**DEFAULTS, "name": name, **expected}
    if uprating_name == "uprating":
        del expected_snapshot["_uprating"]
    assert snapshot(variable) == expected_snapshot


def test_variable_inherits_declared_properties_from_its_parent_class():
    parent = variable_class("parent_amount", {**BASIC, "label": "Parent label"})
    child = variable_class("child_amount", {"formula": formula}, parent)

    variable = child()

    assert list(vars(variable)) == ATTRIBUTE_ORDER
    assert snapshot(variable) == {
        **DEFAULTS,
        "name": "child_amount",
        "_explicit_attribute_names": ["formula"],
        "label": "Parent label",
        "formulas": ["0001-01-01"],
    }


def test_variable_takes_unset_attributes_from_its_baseline_variable():
    baseline = variable_class("amount", AMOUNT_ATTRIBUTES)()
    reformed_class = variable_class(
        "amount",
        {
            "value_type": int,
            "entity": Household,
            "definition_period": YEAR,
            "label": "Reformed",
            "adds": ["q"],
        },
    )

    variable = reformed_class(baseline_variable=baseline)

    assert variable.baseline_variable is baseline
    assert list(vars(variable)) == ATTRIBUTE_ORDER
    assert snapshot(variable) == {
        **DEFAULTS,
        **AMOUNT_EXPECTED,
        "name": "amount",
        "_explicit_attribute_names": [
            "adds",
            "definition_period",
            "entity",
            "label",
            "value_type",
        ],
        "baseline_variable": "amount",
        "value_type": int,
        "dtype": np.int32,
        "json_type": "integer",
        "entity": "household",
        "definition_period": "year",
        "label": "Reformed",
        "defined_for": None,
        "adds": ["q"],
    }
    assert variable.formulas["2020-01-01"] is formula_2020


def test_empty_label_is_not_taken_from_the_baseline_variable():
    baseline = variable_class("amount", AMOUNT_ATTRIBUTES)()
    reformed_class = variable_class(
        "amount", {"formula_2025": formula_2020, "label": "", "unit": None}
    )

    with pytest.raises(ValueError, match=re.escape('Variable "amount" has no label')):
        reformed_class(baseline_variable=baseline)


def without(attributes: dict, name: str) -> dict:
    return {key: value for key, value in attributes.items() if key != name}


INVALID_CASES = [
    (
        "no_value_type",
        without(BASIC, "value_type"),
        ValueError,
        "Missing attribute 'value_type' in definition of variable 'no_value_type'.",
    ),
    (
        "list_value_type",
        {**BASIC, "value_type": list},
        ValueError,
        (
            "Invalid value '<class 'list'>' for attribute 'value_type' in variable "
            "'list_value_type'. Allowed values are 'dict_keys([<class 'bool'>, "
            "<class 'int'>, <class 'float'>, <class 'str'>, <enum 'Enum'>, "
            "<class 'datetime.date'>])'."
        ),
    ),
    (
        "no_entity",
        {**BASIC, "entity": None},
        ValueError,
        "Missing attribute 'entity' in definition of variable 'no_entity'.",
    ),
    (
        "text_entity",
        {**BASIC, "entity": "person"},
        ValueError,
        (
            "Invalid value 'person' for attribute 'entity' in variable "
            "'text_entity'. Must be an instance of Entity."
        ),
    ),
    (
        "weekly",
        {**BASIC, "definition_period": "week"},
        ValueError,
        (
            "Invalid value 'week' for attribute 'definition_period' in variable "
            "'weekly'. Allowed values are '('day', 'month', 'year', 'eternity')'."
        ),
    ),
    (
        "empty_label",
        {**BASIC, "label": ""},
        ValueError,
        'Variable "empty_label" has no label',
    ),
    (
        "no_label",
        without(BASIC, "label"),
        ValueError,
        'Variable "no_label" has no label',
    ),
    (
        "number_label",
        {**BASIC, "label": 3, "end": "bad"},
        ValueError,
        (
            "Invalid value '3' for attribute 'label' in variable 'number_label'. "
            "Must be of type '<class 'str'>'."
        ),
    ),
    (
        "unexpected",
        {**BASIC, "unexpected": 1, "zz": 2, "formula": formula},
        ValueError,
        (
            'Unexpected attributes in definition of variable "unexpected": '
            "'unexpected, zz'"
        ),
    ),
    (
        "enum_without_values",
        {**BASIC, "value_type": Enum, "default_value": Tenure.OWNER},
        ValueError,
        (
            "Missing attribute 'possible_values' in definition of variable "
            "'enum_without_values'."
        ),
    ),
    (
        "enum_of_int",
        {**BASIC, "value_type": Enum, "possible_values": int, "default_value": 1},
        ValueError,
        (
            "Invalid value '<class 'int'>' for attribute 'possible_values' in "
            "variable 'enum_of_int'. Must be a subclass of <enum 'Enum'>."
        ),
    ),
    (
        "enum_without_default",
        {**BASIC, "value_type": Enum, "possible_values": Tenure},
        ValueError,
        (
            "Missing attribute 'default_value' in definition of variable "
            "'enum_without_default'."
        ),
    ),
    (
        "enum_text_default",
        {
            **BASIC,
            "value_type": Enum,
            "possible_values": Tenure,
            "default_value": "OWNER",
        },
        ValueError,
        (
            "Invalid value 'OWNER' for attribute 'default_value' in variable "
            "'enum_text_default'. Must be of type '<enum 'Tenure'>'."
        ),
    ),
    (
        "bad_end",
        {**BASIC, "end": "2020/01/01"},
        ValueError,
        (
            "Incorrect 'end' attribute format in 'bad_end'. 'YYYY-MM-DD' expected "
            "where YYYY, MM and DD are year, month and day. Found: 2020/01/01"
        ),
    ),
    (
        "formula_after_end",
        {**BASIC, "end": "2019-12-31", "formula_2020": formula_2020},
        ValueError,
        (
            'You declared that "formula_after_end" ends on "2019-12-31", but you '
            'wrote a formula to calculate it from "2020-01-01" (formula_2020). The '
            '"end" attribute of a variable must be posterior to the start dates of '
            "all its formulas."
        ),
    ),
    (
        "mixed_modes",
        {**BASIC, "formula": formula, "adds": ["a"]},
        ValueError,
        (
            'Variable "mixed_modes" mixes computation modes: formula and '
            "adds/subtracts. Variables must use at most one of formula, "
            "adds/subtracts, or uprating; plain input or constant variables should "
            "use none."
        ),
    ),
    (
        "mixed_modes_and_unexpected",
        {**BASIC, "unexpected": 1, "uprating": "u", "adds": ["a"]},
        ValueError,
        (
            'Variable "mixed_modes_and_unexpected" mixes computation modes: '
            "adds/subtracts and uprating. Variables must use at most one of "
            "formula, adds/subtracts, or uprating; plain input or constant "
            "variables should use none."
        ),
    ),
    (
        "uprated_text",
        {**BASIC, "value_type": str, "uprating": "gov.index"},
        ValueError,
        (
            'Variable "uprated_text" has uprating "gov.index", but its value_type is '
            "str. Uprating multiplies the latest earlier input by an index ratio, so "
            "only bool, int and float variables can be uprated. Remove uprating: "
            "with auto_carry_over_input_variables, an input without it carries over "
            "to later periods unchanged."
        ),
    ),
    (
        "bounds",
        {**BASIC, "min_value": 5, "max_value": 1},
        ValueError,
        "min_value cannot be greater than max_value",
    ),
    (
        "text_default",
        {**BASIC, "default_value": "x"},
        ValueError,
        (
            "Invalid value 'x' for attribute 'default_value' in variable "
            "'text_default'. Must be of type '<class 'float'>'."
        ),
    ),
    (
        "number_with_length",
        {**BASIC, "max_length": 3},
        ValueError,
        (
            'Unexpected attributes in definition of variable "number_with_length": '
            "'max_length'"
        ),
    ),
    (
        "text_length",
        {**BASIC, "value_type": str, "max_length": "3"},
        ValueError,
        (
            "Invalid value '3' for attribute 'max_length' in variable "
            "'text_length'. Must be of type '<class 'int'>'."
        ),
    ),
    (
        "random",
        {**BASIC, "formula": random_formula},
        NonDeterministicFormulaError,
        (
            "The formula for 'random' references numpy.random.default_rng, but "
            "rules-engine "
            "formulas must be deterministic functions of their inputs. Remove the "
            "random call. If you need a stochastic input, compute it once when "
            "building the dataset (with a seeded generator) and store it as an "
            "input variable instead."
        ),
    ),
    (
        "bad_formula_name",
        {**BASIC, "formula_x": formula},
        ValueError,
        (
            'Unrecognized formula name in variable "bad_formula_name". Expecting '
            '"formula_YYYY" or "formula_YYYY_MM" or "formula_YYYY_MM_DD where YYYY, '
            'MM and DD are year, month and day. Found: "formula_x".'
        ),
    ),
    (
        "number_hidden_input",
        {**BASIC, "hidden_input": 1},
        ValueError,
        (
            "Invalid value '1' for attribute 'hidden_input' in variable "
            "'number_hidden_input'. Must be of type '<class 'bool'>'."
        ),
    ),
    (
        "list_metadata",
        {**BASIC, "metadata": []},
        ValueError,
        (
            "Invalid value '[]' for attribute 'metadata' in variable "
            "'list_metadata'. Must be of type '<class 'dict'>'."
        ),
    ),
]


@pytest.mark.parametrize(
    ("name", "attributes", "error", "message"),
    INVALID_CASES,
    ids=[case[0] for case in INVALID_CASES],
)
def test_invalid_variable_raises(
    name: str, attributes: dict, error: type[Exception], message: str
):
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        variable_class(name, attributes)()
