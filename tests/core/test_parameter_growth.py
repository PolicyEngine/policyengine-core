"""Growth with an index in the four-part structure, and calculated parameters."""

import importlib
import json
from pathlib import Path

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    uprate_parameters,
)

INDEXING = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "indexing_examples.json").read_text()
)
FUNCTIONS = "tests.core.test_parameter_growth"


def tree(**parameters) -> ParameterNode:
    """Return a tree of parameters whose files are in the package of this test."""
    root = ParameterNode(data={})
    for name, data in parameters.items():
        root.add_child(name, Parameter(name, data, file_path=__file__))
    return root


def values_of(root: ParameterNode, name: str) -> dict:
    parameter = root.children[name]
    assert isinstance(parameter, Parameter)
    return {entry.instant_str: entry.value for entry in reversed(parameter.values_list)}


def double(inputs):
    """Return twice the first declared input, on each of its dates."""
    path = inputs.arguments["of"]
    return {entry.date: entry.value * 2 for entry in inputs.input_values(path)}


@pytest.mark.parametrize(
    "example",
    INDEXING["examples"],
    ids=[example["name"] for example in INDEXING["examples"]],
)
def test_indexing_matches_app_examples(example):
    growth = importlib.import_module("policyengine_core.parameters.growth")
    index_name = example["indexing"]["index"]["parameter"]
    is_current_law = index_name == "current_law"
    parameter = Parameter(
        "amount",
        {
            "values": example["index_values"]
            if is_current_law
            else {f"{example['start_year']}-01-01": 0}
        },
    )
    index = (
        parameter if is_current_law else Parameter(index_name, example["index_values"])
    )

    calculated = importlib.import_module("policyengine_core.parameters.calculated")
    start = f"{example['start_year']}-01-01"
    month, day = INDEXING["index_reading_days"][example["country"]]

    grown = growth.grow_reform_value(
        growth.UpratingRule.from_dict(example["indexing"]),
        parameter,
        index,
        calculated.DatedValue(start, example["value"]),
        reading_day=(month, day),
    )

    reformed = Parameter("reformed", {start: example["value"], **grown})
    assert {year: reformed(f"{year}-01-01") for year in example["values"]} == example[
        "values"
    ]
    assert set(grown) <= {f"{year}-01-01" for year in example["values"]}


def test_calculated_parameter_order():
    root = tree(
        # Names in the opposite order of the dependencies, as the order without them
        # follows the names.
        a_grown={
            "values": {"2025-01-01": 10},
            "metadata": {"uprating": "b_calculated"},
        },
        b_calculated={
            "values": {"2020-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": ["c_grown"],
                    "arguments": {"of": "c_grown"},
                }
            },
        },
        c_grown={
            "values": {"2025-01-01": 100},
            "metadata": {"uprating": "d_index"},
        },
        d_index={"values": {"2025-01-01": 1, "2026-01-01": 1.5}},
    )

    uprate_parameters(root)

    assert values_of(root, "c_grown") == {"2025-01-01": 100, "2026-01-01": 150}
    assert values_of(root, "b_calculated") == {
        "2020-01-01": None,
        "2025-01-01": 200,
        "2026-01-01": 300,
    }
    assert values_of(root, "a_grown") == {"2025-01-01": 10, "2026-01-01": 15}


def test_calculated_parameter_cycle_is_refused():
    def calculated_from(name):
        return {
            "values": {"2025-01-01": 1},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": [name],
                    "arguments": {"of": name},
                }
            },
        }

    root = tree(
        first=calculated_from("second"),
        second={"values": {"2025-01-01": 1}, "metadata": {"uprating": "third"}},
        third=calculated_from("first"),
        outside=calculated_from("first"),
    )

    with pytest.raises(ValueError, match=r"first -> second -> third -> first$"):
        uprate_parameters(root)
