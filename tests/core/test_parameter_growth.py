"""Growth with an index in the four-part structure, and calculated parameters."""

import importlib
import json
import re
from pathlib import Path

import pytest

from policyengine_core.country_template.entities import entities as country_entities
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    uprate_parameters,
)
from policyengine_core.periods import instant
from policyengine_core.reforms import Reform
from policyengine_core.taxbenefitsystems import TaxBenefitSystem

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


def test_calculated_values_fill_the_dates_without_a_law_value():
    root = tree(
        source={
            "values": {
                "2024-01-01": 1,
                "2025-01-01": 2,
                "2026-01-01": 3,
                "2027-01-01": 4,
            }
        },
        doubled={
            "values": {"2024-01-01": 100, "2026-01-01": 300, "2027-01-01": None},
            "metadata": {
                "calculated": {
                    "function": f"{FUNCTIONS}:double",
                    "inputs": ["source"],
                    "arguments": {"of": "source"},
                }
            },
        },
    )

    uprate_parameters(root)

    assert values_of(root, "doubled") == {
        "2024-01-01": 100,
        "2025-01-01": 4,
        "2026-01-01": 300,
        "2027-01-01": 8,
    }


#: Blocks that core refuses, and what the error says about each.
REFUSED = {
    "a function in another package": (
        {"function": "json:loads"},
        "json:loads is neither in the package that owns the parameter's file",
    ),
    "a function that doesn't exist": (
        {"function": f"{FUNCTIONS}:triple"},
        f"{FUNCTIONS} has no function `triple`",
    ),
    "no module": ({"function": "double"}, "isn't written `module:name`"),
    "an unknown key": (
        {"function": f"{FUNCTIONS}:double", "input": ["source"]},
        "takes only `function`, `inputs` and `arguments`, not `input`",
    ),
    "an input that doesn't exist": (
        {"function": f"{FUNCTIONS}:double", "inputs": ["missing"]},
        "missing",
    ),
}


@pytest.mark.parametrize(
    ("calculated", "message"), REFUSED.values(), ids=REFUSED.keys()
)
def test_calculated_block_is_refused(calculated, message):
    root = tree(
        doubled={
            "values": {"2025-01-01": None},
            "metadata": {"calculated": calculated},
        },
        source={"values": {"2025-01-01": 1}},
    )

    with pytest.raises(ValueError, match=re.escape(message)) as refusal:
        uprate_parameters(root)

    assert "doubled" in str(refusal.value)


def test_calculated_and_uprating_metadata_together_are_refused():
    root = tree(
        doubled={
            "values": {"2025-01-01": 1},
            "metadata": {
                "calculated": {"function": f"{FUNCTIONS}:double"},
                "uprating": "source",
            },
        },
        source={"values": {"2025-01-01": 1}},
    )

    with pytest.raises(ValueError, match="both `calculated` and `uprating`"):
        uprate_parameters(root)


def test_dependents_come_in_dependency_order():
    growth = importlib.import_module("policyengine_core.parameters.growth")
    calculated = {
        "calculated": {"function": f"{FUNCTIONS}:double", "inputs": ["z_index"]}
    }
    dependencies = growth.ParameterDependencies(
        tree(
            a_grown={
                "values": {"2025-01-01": None},
                "metadata": {"uprating": "b_calculated"},
            },
            b_calculated={"values": {"2025-01-01": None}, "metadata": calculated},
            c_grown={
                "values": {"2025-01-01": None},
                "metadata": {"uprating": "z_index"},
            },
            other={"values": {"2025-01-01": None}},
            z_index={"values": {"2025-01-01": None}},
        )
    )

    assert dependencies.dependents(["z_index"]) == [
        "b_calculated",
        "a_grown",
        "c_grown",
    ]
    # A changed function's own changes may be what it follows, so it runs again. A
    # parameter that grows with an index doesn't grow again from its own change.
    assert dependencies.dependents(["b_calculated"]) == ["b_calculated", "a_grown"]
    assert dependencies.dependents(["c_grown", "other"]) == []
    with pytest.raises(ValueError, match="No parameter has the path missing"):
        dependencies.dependents(["missing"])


def test_system_gives_the_reading_day_that_a_file_leaves_out(tmp_path):
    (tmp_path / "prices.yaml").write_text(
        "{2024-01-01: 100, 2024-03-01: 200, 2025-01-01: 300, 2025-03-01: 500}"
    )
    (tmp_path / "amount.yaml").write_text(
        "values: {2024-01-01: 10}\n"
        "metadata: {uprating: {index: {parameter: prices, read: {}}}}\n"
    )

    class JanuarySystem(TaxBenefitSystem):
        entities = country_entities
        parameters_dir = tmp_path

    class AprilSystem(JanuarySystem):
        index_reading_day = (4, 30)

    class ReadingReform(Reform):
        def apply(self):
            """Change nothing."""

    january, april = JanuarySystem(), AprilSystem()
    january_2025 = instant("2025-01-01")
    assert january_2025 is not None
    assert january.get_parameters_at_instant(january_2025)["amount"] == 30
    assert april.get_parameters_at_instant(january_2025)["amount"] == 25
    assert ReadingReform(april).index_reading_day == (4, 30)
