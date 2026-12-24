"""The script that writes older uprating blocks in the four-part structure."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    load_parameter_file,
    uprate_parameters,
)

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "rewrite_uprating_metadata.py"

FORMS = json.loads(
    (ROOT / "tests" / "fixtures" / "todays_uprating_forms.json").read_text()
)

#: A file with comments, its own number and date text, and what the script writes.
COMMENTED = """\
description: An amount.  # kept
values:
  2024-01-01: 2_000
metadata:
  unit: currency-USD
  uprating:  # beside the key
    # Above the index.
    parameter: index  # beside the index
    # Above the base.
    base:
      # Above the period.
      period: 2007-10-01
      value: 2_000  # beside the value
      floor: true  # beside the floor

    rounding:
      type: downwards
      interval: 1_250  # beside the interval
  # After the block.
  period: year
"""
REWRITTEN = """\
description: An amount.  # kept
values:
  2024-01-01: 2_000
metadata:
  unit: currency-USD
  uprating:  # beside the key
    # Above the index.
    index:
      parameter: index # beside the index
    # Above the base.
    grow_from:
      base:
        # Above the period.
        period: 2007-10-01
        value: 2_000 # beside the value
    rounding:
      type: downwards
      interval: 1_250 # beside the interval
      applies_to: increase
    limits:
      minimum: base # beside the floor
  # After the block.
  period: year
"""


@pytest.fixture(scope="module")
def script():
    """Load the script's module from its path, since it isn't in a package."""
    spec = importlib.util.spec_from_file_location("rewrite_uprating_metadata", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def grown_history(file: Path) -> list:
    """Return the values of a file's parameter after growth, newest first."""
    amount = load_parameter_file(str(file), "amount")
    assert isinstance(amount, Parameter)
    root = ParameterNode(data={"index": {"values": FORMS["index"]}})
    root.add_child("amount", amount)
    uprate_parameters(root)
    # The text tells a whole number from a float.
    return [
        (entry.instant_str, json.dumps(entry.value)) for entry in amount.values_list
    ]


#: Forms whose values the structure gives in another way. A float product is a little
#: over a whole number of intervals and rounds up; the exact one doesn't. A cadence
#: that carries the unrounded amount gives floats, and the structure whole numbers.
EXPECTED_DIFFERENCES = {"last-value-upwards", "cadence-carried-unrounded-nearest"}


@pytest.mark.parametrize(
    "form", FORMS["cases"], ids=[form["name"] for form in FORMS["cases"]]
)
def test_rewritten_forms_give_the_same_values(script, tmp_path, form):
    file = tmp_path / "amount.yaml"
    metadata = {"uprating": form["uprating"]}
    file.write_text(yaml.safe_dump({"values": form["values"], "metadata": metadata}))
    before = grown_history(file)

    script.main([tmp_path])

    after = grown_history(file)
    if form["name"] in EXPECTED_DIFFERENCES:
        assert after != before
    else:
        assert after == before


def test_rewriting_changes_only_the_block_and_keeps_its_comments(
    script, tmp_path, capsys
):
    file = tmp_path / "folder" / "amount.yaml"
    file.parent.mkdir()
    file.write_text(COMMENTED)

    assert script.main([tmp_path]) == 0

    assert file.read_text() == REWRITTEN
    assert capsys.readouterr().out == f"{file}\n"


def test_check_lists_the_files_and_changes_none(script, tmp_path, capsys):
    older, current = tmp_path / "a.yaml", tmp_path / "b.yaml"
    older.write_text(COMMENTED)
    current.write_text(REWRITTEN)

    assert script.main([tmp_path], check=True) == 1
    assert capsys.readouterr().out == f"{older}\n"
    assert older.read_text() == COMMENTED

    assert script.main([current], check=True) == 0


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ("uprating: self", "calculated:\n    function: {core}:grow_at_own_rate"),
        (
            "uprating:\n    parameter: self\n    number: 3",
            (
                "calculated:\n    function: {core}:grow_at_own_rate\n"
                "    arguments:\n      number: 3"
            ),
        ),
        ("uprating:\n    parameter: index", "uprating: index"),
        (
            "uprating:\n    # Why.\n    parameter: index",
            "uprating:\n    # Why.\n    index:\n      parameter: index",
        ),
        (
            "uprating: {parameter: index, rounding: {type: nearest, interval: 25}}",
            (
                "uprating: {index: {parameter: index}, "
                "rounding: {type: nearest, interval: 25, halves: even}}"
            ),
        ),
    ],
    ids=["self", "self with a setting", "an index alone", "a comment", "braces"],
)
def test_rewritten_text(script, block, expected):
    text = "values:\n  2024-01-01: 1\nmetadata:\n  {}\n  unit: year\n"

    new_text, unchanged = script.rewritten(text.format(block))

    core = "policyengine_core.parameters.calculations"
    assert new_text == text.format(expected.replace("{core}", core))
    assert unchanged == []


def test_each_block_of_a_scale_is_rewritten(script):
    text = """\
metadata:
  uprating:
    parameter: index
    rounding: {type: nearest, interval: 5}
  threshold_uprating: other
brackets:
  - threshold: {2024-01-01: 0}
    amount: {2024-01-01: 5}
  - threshold:
      values: {2024-01-01: 10}
      metadata:
        uprating:
          parameter: index
          rounding: 0.5
    amount: {2024-01-01: 7}
"""

    new_text, unchanged = script.rewritten(text)

    assert unchanged == []
    assert (
        new_text
        == """\
metadata:
  uprating:
    index:
      parameter: index
    rounding:
      type: nearest
      interval: 5
      halves: even
  threshold_uprating: other
brackets:
  - threshold: {2024-01-01: 0}
    amount: {2024-01-01: 5}
  - threshold:
      values: {2024-01-01: 10}
      metadata:
        uprating:
          index:
            parameter: index
          rounding:
            type: nearest
            interval: 0.5
            halves: even
    amount: {2024-01-01: 7}
"""
    )


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        (
            "{parameter: index, start_instant: 2023-01-01}",
            "between the parameter's own values",
        ),
        ("{parameter: index, round: 5}", "it doesn't take `round`"),
        ("{parameter: index, # why\n    rounding: 0.5}", "a comment inside"),
    ],
    ids=["a value the structure can't state", "an unknown key", "a comment in braces"],
)
def test_block_left_as_it_is_is_listed(script, tmp_path, capsys, block, reason):
    text = f"values:\n  2024-01-01: 1\nmetadata:\n  uprating: {block}\n"
    file = tmp_path / "amount.yaml"
    file.write_text(text)

    assert script.main([tmp_path], check=True) == 0

    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err.startswith(f"{file}:4: left as it is: ")
    assert reason in printed.err
