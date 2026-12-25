"""The script that writes older uprating blocks in the four-part structure."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import cast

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
        (
            "uprating:\n    parameter: self",
            "calculated:\n    function: {core}:grow_at_own_rate",
        ),
        (
            "uprating:\n    # Why.\n    parameter: self  # A rate.\n    number: 3",
            (
                "calculated:\n    # Why.\n"
                "    function: {core}:grow_at_own_rate # A rate.\n"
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
        (
            "uprating: {parameter: 'scale[0].amount', rounding: 5.0}",
            (
                "uprating: {index: {parameter: 'scale[0].amount'}, "
                "rounding: {type: nearest, interval: 5.0, halves: even}}"
            ),
        ),
        (
            "uprating:\n    parameter: scale[0].amount\n    rounding: 5.0",
            (
                "uprating:\n    index:\n      parameter: scale[0].amount\n"
                "    rounding:\n      type: nearest\n      interval: 5.0\n"
                "      halves: even"
            ),
        ),
    ],
    ids=[
        "self",
        "self with a setting",
        "self in a block",
        "self with comments",
        "an index alone",
        "a comment",
        "braces",
        "part of a scale, in braces",
        "part of a scale",
    ],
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


#: Files with a block that the script can't write in the structure: the text, and what
#: the script says about the block.
UNSTATED = {
    "self beside interpolation": (
        """\
values: {2020-01-01: 100, 2024-01-01: 140}
metadata:
  interpolation: {interval: year}
  uprating:
    parameter: self
""",
        "interpolated values",
    ),
    "a cadence that reads the end of February": (
        """\
values: {2021-07-01: 0.7163}
metadata:
  uprating:
    parameter: index
    at_defined_interval:
      start: 0001-02-28
      end: 0002-02-28
      enactment: 0003-07-01
""",
        "on the same day of every year",
    ),
    "a cadence after two removals": (
        """\
values: {2021-04-06: 5, 2023-09-30: null, 2024-09-30: null}
metadata:
  uprating:
    parameter: index
    at_defined_interval:
      start: 0001-01-01
      end: 0002-01-01
      enactment: 0002-04-06
""",
        "more than one `null`",
    ),
    "a start after the last value's removal": (
        """\
values: {2018-12-31: 314, 2025-04-01: null}
metadata:
  uprating:
    parameter: index
    start_instant: 2026-01-01
""",
        "no value at its `start_instant`",
    ),
    "a value written as a block of text": (
        """\
values: {2024-01-01: 1}
metadata:
  uprating:
    parameter: >-
      index
  unit: year
""",
        "a setting is written as a block of text",
    ),
    "a scale's growth between a threshold's law values": (
        """\
brackets:
  - threshold: {2020-01-01: 3, 2025-01-01: 7}
    amount: {2020-01-01: 100}
metadata:
  uprate_thresholds: true
  uprating: {parameter: index, start_instant: 2022-01-01}
""",
        "between the parameter's own values",
    ),
    "a scale's base amount for its thresholds": (
        """\
brackets:
  - threshold: {2020-01-01: 3}
    amount: {2020-01-01: 100}
metadata:
  uprate_thresholds: true
  uprating: {parameter: index, base: {period: 2022}}
""",
        "its parameters have different amounts at the base period",
    ),
    "a bracket's override with its component's own rate": (
        """\
brackets:
  - threshold: {2020-01-01: 3}
    amount: {2020-01-01: 100, 2021-01-01: 110}
    metadata: {amount: {uprating: self}}
""",
        "which only a parameter itself has",
    ),
    "a block that a folder's metadata replaces": (
        """\
metadata: {propagate_metadata_to_children: true, uprating: index}
amount:
  values: {2020-01-01: 100, 2021-01-01: 110}
  metadata: {uprating: self}
""",
        "another block takes its place",
    ),
    "a folder that doesn't pass its growth on": (
        """\
metadata:
  uprating: {parameter: index, start_instant: 2022-01-01}
amount: {2020-01-01: 100}
""",
        "core gives it to no parameter",
    ),
    "a folder of other files": (
        """\
metadata:
  propagate_metadata_to_children: true
  uprating: {parameter: index, start_instant: 2022-01-01}
""",
        "the values it grows from are in other files",
    ),
    "a tag that the new text can't follow": (
        """\
values: {2024-01-01: 1}
metadata:
  uprating: !!map
    parameter: index
    rounding: 5.0
""",
        "the script can't write it so that it reads back",
    ),
    "a law value that isn't a value": (
        """\
amount:
  values: {2024-01-01: None}
  metadata: {uprating: {parameter: index}}
""",
        "core can't read the file",
    ),
    "a file that core can't read": (
        """\
brackets: 5
metadata: {uprating: {parameter: index}}
""",
        "core can't read the file",
    ),
}


@pytest.mark.parametrize(("text", "reason"), UNSTATED.values(), ids=UNSTATED.keys())
def test_form_that_the_structure_lacks_is_listed(script, text, reason):
    new_text, unchanged = script.rewritten(text)

    assert new_text == text
    assert len(unchanged) == 1
    assert reason in unchanged[0][1]


def test_shared_block_leaves_the_others_to_be_rewritten(script):
    alone = "a:\n  values: {2024-01-01: 1}\n  metadata:\n    uprating: BLOCK\n"
    shared = SHARED["a block"][0].replace("a:\n  v", "c:\n  v")

    new_text, unchanged = script.rewritten(
        alone.replace("BLOCK", "{parameter: index}") + shared
    )

    assert new_text == alone.replace("BLOCK", "index") + shared
    assert [position for position, _ in unchanged] == [8, 14]


def test_override_of_one_component_is_rewritten(script):
    text = """\
brackets:
  - threshold: {2020-01-01: 3}
    amount: {2020-01-01: 100}
    metadata:
      threshold:
        uprating:
          parameter: index
          rounding: 5.0
      amount: {uprating: {parameter: index}}
"""
    new_text, unchanged = script.rewritten(text)

    assert unchanged == []
    assert (
        new_text
        == """\
brackets:
  - threshold: {2020-01-01: 3}
    amount: {2020-01-01: 100}
    metadata:
      threshold:
        uprating:
          index:
            parameter: index
          rounding:
            type: nearest
            interval: 5.0
            halves: even
      amount: {uprating: index}
"""
    )


def test_component_that_grows_at_its_own_rate_keeps_its_values(script, tmp_path):
    file = tmp_path / "scale.yaml"
    file.write_text(
        """\
brackets:
  - threshold: {2020-01-01: 0}
    amount:
      values: {2020-01-01: 100, 2021-01-01: 110}
      metadata: {uprating: self}
metadata: {uprating: {parameter: index}}
"""
    )

    def amounts() -> list:
        root = ParameterNode(data={"index": {"values": FORMS["index"]}})
        # A tree holds scales too, though add_child's annotation leaves them out.
        scale = cast("ParameterNode", load_parameter_file(str(file), "scale"))
        root.add_child("scale", scale)
        uprate_parameters(root)
        return [
            (entry.instant_str, entry.value)
            for parameter in root.get_descendants()
            if isinstance(parameter, Parameter) and parameter.name == "scale[0].amount"
            for entry in parameter.values_list
        ]

    before = amounts()
    script.main([tmp_path])

    assert "grow_at_own_rate" in file.read_text()
    assert len(before) > 2
    assert amounts() == before


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["Unix", "Windows"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_rewriting_keeps_the_files_newlines_and_encoding(
    script, tmp_path, newline, encoding
):
    """A file in ``utf-8-sig`` starts with a byte order mark."""
    file = tmp_path / "amount.yaml"
    file.write_bytes(COMMENTED.replace("\n", newline).encode(encoding))

    script.main([tmp_path])

    assert file.read_bytes() == REWRITTEN.replace("\n", newline).encode(encoding)


def test_index_in_the_braces_of_the_metadata_is_quoted_where_it_needs_to_be(script):
    text = "values: {{2024-01-01: 1}}\nmetadata: {{unit: year, uprating: {}}}\n"

    new_text, unchanged = script.rewritten(text.format("{parameter: 'scale[0].rate'}"))

    assert new_text == text.format("'scale[0].rate'")
    assert unchanged == []


#: Folders whose blocks share text through an anchor, and the text lines listed.
SHARED = {
    "a block": (
        """\
a:
  values: {2024-01-01: 1}
  metadata:
    uprating: &rule
      parameter: index
      rounding: 5.0
b:
  values: {2024-01-01: 2}
  metadata:
    uprating: *rule
""",
        [4, 10],
    ),
    "a setting": (
        """\
a:
  values: {2024-01-01: 1}
  metadata:
    uprating:
      parameter: index
      rounding: &step 5.0
b:
  values: {2024-01-01: 2}
  metadata:
    uprating:
      parameter: index
      rounding: *step
""",
        [4, 10],
    ),
    "a metadata block": (
        """\
a:
  values: {2024-01-01: 1}
  metadata: &shared
    uprating:
      parameter: index
      rounding: 5.0
b:
  values: {2024-01-01: 2}
  metadata: *shared
""",
        [4],
    ),
    "a merged metadata block": (
        """\
a:
  values: {2024-01-01: 1}
  metadata: &shared
    uprating:
      parameter: index
      rounding: 5.0
b:
  values: {2024-01-01: 2}
  metadata:
    <<: *shared
    unit: year
""",
        [4],
    ),
}


@pytest.mark.parametrize(("text", "positions"), SHARED.values(), ids=SHARED.keys())
def test_block_that_an_anchor_shares_is_listed(script, text, positions):
    new_text, unchanged = script.rewritten(text)

    assert new_text == text
    assert [position for position, _ in unchanged] == positions
    assert all("anchor" in reason for _, reason in unchanged)
