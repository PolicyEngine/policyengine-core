import math
import os
import warnings
from pathlib import Path

import pytest

from policyengine_core import CoreDeprecationWarning
from policyengine_core import warnings as core_warnings
from policyengine_core.parameters import (
    ParameterNode,
    ParameterParsingError,
    ParameterScale,
    load_parameter_file,
)
from policyengine_core.periods import Instant
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE

BASE_DIR = str(Path(os.path.abspath(__file__)).parent)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps
year = 2016


def check_fails_with_message(file_name, keywords):
    path = str(Path(BASE_DIR) / file_name) + ".yaml"
    try:
        load_parameter_file(path, file_name)
    except ParameterParsingError as e:
        content = str(e)
        for keyword in keywords:
            assert keyword in content
        raise


@pytest.mark.parametrize(
    "test",
    [
        (
            "indentation",
            {
                "Invalid YAML",
                "indentation.yaml",
                "line 2",
                "mapping values are not allowed",
            },
        ),
        (
            "wrong_date",
            {
                "Error parsing parameter file",
                "Properties must be valid YYYY-MM-DD instants",
            },
        ),
        (
            "wrong_value",
            {"not one of the allowed types", "wrong_value[2015-12-01]", "1A"},
        ),
        ("wrong_type_in_parameter", {"must be of type object"}),
        ("wrong_type_in_value_history", {"must be of type object"}),
        ("wrong_type_in_scale", {"must be of type object"}),
        ("wrong_type_in_brackets", {"must be of type array"}),
        ("wrong_type_in_bracket", {"must be of type object"}),
        ("missing_value", {"missing", "value"}),
        ("duplicate_key", {"duplicate"}),
    ],
)
def test_parsing_errors(test):
    with pytest.raises(ParameterParsingError):
        check_fails_with_message(*test)


def test_array_type():
    path = str(Path(BASE_DIR) / "array_type.yaml")
    parameter = load_parameter_file(path, "array_type")

    assert parameter(Instant((2015, 1, 1))) == ["FR"]
    assert parameter(Instant((2019, 1, 1))) == ["ES", "FR", "IT", "NZ"]


def test_filesystem_hierarchy():
    path = str(Path(BASE_DIR) / "filesystem_hierarchy")
    parameters = ParameterNode("", directory_path=path)
    parameters_at_instant = parameters("2016-01-01")
    assert parameters_at_instant.node1.param == 1.0


def test_yaml_hierarchy():
    path = str(Path(BASE_DIR) / "yaml_hierarchy")
    parameters = ParameterNode("", directory_path=path)
    parameters_at_instant = parameters("2016-01-01")
    assert parameters_at_instant.node1.param == 1.0


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("key", ["amount", "rate", "average_rate"])
def test_bracket_needs_overlapping_histories(key: str) -> None:
    brackets = [
        {
            "threshold": {"2020-01-01": 0, "2022-01-01": None},
            key: {"2021-01-01": {"value": 0}},
        },
        {
            "threshold": {"2020-01-01": 100, "2021-01-01": None},
            key: {"2021-01-01": 1},
        },
        {"threshold": {"2020-01-01": 200}, key: {"2020-01-01": {"value": None}}},
        {"threshold": {"2020-01-01": None}, key: {"2020-01-01": 1}},
    ]
    with pytest.warns(UserWarning, match=r"tax\.scale\[") as caught:
        scale = ParameterScale("tax.scale", {"brackets": brackets}, "tax.yaml")

    # average_rate, a retired key, gives its own warning too.
    record = [
        warning for warning in caught if warning.category is not CoreDeprecationWarning
    ]
    assert len(record) == 3
    for index, warning in enumerate(record, start=1):
        assert warning.category is core_warnings.ParameterBracketWarning
        assert f"tax.scale[{index}]" in str(warning.message)
        assert "tax.yaml" in str(warning.message)
    assert "overlap" in str(record[0].message)
    assert "amount, rate or average_rate" in str(record[1].message)
    assert "threshold" in str(record[2].message)
    result = scale.get_at_instant(Instant((2021, 1, 1)))
    assert result is not None
    assert result.thresholds == [0]


def test_only_positive_infinity_histories_are_end_markers() -> None:
    markers = {"2020-01-01": {"value": math.inf}, "2021-01-01": "expected"}
    brackets = [
        {"threshold": {"2020-01-01": math.inf}},
        {"threshold": {"values": markers}},
        {"threshold": {"2020-01-01": math.inf, "2021-01-01": None}},
        {"threshold": {"2020-01-01": 100, "2021-01-01": math.inf}},
        {"threshold": {"2020-01-01": -math.inf}},
        {"threshold": {"2020-01-01": "expected"}},
    ]
    with pytest.warns(UserWarning, match=r"scale\[") as record:
        ParameterNode(data={"scale": {"brackets": brackets}})

    assert len(record) == 4
    for index, warning in enumerate(record, start=2):
        assert f"scale[{index}]" in str(warning.message)


def test_unnamed_scale_identifies_each_skipped_bracket(tmp_path: Path) -> None:
    path = tmp_path / "rates.yaml"
    path.write_text(
        "brackets:\n"
        "- threshold: {2020-01-01: 0}\n"
        "- threshold: {2020-01-01: 100}\n"
        "  base: {2020-01-01: 1}\n"
        "- rate: {2020-01-01: 0.1}\n"
        "- {}\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("default")
        load_parameter_file(str(path))

    assert len(record) == 4
    for index, warning in enumerate(record):
        assert f"rates.yaml[{index}]" in str(warning.message)
    assert "threshold" in str(record[2].message)
    assert "threshold" in str(record[3].message)
    assert "amount" in str(record[3].message)
