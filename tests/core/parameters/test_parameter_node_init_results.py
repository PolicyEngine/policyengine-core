"""Results of ``ParameterNode.__init__``, from a directory and from data.

Each test reaches one path through ``__init__`` and records the node's
children, attributes and metadata, the files it reads or skips, and the
errors it raises.
"""

import re
import textwrap
from typing import Any

import pytest

from policyengine_core.errors import ParameterParsingError
from policyengine_core.parameters import Parameter, ParameterNode, ParameterScale


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")


def _parameter_directory(root):
    _write(root / "README.md", "# Benefits\nFirst line.\n\nSecond line.\n")
    _write(
        root / "index.yaml",
        """
        description: Benefit parameters.
        documentation: How benefits are paid.
        metadata:
          unit: currency-GBP
        """,
    )
    _write(root / "amount.yaml", "values:\n  2015-01-01: 550\n  2016-01-01: 600\n")
    _write(root / "short.yml", "2015-01-01: 1\n")
    _write(
        root / "scale.yaml",
        """
        brackets:
          - threshold:
              2015-01-01: 0
            rate:
              2015-01-01: 0.1
        """,
    )
    # Files and folders that are not loaded as children.
    _write(root / "reference.yaml", "values:\n  2015-01-01: 1\n")
    _write(root / "notes.txt", "not a parameter\n")
    _write(root / "__pycache__" / "cached.yaml", "values:\n  2015-01-01: 1\n")
    _write(root / ".checkpoints" / "copy.yaml", "values:\n  2015-01-01: 1\n")
    # A subdirectory becomes a node, read the same way.
    _write(root / "housing" / "index.yml", "description: Housing.\n")
    _write(root / "housing" / "rate.yaml", "values:\n  2015-01-01: 0.5\n")
    _write(root / "housing" / "empty" / "notes.txt", "nothing\n")


def test_a_directory_is_read_into_children_and_metadata(tmp_path):
    root = tmp_path / "benefits"
    _parameter_directory(root)

    node: Any = ParameterNode("benefits", directory_path=str(root))

    assert list(node.children) == ["amount", "housing", "scale", "short"]
    assert {name: type(child) for name, child in node.children.items()} == {
        "amount": Parameter,
        "housing": ParameterNode,
        "scale": ParameterScale,
        "short": Parameter,
    }
    assert node.amount.name == "benefits.amount"
    assert node.amount.file_path == str(root / "amount.yaml")
    assert node.amount("2016-06-01") == 600
    assert node.short("2016-06-01") == 1
    assert node.file_path == str(root)
    assert node.description == "Benefit parameters."
    assert node.documentation == "How benefits are paid."
    assert node.metadata == {
        "label": "Benefits",
        "description": "First line.\n\nSecond line.",
        "unit": "currency-GBP",
    }
    assert node.modified is False
    assert node.parent is None
    assert all(child.parent is node for child in node.children.values())

    housing = node.housing
    assert housing.name == "benefits.housing"
    assert housing.file_path == str(root / "housing")
    assert housing.description == "Housing."
    assert housing.documentation is None
    assert list(housing.children) == ["empty", "rate"]
    assert housing.rate("2016-01-01") == 0.5
    assert housing.empty.children == {}
    assert housing.empty.metadata == {}
    assert housing.empty.description is None


def test_a_top_directory_without_a_name_names_children_by_their_own_names(tmp_path):
    root = tmp_path / "parameters"
    _write(root / "rate.yaml", "values:\n  2015-01-01: 0.5\n")
    _write(root / "taxes" / "rate.yaml", "values:\n  2015-01-01: 0.2\n")

    node: Any = ParameterNode(directory_path=str(root))

    assert node.name == ""
    assert node.rate.name == "rate"
    assert node.taxes.name == "taxes"
    assert node.taxes.rate.name == "taxes.rate"


def test_a_readme_in_yaml_is_read_both_as_metadata_and_as_a_child(tmp_path):
    root = tmp_path / "node"
    _write(root / "README.yaml", "# Label\nvalues:\n  2015-01-01: 3\n")

    node: Any = ParameterNode("node", directory_path=str(root))

    assert node.metadata == {
        "label": "Label",
        "description": "values:\n  2015-01-01: 3",
    }
    assert list(node.children) == ["README"]
    assert node.README("2015-01-01") == 3


def test_an_empty_readme_raises(tmp_path):
    root = tmp_path / "node"
    _write(root / "README", "")

    with pytest.raises(IndexError):
        ParameterNode("node", directory_path=str(root))


def test_an_empty_index_leaves_the_description_unset(tmp_path):
    root = tmp_path / "node"
    _write(root / "index.yaml", "")
    _write(root / "rate.yaml", "values:\n  2015-01-01: 1\n")

    node: Any = ParameterNode("node", directory_path=str(root))

    assert node.description is None
    assert node.documentation is None
    assert node.metadata == {}
    assert list(node.children) == ["rate"]


def test_an_index_with_an_unknown_key_warns(tmp_path):
    root = tmp_path / "node"
    _write(root / "index.yaml", "description: Node.\nunknown: 1\n")

    with pytest.warns(UserWarning, match="unknown"):
        node: Any = ParameterNode("node", directory_path=str(root))

    assert node.description == "Node."


def test_a_child_file_that_is_not_a_parameter_raises(tmp_path):
    root = tmp_path / "node"
    _write(root / "broken.yaml", "values: [1, 2\n")

    with pytest.raises(ParameterParsingError, match="Invalid YAML"):
        ParameterNode("node", directory_path=str(root))


def test_data_is_read_into_children_and_metadata():
    data = {
        "description": "Taxes.",
        "documentation": "How taxes work.",
        "metadata": {"unit": "/1"},
        "reference": "ignored",
        "__pycache__": "ignored",
        "rate": {"values": {"2015-01-01": 0.2}},
        "short": {"2015-01-01": 3},
        "scale": {
            "brackets": [{"threshold": {"2015-01-01": 0}, "rate": {"2015-01-01": 0.1}}]
        },
        "income": {"description": "Income taxes.", "rate": {"2015-01-01": 0.4}},
        2020: {"values": {"2015-01-01": 7}},
    }

    node: Any = ParameterNode("taxes", data=data, file_path="taxes.yaml")

    assert list(node.children) == ["rate", "short", "scale", "income", "2020"]
    assert {name: type(child) for name, child in node.children.items()} == {
        "rate": Parameter,
        "short": Parameter,
        "scale": ParameterScale,
        "income": ParameterNode,
        "2020": Parameter,
    }
    assert node.children["2020"]("2015-01-01") == 7
    assert node.children["2020"].name == "taxes.2020"
    assert node.income.name == "taxes.income"
    assert node.income.description == "Income taxes."
    assert node.income.file_path == "taxes.yaml"
    assert node.income.rate.name == "taxes.income.rate"
    assert node.rate.file_path == "taxes.yaml"
    assert node.file_path == "taxes.yaml"
    assert node.description == "Taxes."
    assert node.documentation == "How taxes work."
    assert node.metadata == {"unit": "/1"}
    assert node.modified is False
    assert all(child.parent is node for child in node.children.values())


def test_data_children_named_like_node_attributes_are_not_attributes():
    node: Any = ParameterNode(
        "node",
        data={
            "parent": {"2015-01-01": 1},
            "children": {"2015-01-01": 2},
            "clone": {"2015-01-01": 3},
        },
    )

    assert list(node.children) == ["parent", "children", "clone"]
    assert node.parent is None
    assert isinstance(node.children, dict)
    assert callable(node.clone)
    assert node("2015-01-01")["parent"] == 1
    assert node("2015-01-01")["children"] == 2


def test_empty_data_makes_an_empty_node():
    node: Any = ParameterNode("node", data={})
    assert node.children == {}
    assert node.description is None
    assert node.documentation is None
    assert node.metadata == {}
    assert node.file_path is None


@pytest.mark.parametrize("data", [None, [1, 2], "text"])
def test_data_that_is_not_a_dictionary_raises(data):
    with pytest.raises(
        ParameterParsingError, match=re.escape("'node' must be of type object.")
    ):
        ParameterNode("node", data=data, file_path="node.yaml")


def test_data_with_an_unknown_key_for_a_restricted_node_warns():
    class RestrictedNode(ParameterNode):
        _allowed_keys = frozenset({"description", "rate"})

    with pytest.warns(UserWarning, match="other"):
        node: Any = RestrictedNode(
            "node",
            data={"rate": {"2015-01-01": 1}, "other": {"2015-01-01": 2}},
        )

    assert list(node.children) == ["rate", "other"]


# --- ParameterNode.get_child ---


def _tree_with_a_scale() -> Any:
    return ParameterNode(
        "",
        data={
            "tax": {
                "rate": {"2015-01-01": 1},
                "scale": {
                    "brackets": [
                        {"threshold": {"2015-01-01": 0}, "rate": {"2015-01-01": 0.1}},
                        {"threshold": {"2015-01-01": 10}, "rate": {"2015-01-01": 0.2}},
                    ]
                },
            }
        },
    )


@pytest.mark.parametrize(
    "path", ["tax", "tax.rate", "tax.scale", "tax.scale[1]", "tax.scale[1].rate"]
)
def test_get_child_finds_children_and_brackets(path):
    node = _tree_with_a_scale()
    assert node.get_child(path).name == path


@pytest.mark.parametrize(
    ("path", "failed_at", "cause"),
    [
        ("tax.missing", "missing", KeyError),
        ("tax.scale[5].rate", "scale", ValueError),
        ("tax.scale[x].rate", "scale", ValueError),
        ("tax.rate[0]", "rate", ValueError),
        ("tax.missing[0]", "missing", ValueError),
        ("tax.sc[ale[1]", "sc[ale[1]", ValueError),
    ],
)
def test_get_child_names_the_part_of_the_path_it_failed_at(path, failed_at, cause):
    with pytest.raises(ValueError, match="Could not find the parameter") as error:
        _tree_with_a_scale().get_child(path)
    assert str(error.value) == (
        f"Could not find the parameter {path} (failed at {failed_at})."
    )
    assert type(error.value.__cause__) is cause
    if cause is ValueError:
        assert str(error.value.__cause__) == (
            "Invalid bracket syntax (should be e.g. tax.brackets[3].rate"
        )


def test_get_child_refuses_a_missing_closing_bracket():
    with pytest.raises(ValueError, match="Missing closing bracket") as error:
        _tree_with_a_scale().get_child("tax.scale[1")
    assert (
        str(error.value) == "Missing closing bracket in parameter path 'tax.scale[1'."
    )
    assert error.value.__cause__ is None
