import pytest

from policyengine_core import parameters
from policyengine_core.errors import ParameterParsingError


def test_parameter_interpolation():
    """Test that a parameter with two values can be interpolated."""
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "a": {
                "description": "Parent",
                "b": {
                    "description": "b",
                    "values": {
                        "2010-01-01": 1,
                    },
                },
                "c": {
                    "d": {
                        "e": {
                            "values": {
                                "2010-01-01": 2,
                            }
                        },
                        "metadata": {
                            "some_existing_key": 1,
                            "example_field": "value_to_be_overwritten",
                        },
                    },
                },
                "metadata": {
                    "propagate_metadata_to_children": True,
                    "example_field": "example_value",
                },
            }
        }
    )

    from policyengine_core.parameters import propagate_parameter_metadata

    propagated = propagate_parameter_metadata(root)

    assert "example_field" in propagated.a.b.metadata, (
        "Metadata not passed down to direct child"
    )

    assert "example_field" in propagated.a.c.d.e.metadata, (
        "Metadata not passed down to descendent"
    )

    assert "some_existing_key" in propagated.a.c.d.metadata, (
        "Existing descendent metadata not preserved"
    )

    assert propagated.a.c.d.metadata["example_field"] != "value_to_be_overwritten", (
        "Existing descendent metadata field not overwritten"
    )


@pytest.mark.parametrize("excluded", [None, [], ["uprating"], ["uprating", "custom"]])
def test_selective_propagation(excluded):
    metadata = {
        "propagate_metadata_to_children": True,
        "unit": "currency-USD",
        "period": "year",
        "uprating": "index",
        "custom": 42,
        "label": "Limit",
    }
    if excluded is not None:
        metadata["propagate_metadata_exclude"] = excluded
    root = parameters.ParameterNode(
        data={
            "index": {"values": {"2024-01-01": 100, "2025-01-01": 110}},
            "limit": {
                "metadata": metadata,
                "group": {
                    "amount": {
                        "metadata": {"unit": "old", "custom": 7},
                        "values": {"2024-01-01": 2500},
                    }
                },
            },
        }
    )
    parameters.propagate_parameter_metadata(root)
    parameters.uprate_parameters(root)
    assert parameters.validate_parameter_metadata(root) is None
    assert root.children["limit"].metadata == metadata
    amount = parameters.get_parameter(root, "limit.group.amount")
    for child in (parameters.get_parameter(root, "limit.group"), amount):
        assert child.metadata["unit"] == "currency-USD"
        assert child.metadata["period"] == "year"
        assert "label" not in child.metadata
        assert "propagate_metadata_exclude" not in child.metadata
        assert ("uprating" in child.metadata) == (not excluded)
    assert amount.metadata["custom"] == (7 if "custom" in (excluded or []) else 42)
    history: list[tuple[str, float]] = [("2024-01-01", 2500)]
    if not excluded:
        history.insert(0, ("2025-01-01", 2750.0))
    assert [(v.instant_str, v.value) for v in amount.values_list] == history


@pytest.mark.parametrize("invalid", ["uprating", "null", "{}", "[unit, 1]", "[' ']"])
@pytest.mark.parametrize("filename", ["index.yaml", "limit.yaml"])
def test_invalid_exclusions_name_file(tmp_path, invalid, filename):
    path = tmp_path / filename
    path.write_text(f"metadata:\n  propagate_metadata_exclude: {invalid}\n")
    with pytest.raises(
        ParameterParsingError, match=r"propagate_metadata_exclude.*list"
    ) as error:
        parameters.load_parameter_file(str(tmp_path))
    assert str(path) in str(error.value)


@pytest.mark.parametrize(
    ("options", "child", "field"),
    [
        ({}, {}, "unit"),
        ({}, {"unit": "USD", "period": "month"}, "period"),
        (
            {"propagate_metadata_to_children": True},
            {"unit": "USD", "period": "year"},
            "custom",
        ),
        ({"propagate_metadata_to_children": False}, {}, None),
        ({}, {"unit": "USD", "period": "year"}, None),
        ({"propagate_metadata_exclude": ["unit", "period"]}, {}, None),
    ],
)
def test_strict_metadata_validation(options, child, field):
    root = parameters.ParameterNode(
        data={
            "limit": {
                "metadata": {"unit": "USD", "period": "year", "custom": 42, **options},
                "group": {"amount": {"metadata": child, "values": {"2024-01-01": 1}}},
            }
        }
    )
    if field:
        with pytest.raises(
            ParameterParsingError,
            match=rf"limit.*{field}.*limit\.group\.amount.*propagate_metadata_to_children",
        ):
            parameters.validate_parameter_metadata(root)
    else:
        assert parameters.validate_parameter_metadata(root) is None
