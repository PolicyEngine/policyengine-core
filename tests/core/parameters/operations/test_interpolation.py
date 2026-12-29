def test_parameter_interpolation():
    """Test that a parameter with two values can be interpolated."""
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "a": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": 2,
                },
                "metadata": {"interpolation": {"interval": "month"}},
            }
        }
    )

    from policyengine_core.parameters import interpolate_parameters

    interpolated = interpolate_parameters(root)

    # Interpolate halfway

    assert interpolated.a("2015-07-01") == 1.5


def test_parameter_interpolation_skips_a_null_value():
    """Check that interpolation skips the gaps around a null value without failing.

    A null value ends a parameter, so the gaps on either side of it are not
    interpolated, and interpolation does not fail.
    """
    from policyengine_core.parameters import ParameterNode, interpolate_parameters

    root = ParameterNode(
        data={
            "a": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": None,
                    "2017-01-01": 3,
                },
                "metadata": {"interpolation": {"interval": "month"}},
            }
        }
    )

    interpolated = interpolate_parameters(root)

    assert interpolated.a("2015-07-01") == 1
    assert interpolated.a("2016-07-01") is None
    assert interpolated.a("2017-07-01") == 3


def test_parameter_interpolation_fills_each_gap_only_to_the_next_value():
    """Check that each gap is interpolated only up to the next value.

    Each gap is interpolated from one value to the next, not to the last
    value, and a gap before a null value does not run into it.
    """
    from policyengine_core.parameters import ParameterNode, interpolate_parameters

    root = ParameterNode(
        data={
            "a": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": 2,
                    "2017-01-01": 4,
                },
                "metadata": {"interpolation": {"interval": "month"}},
            },
            "b": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": 2,
                    "2017-01-01": None,
                    "2018-01-01": 4,
                },
                "metadata": {"interpolation": {"interval": "month"}},
            },
        }
    )

    interpolated = interpolate_parameters(root)

    # Halfway through each year: 1 + (2 - 1) / 2 and 2 + (4 - 2) / 2.
    assert interpolated.a("2015-07-01") == 1.5
    assert interpolated.a("2016-07-01") == 3
    assert interpolated.b("2015-07-01") == 1.5
    assert interpolated.b("2016-07-01") == 2
    assert interpolated.b("2017-07-01") is None
    assert interpolated.b("2018-07-01") == 4
