def test_parameter_interpolation():
    """
    Test that a parameter with two values can be interpolated.
    """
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
    """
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
