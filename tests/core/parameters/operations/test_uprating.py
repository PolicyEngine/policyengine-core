import pytest


def test_parameter_uprating_processes_dependencies_before_dependents():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "target": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "middle"},
            },
            "middle": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "base"},
            },
            "base": {
                "values": {"2025-01-01": 100, "2026-01-01": 110},
            },
        }
    )

    uprated = uprate_parameters(root)

    assert uprated.middle("2026-01-01") == pytest.approx(110)
    assert uprated.target("2026-01-01") == pytest.approx(110)


def test_parameter_uprating_processes_cloned_subtrees_with_duplicate_names():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "target": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "middle"},
            },
            "middle": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "base"},
            },
            "base": {
                "values": {"2025-01-01": 100, "2026-01-01": 110},
            },
        }
    )
    root.add_child("baseline", root.clone())

    uprated = uprate_parameters(root)

    assert uprated.middle("2026-01-01") == pytest.approx(110)
    assert uprated.target("2026-01-01") == pytest.approx(110)
    assert uprated.baseline.middle("2026-01-01") == pytest.approx(110)
    assert uprated.baseline.target("2026-01-01") == pytest.approx(110)


def test_parameter_uprating_uses_cloned_subtree_upraters():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "target": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "middle"},
            },
            "middle": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "base"},
            },
            "base": {
                "values": {"2025-01-01": 100, "2026-01-01": 110},
            },
        }
    )
    root.add_child("baseline", root.clone())
    root.base.update(start="2026-01-01", value=120)

    uprated = uprate_parameters(root)

    assert uprated.middle("2026-01-01") == pytest.approx(120)
    assert uprated.target("2026-01-01") == pytest.approx(120)
    assert uprated.baseline.middle("2026-01-01") == pytest.approx(110)
    assert uprated.baseline.target("2026-01-01") == pytest.approx(110)


def test_parameter_uprating_uses_reattached_cloned_subtree_upraters():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "gov": {
                "target": {
                    "values": {"2025-01-01": 100},
                    "metadata": {"uprating": "gov.middle"},
                },
                "middle": {
                    "values": {"2025-01-01": 100},
                    "metadata": {"uprating": "gov.base"},
                },
                "base": {
                    "values": {"2025-01-01": 100, "2026-01-01": 110},
                },
            },
        }
    )
    root.add_child("baseline", root.gov.clone())
    root.gov.base.update(start="2026-01-01", value=120)

    uprated = uprate_parameters(root)

    assert uprated.gov.middle("2026-01-01") == pytest.approx(120)
    assert uprated.gov.target("2026-01-01") == pytest.approx(120)
    assert uprated.baseline.middle("2026-01-01") == pytest.approx(110)
    assert uprated.baseline.target("2026-01-01") == pytest.approx(110)


def test_parameter_uprating_keeps_external_upraters_root_scoped_in_clones():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "external": {
                "uprater": {
                    "values": {"2025-01-01": 100, "2026-01-01": 120},
                },
            },
            "gov": {
                "target": {
                    "values": {"2025-01-01": 100},
                    "metadata": {"uprating": "external.uprater"},
                },
                "external": {
                    "uprater": {
                        "values": {"2025-01-01": 100, "2026-01-01": 110},
                    },
                },
            },
        }
    )
    root.add_child("baseline", root.gov.clone())

    uprated = uprate_parameters(root)

    assert uprated.gov.target("2026-01-01") == pytest.approx(120)
    assert uprated.baseline.target("2026-01-01") == pytest.approx(120)


def test_parameter_uprating_handles_nodes_with_brackets_child_name():
    from policyengine_core.parameters import (
        ParameterNode,
        ParameterScale,
        uprate_parameters,
    )

    root = ParameterNode(
        data={
            "container": {
                "uprater": {
                    "values": {"2025-01-01": 100, "2026-01-01": 110},
                },
            },
        }
    )
    root.container.add_child(
        "brackets",
        ParameterScale(
            "container.brackets",
            data={
                "brackets": [
                    {
                        "threshold": {"values": {"2025-01-01": 0}},
                        "amount": {
                            "values": {"2025-01-01": 100},
                            "metadata": {"uprating": "container.uprater"},
                        },
                    },
                ],
            },
            file_path=None,
        ),
    )

    uprated = uprate_parameters(root)

    assert uprated.container.brackets.brackets[0].amount("2026-01-01") == pytest.approx(
        110
    )


def test_scale_bracket_uprating_processes_dependencies_before_dependents():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "scale": {
                "metadata": {
                    "uprating": "middle",
                    "uprate_thresholds": True,
                },
                "brackets": [
                    {
                        "threshold": {"values": {"2025-01-01": 100}},
                        "rate": {"values": {"2025-01-01": 0.1}},
                    },
                ],
            },
            "middle": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "base"},
            },
            "base": {
                "values": {"2025-01-01": 100, "2026-01-01": 110},
            },
        }
    )

    uprated = uprate_parameters(root)

    assert uprated.middle("2026-01-01") == pytest.approx(110)
    assert uprated.scale.brackets[0].threshold("2026-01-01") == pytest.approx(110)


def test_parameter_uprating_rejects_cyclic_dependencies():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "a": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "b"},
            },
            "b": {
                "values": {"2025-01-01": 100},
                "metadata": {"uprating": "a"},
            },
        }
    )

    with pytest.raises(ValueError, match="Cyclic uprating dependency"):
        uprate_parameters(root)


def test_parameter_node_loads_directory_children_deterministically(
    tmp_path,
    monkeypatch,
):
    from policyengine_core.parameters import ParameterNode

    for child_name in ("zeta.yaml", "alpha.yaml"):
        (tmp_path / child_name).write_text(
            "values:\n  2025-01-01:\n    value: 1\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(
        "os.listdir",
        lambda directory_path: ["zeta.yaml", "alpha.yaml"],
    )

    root = ParameterNode(directory_path=str(tmp_path))

    assert list(root.children) == ["alpha", "zeta"]


def test_parameter_uprating():
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": 2,
                },
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-01-01": 1,
                    "2017-01-01": 2,
                    "2018-01-01": 3,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    interpolated = uprate_parameters(root)

    # Interpolate halfway

    assert interpolated.to_be_uprated("2018-01-01") == 2 * 3


def test_parameter_uprating_with_rounding():
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": 2,
                },
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "rounding": {
                            "interval": 1,
                            "type": "upwards",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-01-01": 1,
                    "2017-01-01": 1,
                    "2018-01-01": 1.75,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    interpolated = uprate_parameters(root)

    # Interpolate halfway

    assert interpolated.to_be_uprated("2018-01-01") == 4


@pytest.mark.parametrize(
    "data",
    [
        {
            "parameter": {
                "values": {"2025-01-01": 1},
                "metadata": {
                    "uprating": "uprater",
                    "rounding": {"interval": 1, "type": "upwards"},
                },
            },
        },
        {
            "scale": {
                "metadata": {
                    "uprating": "uprater",
                    "rounding": {"interval": 1, "type": "upwards"},
                },
                "brackets": [
                    {
                        "threshold": {"2025-01-01": 0},
                        "rate": {"2025-01-01": 0.1},
                    },
                ],
            },
        },
        {
            "scale": {
                "brackets": [
                    {
                        "threshold": {"2025-01-01": 0},
                        "rate": {"2025-01-01": 0.1},
                        "metadata": {
                            "uprating": "uprater",
                            "rounding": {
                                "interval": 1,
                                "type": "upwards",
                            },
                        },
                    },
                ],
            },
        },
    ],
)
def test_parameter_uprating_rejects_rounding_beside_uprating(data):
    from policyengine_core.errors import ParameterParsingError
    from policyengine_core.parameters import ParameterNode

    with pytest.raises(
        ParameterParsingError,
        match="`rounding` must be nested inside `uprating`",
    ):
        ParameterNode(data=data)


def test_parameter_uprating_with_self():
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2016-01-01": 2,
                },
                "metadata": {
                    "uprating": {
                        "parameter": "self",
                    },
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    # Interpolate halfway

    assert uprated.to_be_uprated("2018-01-01") == 8


def test_parameter_uprating_with_cadence():
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 2,
                    "2015-12-01": 1,
                    "2016-10-01": 4,
                    "2016-12-01": 1,
                    "2017-10-01": 6,
                    "2017-12-01": 1,
                    "2018-10-01": 3,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    # Interpolate halfway

    assert uprated.to_be_uprated("2018-04-01") == 6
    assert uprated.to_be_uprated("2019-04-01") == 3


def test_parameter_uprating_two_year_cadence():
    """
    Test that cadence-based uprating can handle two-year
    cadence, assessed every year
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2003-04-01",
                            "start": "2000-10-01",
                            "end": "2002-10-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2015-12-01": 1,
                    "2016-10-01": 2,
                    "2016-12-01": 1,
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    assert uprated.to_be_uprated("2018-04-01") == 16
    assert uprated.to_be_uprated("2019-04-01") == 64
    assert uprated.to_be_uprated("2020-04-01") == 256
    assert uprated.to_be_uprated("2021-04-01") == 1024


def test_parameter_uprating_two_year_offset():
    """
    Test that cadence-based uprating can handle a
    cadence, assessed every year, with a two-year offset
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2003-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2015-12-01": 1,
                    "2016-10-01": 2,
                    "2016-12-01": 1,
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    assert uprated.to_be_uprated("2018-04-01") == 8
    assert uprated.to_be_uprated("2019-04-01") == 16
    assert uprated.to_be_uprated("2020-04-01") == 32
    assert uprated.to_be_uprated("2021-04-01") == 64


def test_parameter_uprating_cadence_custom_effective():
    """
    Test custom effective date for uprating
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                            "effective": "2020-04-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2015-12-01": 1,
                    "2016-10-01": 2,
                    "2016-12-01": 1,
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    assert uprated.to_be_uprated("2018-04-01") == 4
    assert uprated.to_be_uprated("2019-04-01") == 4
    assert uprated.to_be_uprated("2020-04-01") == 8
    assert uprated.to_be_uprated("2021-04-01") == 16


def test_parameter_uprating_cadence_custom_interval():
    """
    Test custom uprating interval
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                            "interval": "month",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2016-10-01": 2,
                    "2017-10-01": 4,
                    "2018-10-01": 8,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    assert uprated.to_be_uprated("2017-05-01") == 8
    assert uprated.to_be_uprated("2017-06-01") == 16
    assert uprated.to_be_uprated("2017-07-01") == 32
    assert uprated.to_be_uprated("2017-08-01") == 64
    assert uprated.to_be_uprated("2017-09-01") == 128
    assert uprated.to_be_uprated("2017-10-01") == 256
    assert uprated.to_be_uprated("2017-11-01") == 512
    assert uprated.to_be_uprated("2017-12-01") == 1024
    assert uprated.to_be_uprated("2018-01-01") == 2048


def test_parameter_uprating_custom_cadence_tight():
    """
    Test custom monthly uprating when applied within a
    tighter timeframe
    """
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {
                    "2015-01-01": 1,
                    "2015-02-01": 2,
                },
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2000-03-01",
                            "start": "2000-01-01",
                            "end": "2000-02-01",
                            "interval": "month",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2014-01-01": 1,
                    "2015-01-01": 1,
                    "2015-02-01": 2,
                    "2015-03-01": 4,
                    "2015-04-01": 8,
                    "2015-05-01": 16,
                    "2015-06-01": 32,
                    "2015-07-01": 64,
                    "2015-08-01": 128,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    assert uprated.to_be_uprated("2015-01-01") == 1
    assert uprated.to_be_uprated("2015-04-01") == 8
    assert uprated.to_be_uprated("2015-07-01") == 64
    assert uprated.to_be_uprated("2016-04-01") == 256


def test_parameter_uprating_cadence_custom_effective_malformed():
    """
    Test that malformed custom effective date for uprating raises error
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                            "effective": "dworkin",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2015-12-01": 1,
                    "2016-10-01": 2,
                    "2016-12-01": 1,
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    with pytest.raises(SyntaxError):
        uprated = uprate_parameters(root)


def test_parameter_uprating_cadence_date_malformed():
    """
    Test that malformed cadence start/end date for uprating raises error
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10",
                            "end": "2001-10-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2015-12-01": 1,
                    "2016-10-01": 2,
                    "2016-12-01": 1,
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    with pytest.raises(SyntaxError):
        uprated = uprate_parameters(root)


def test_parameter_uprating_cadence_interval_malformed():
    """
    Test that malformed uprating cadence interval raises error
    """

    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                            "interval": "dworkin",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 1,
                    "2015-12-01": 1,
                    "2016-10-01": 2,
                    "2016-12-01": 1,
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    with pytest.raises(SyntaxError):
        uprated = uprate_parameters(root)


def test_parameter_uprating_missing_data():
    """
    Test that, if missing a cadence start value,
    an error is properly raised; this test should raise
    a SyntaxError, as the value at uprating start (2016-10-01)
    is not present within the uprater
    """
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                            "end": "2001-10-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2017-10-01": 4,
                    "2017-12-01": 1,
                    "2018-10-01": 8,
                    "2019-10-01": 16,
                    "2020-10-01": 32,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    with pytest.raises(ValueError):
        uprated = uprate_parameters(root)


def test_parameter_uprating_with_cadence_malformed_syntax():
    """
    Ensure that uprating properly fails if cadence options are malformed
    """
    from policyengine_core.parameters import ParameterNode

    # Create the parameter

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter",
                "values": {"2015-04-01": 1, "2016-04-01": 2, "2017-04-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "enactment": "2002-04-01",
                            "start": "2000-10-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2015-10-01": 2,
                    "2015-12-01": 1,
                    "2016-10-01": 4,
                    "2016-12-01": 1,
                    "2017-10-01": 6,
                    "2017-12-01": 1,
                    "2018-10-01": 3,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    with pytest.raises(SyntaxError):
        uprated = uprate_parameters(root)


def test_parameter_uprating_cadence_minimal_data():
    """
    Test that cadence-based uprating works when:
    1. There are only two uprating values
    2. There is only one value given against which to uprate
    """
    from policyengine_core.parameters import ParameterNode

    root = ParameterNode(
        data={
            "to_be_uprated": {
                "description": "Example parameter based off UK CPI uprating",
                "values": {"2023-01-01": 1},
                "metadata": {
                    "uprating": {
                        "parameter": "uprater",
                        "at_defined_interval": {
                            "start": "2000-09-01",
                            "end": "2001-09-01",
                            "enactment": "2002-04-01",
                        },
                    },
                },
            },
            "uprater": {
                "description": "Uprater",
                "values": {
                    "2021-09-01": 112.4,
                    "2022-09-01": 123.8,
                },
            },
        }
    )

    from policyengine_core.parameters import uprate_parameters

    uprated = uprate_parameters(root)

    assert round(uprated.to_be_uprated("2023-04-01"), 3) == 1.101


@pytest.mark.parametrize(
    "year, later_observation",
    [("2004", None), ("2004", "2005-03-01"), ("2096", "2104-02-28")],
)
def test_cadence_uses_latest_leap_day(year, later_observation):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    index = {f"{year}-01-01": 100, f"{year}-02-29": 102}
    if later_observation:
        index[later_observation] = 103
    root = ParameterNode(
        data={
            "amount": {
                "values": {f"{year}-02-29": 1},
                "metadata": {
                    "uprating": {
                        "parameter": "index",
                        "at_defined_interval": {
                            "start": f"{year}-01-01",
                            "end": f"{year}-02-29",
                            "enactment": f"{year}-03-01",
                        },
                    },
                },
            },
            "index": {"values": index},
        }
    )

    amount = uprate_parameters(root).amount

    assert [(entry.instant_str, entry.value) for entry in amount.values_list] == [
        (f"{year}-03-01", 1.02),
        (f"{year}-02-29", 1),
    ]


@pytest.mark.parametrize(
    "start, enactment, earlier_index",
    [
        pytest.param(
            "2004-01-31", "2004-03-01", {"2004-01-31": 100}, id="january-31-start"
        ),
        pytest.param(
            "2004-01-01",
            "2004-03-31",
            {"2004-01-01": 100, "2004-02-27": 101},
            id="march-31-enactment",
        ),
    ],
)
def test_leap_day_cadence_uses_month_end_dates(start, enactment, earlier_index):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2004-02-29": 1},
                "metadata": {
                    "uprating": {
                        "parameter": "index",
                        "at_defined_interval": {
                            "start": start,
                            "end": "2004-02-29",
                            "enactment": enactment,
                        },
                    },
                },
            },
            "index": {
                "values": {**earlier_index, "2004-02-29": 102, "2005-03-01": 103}
            },
        }
    )

    assert uprate_parameters(root).amount(enactment) == 1.02


@pytest.mark.parametrize(
    "amount, rounding_type, expected",
    [
        pytest.param(0.29, "downwards", 0.29, id="aligned-downwards"),
        pytest.param(0.7, "downwards", 0.7, id="downwards-bound"),
        pytest.param(0.030000000000000002, "upwards", 0.04, id="upwards-bound"),
        pytest.param(0.695, "nearest", 0.7, id="nearest-product"),
        pytest.param(0.125, "nearest", 0.12, id="half-to-even"),
    ],
)
def test_flat_index_cadence_rounds_to_exact_cents(amount, rounding_type, expected):
    from numpy import float64

    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2026-07-01": amount},
                "metadata": {
                    "uprating": {
                        "parameter": "index",
                        "rounding": {"interval": 0.01, "type": rounding_type},
                        "at_defined_interval": {
                            "start": "2026-05-01",
                            "end": "2027-05-01",
                            "enactment": "2027-07-01",
                        },
                    },
                },
            },
            "index": {"values": {"2026-05-01": 100, "2027-05-01": 100}},
        }
    )

    projected = uprate_parameters(root).amount("2027-07-01")
    assert projected == expected
    assert type(projected) is (float if rounding_type == "nearest" else float64)


@pytest.mark.parametrize(
    "amount, index_end, rounding_type, expected",
    [
        pytest.param(0.07, 300, "upwards", 0.21, id="upwards-exact-cent"),
        pytest.param(0.07, 150, "nearest", 0.10, id="nearest-half-to-even"),
        pytest.param(-0.07, 300, "downwards", -0.21, id="downwards-negative-cent"),
        pytest.param(0.29, 300, "downwards", 0.87, id="downwards-exact-cent"),
    ],
)
def test_cadence_rounds_exact_index_projection(
    amount, index_end, rounding_type, expected
):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2026-07-01": amount},
                "metadata": {
                    "uprating": {
                        "parameter": "index",
                        "rounding": {"interval": 0.01, "type": rounding_type},
                        "at_defined_interval": {
                            "start": "2026-05-01",
                            "end": "2027-05-01",
                            "enactment": "2027-07-01",
                        },
                    },
                },
            },
            "index": {"values": {"2026-05-01": 100, "2027-05-01": index_end}},
        }
    )

    assert uprate_parameters(root).amount("2027-07-01") == expected


@pytest.mark.parametrize(
    "rounding",
    [
        pytest.param(50, id="bare-int"),
        pytest.param(50.0, id="bare-float"),
        pytest.param({"interval": 50, "type": "nearest"}, id="mapped-int"),
    ],
)
def test_chained_rounding_interval_forms(rounding):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2026-01-01": 50},
                "metadata": {
                    "uprating": {"parameter": "index", "rounding": rounding},
                },
            },
            "index": {"values": {"2026-01-01": 2, "2027-01-01": 5}},
        }
    )

    if isinstance(rounding, int):
        with pytest.raises(UnboundLocalError, match="rounding.*float or a mapping"):
            uprate_parameters(root)
    else:
        assert uprate_parameters(root).amount("2027-01-01") == 100
