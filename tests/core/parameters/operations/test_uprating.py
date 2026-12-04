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


@pytest.mark.parametrize(
    "interval, start, end, next_instant, end_value, projected",
    [
        pytest.param(
            "year", "2020-01-01", "2022-01-01", "2023-01-01", 4, 8, id="two-years"
        ),
        pytest.param(
            "year", "2020-01-01", "2022-01-01", "2023-01-01", 9, 27, id="ninefold"
        ),
        pytest.param(
            "month", "2020-11-01", "2021-01-01", "2021-02-01", 9, 27, id="two-months"
        ),
        pytest.param(
            "day", "2020-02-28", "2020-03-01", "2020-03-02", 9, 27, id="two-days"
        ),
    ],
)
def test_self_uprating_compounds_growth_per_interval(
    interval, start, end, next_instant, end_value, projected
):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {start: 1, end: end_value},
                "metadata": {
                    "uprating": {
                        "parameter": "self",
                        "interval": interval,
                        "from": start,
                        "to": end,
                    },
                },
            },
        }
    )

    assert uprate_parameters(root).amount(next_instant) == projected


@pytest.mark.parametrize(
    "interval, start, end, options, expected",
    [
        pytest.param(
            "year",
            "1999-01-01",
            "2000-01-01",
            {"number": 1},
            {"2001-01-01": 4},
            id="one-year",
        ),
        pytest.param(
            "month",
            "2021-02-28",
            "2021-03-31",
            {"number": 1},
            {"2021-04-30": 4},
            id="one-month",
        ),
        pytest.param(
            "day",
            "2020-12-31",
            "2021-01-01",
            {"number": 1},
            {"2021-01-02": 4},
            id="one-day",
        ),
        pytest.param("year", "1999-01-01", "2000-01-01", {"number": 0}, {}, id="zero"),
        pytest.param(
            "year",
            "1999-01-01",
            "2000-01-01",
            {},
            {f"{2000 + i}-01-01": 2 ** (i + 1) for i in range(1, 11)},
            id="default-ten",
        ),
    ],
)
def test_self_uprating_counts_future_values(interval, start, end, options, expected):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {start: 1, end: 2},
                "metadata": {
                    "uprating": {"parameter": "self", "interval": interval, **options},
                },
            },
        }
    )

    amount = uprate_parameters(root).amount
    assert {entry.instant_str: entry.value for entry in amount.values_list} == {
        start: 1,
        end: 2,
        **expected,
    }


@pytest.mark.parametrize("number", [True, False])
def test_self_uprating_rejects_boolean_counts(number):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2020-01-01": 1, "2021-01-01": 2},
                "metadata": {"uprating": {"parameter": "self", "number": number}},
            },
        }
    )

    with pytest.raises(ValueError, match="number must be a non-negative integer"):
        uprate_parameters(root)


@pytest.mark.parametrize(
    "interval, start, end, end_value, error",
    [
        ("year", "2020-01-01", "2022-02-01", 4, "whole year intervals"),
        ("month", "2020-11-01", "2021-01-02", 4, "whole month intervals"),
        ("day", "2020-01-01", "2020-01-01", 4, "to must be after from"),
        ("day", "2020-01-03", "2020-01-01", 4, "to must be after from"),
        ("year", "2020-01-01", "2022-01-01", -4, "negative growth factor"),
    ],
    ids=["partial-year", "partial-month", "same-date", "reversed", "negative-factor"],
)
def test_self_uprating_rejects_invalid_growth_spans(
    interval, start, end, end_value, error
):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {start: 1, end: end_value},
                "metadata": {
                    "uprating": {
                        "parameter": "self",
                        "interval": interval,
                        "from": start,
                        "to": end,
                    },
                },
            },
        }
    )

    with pytest.raises(ValueError, match=error):
        uprate_parameters(root)


MONTHLY_SELF_CADENCE = {
    "interval": "month",
    "start": "2022-01-01",
    "end": "2022-02-01",
    "enactment": "2022-03-01",
    "effective": "2022-03-01",
}


@pytest.mark.parametrize(
    "values, options, expected",
    [
        pytest.param(
            {"2021-02-28": 1, "2021-03-31": 2},
            {"interval": "month", "from": "2021-02-28", "number": 1},
            {"2021-04-30": 4},
            id="explicit-month-end",
        ),
        pytest.param(
            {"2019-02-28": 1, "2020-02-29": 2},
            {"from": "2019-02-28", "number": 1},
            {"2021-02-28": 4},
            id="explicit-leap-day",
        ),
        pytest.param(
            {"2020-01-01": 2, "2021-01-01": 0},
            {"number": 1},
            {"2022-01-01": 0},
            id="zero-ending-value",
        ),
        pytest.param(
            {"2020-01-01": -1, "2022-01-01": -4, "2024-01-01": -5},
            {"from": "2020-01-01", "to": "2022-01-01", "number": 2},
            {"2025-01-01": -10, "2026-01-01": -20},
            id="historical-end-with-negative-values",
        ),
        pytest.param(
            {"2020-01-01": 16, "2022-01-01": 4},
            {
                "from": "2020-01-01",
                "number": 2,
                "rounding": {"type": "downwards", "interval": 2},
            },
            {"2023-01-01": 2, "2024-01-01": 0},
            id="decline-with-rounding",
        ),
        pytest.param(
            {"2021-01-01": 1, "2022-01-01": 2},
            {"number": 1, "at_defined_interval": MONTHLY_SELF_CADENCE},
            {"2022-03-01": 2},
            id="cadence-count",
        ),
        pytest.param(
            {"2021-01-01": 1, "2022-01-01": 2},
            {"number": 0, "at_defined_interval": MONTHLY_SELF_CADENCE},
            {},
            id="zero-cadence-count",
        ),
        pytest.param(
            {"2021-12-31": 1, "2022-01-01": 2},
            {
                "interval": "day",
                "number": 2,
                "at_defined_interval": {
                    "interval": "day",
                    "start": "2022-01-01",
                    "end": "2022-01-02",
                    "enactment": "2022-01-03",
                    "effective": "2022-01-03",
                },
            },
            {"2022-01-03": 4, "2022-01-04": 8},
            id="daily-cadence",
        ),
        pytest.param(
            {"2021-01-01": 2, "2022-01-01": 0},
            {
                "number": 2,
                "at_defined_interval": {
                    "interval": "year",
                    "start": "2022-01-01",
                    "end": "2023-01-01",
                    "enactment": "2023-02-01",
                    "effective": "2023-02-01",
                },
            },
            {"2023-02-01": 0, "2024-02-01": 0},
            id="zero-ending-value-with-cadence",
        ),
        pytest.param(
            {"2020-01-01": 1e-100, "2021-01-01": 1e100},
            {"number": 1},
            {"2022-01-01": pytest.approx(1e300)},
            id="large-scale-change",
        ),
        pytest.param(
            {"2020-01-01": 1e-200, "2030-01-01": 1e200},
            {"from": "2020-01-01", "number": 1},
            {"2031-01-01": pytest.approx(1e240, rel=1e-12, abs=0)},
            id="overflow-before-root",
        ),
        pytest.param(
            {"2020-01-01": 1e200, "2030-01-01": 1e-200},
            {"from": "2020-01-01", "number": 1},
            {"2031-01-01": pytest.approx(1e-240, rel=1e-12, abs=0)},
            id="underflow-before-root",
        ),
        pytest.param(
            {"2020-01-01": 1, "2023-01-01": -8},
            {"from": "2020-01-01", "number": 1},
            {"2024-01-01": 16},
            id="odd-span-sign-change",
        ),
        pytest.param(
            {"2020-01-01": 1, "2021-01-01": -2},
            {"number": 2},
            {"2022-01-01": 4, "2023-01-01": -8},
            id="single-interval-sign-change",
        ),
        pytest.param(
            {"2020-01-01": 1, "2023-01-01": 1000},
            {
                "from": "2020-01-01",
                "number": 1,
                "rounding": {"type": "downwards", "interval": 1},
            },
            {"2024-01-01": 9999},
            id="downward-rounding-at-float-boundary",
        ),
        pytest.param(
            {"2020-01-01": 1, "2021-01-01": 2},
            {"start_instant": "2023-06-01", "number": 2},
            {"2024-01-01": 4, "2025-01-01": 8},
            id="later-start",
        ),
    ],
)
def test_self_uprating_projection_values(values, options, expected):
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": values,
                "metadata": {"uprating": {"parameter": "self", **options}},
            },
        }
    )

    result = uprate_parameters(root).amount
    actual = {entry.instant_str: entry.value for entry in result.values_list}
    assert len(result.values_list) == len(values) + len(expected)
    assert actual == {**values, **expected}


def test_self_uprating_rejects_cadence_window_before_last_value():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2020-01-01": 1, "2021-01-01": 2, "2022-01-01": 4},
                "metadata": {
                    "uprating": {
                        "parameter": "self",
                        "number": 1,
                        "at_defined_interval": {
                            "start": "2021-01-01",
                            "end": "2022-01-01",
                            "enactment": "2022-02-01",
                        },
                    },
                },
            },
        }
    )

    with pytest.raises(ValueError, match="uprater missing values at date 2021-01-01"):
        uprate_parameters(root)


def test_self_uprating_rejects_zero_starting_value():
    from policyengine_core.parameters import ParameterNode, uprate_parameters

    root = ParameterNode(
        data={
            "amount": {
                "values": {"2020-01-01": 0, "2021-01-01": 2},
                "metadata": {"uprating": {"parameter": "self", "number": 1}},
            },
        }
    )

    with pytest.raises(
        ValueError, match="amount: starting value at 2020-01-01 is zero"
    ):
        uprate_parameters(root)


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
