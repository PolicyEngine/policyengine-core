from typing import Any

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterNode,
    get_parameter,
    uprate_parameters,
)
from policyengine_core.periods import Instant


def _amount_tree(
    values: dict, uprating: dict | str, index: dict | None = None
) -> ParameterNode:
    data: dict = {"amount": {"values": values, "metadata": {"uprating": uprating}}}
    if index:
        data["index"] = {"values": index}
    return ParameterNode(data=data)


def _history(
    root: ParameterNode, name: str = "amount"
) -> list[tuple[str, float | None]]:
    return [(v.instant_str, v.value) for v in get_parameter(root, name).values_list]


def test_start_instant_keeps_recorded_dates_and_only_adds_new_values() -> None:
    root = _amount_tree(
        {"2024-01-01": 100, "2025-01-01": 125},
        {"parameter": "index", "start_instant": "2024-01-01"},
        {"2024-01-01": 2, "2025-01-01": 4, "2026-01-01": 3},
    )
    expected = [("2026-01-01", 150), ("2025-01-01", 125), ("2024-01-01", 100)]
    assert _history(uprate_parameters(root)) == expected
    clone = root.clone()
    assert _history(uprate_parameters(clone)) == expected
    get_parameter(clone, "index").update(start=Instant((2027, 1, 1)), value=5)
    assert _history(uprate_parameters(clone)) == [("2027-01-01", 250), *expected]


def test_index_extension_keeps_the_original_rounding_anchor() -> None:
    root = _amount_tree(
        {"2024-01-01": 10},
        {"parameter": "index", "rounding": 1.0},
        {"2024-01-01": 100, "2025-01-01": 104},
    )
    clone = uprate_parameters(root).clone()
    get_parameter(clone, "index").update(start=Instant((2026, 1, 1)), value=108)
    assert _history(uprate_parameters(clone))[0] == ("2026-01-01", 11)


@pytest.mark.parametrize("options", [{}, {"start_instant": "2024-01-01"}])
def test_chained_projection_stops_at_removal(options: dict) -> None:
    root = _amount_tree(
        {"2024-01-01": 10, "2026-01-01": None},
        {"parameter": "index", **options},
        {"2024-01-01": 1, "2025-01-01": 2, "2026-01-01": 3, "2027-01-01": 4},
    )
    assert _history(uprate_parameters(root)) == [
        ("2026-01-01", None),
        ("2025-01-01", 20),
        ("2024-01-01", 10),
    ]


def test_chained_projection_skips_null_index() -> None:
    root = _amount_tree(
        {"2024-01-01": 10},
        "index",
        {"2024-01-01": 1, "2025-01-01": None, "2026-01-01": 2},
    )
    assert _history(uprate_parameters(root)) == [("2026-01-01", 20), ("2024-01-01", 10)]


def test_chained_projection_reads_the_first_of_two_index_values_on_one_date() -> None:
    root = _amount_tree({"2024-01-01": 10}, "index", {"2024-01-01": 1, "2025-01-01": 3})
    index = get_parameter(root, "index")
    index.values_list.insert(
        1, ParameterAtInstant("index", "2025-01-01", data={"value": 7})
    )
    assert index("2025-06-01") == 3
    uprate_parameters(root)
    assert get_parameter(root, "amount")("2025-06-01") == 30


def test_zero_index_projects_zero_amounts() -> None:
    index = {"2024-01-01": 0, "2025-01-01": 1}
    root = _amount_tree({"2024-01-01": 0}, "index", index)
    assert _history(uprate_parameters(root))[0] == ("2025-01-01", 0)


def test_zero_index_rejects_nonzero_amounts() -> None:
    index = {"2024-01-01": 0, "2025-01-01": 1}
    with pytest.raises(ValueError, match="the index index is 0 in 2024"):
        uprate_parameters(_amount_tree({"2024-01-01": 1}, "index", index))


@pytest.mark.parametrize(
    "options", ["index", {"parameter": "index", "base": {"period": 2024}}, "self"]
)
def test_uprating_refreshes_cached_amounts(options: dict | str) -> None:
    root = _amount_tree(
        {"2023-01-01": 1, "2024-01-01": 2}, options, {"2024-01-01": 1, "2025-01-01": 2}
    )
    date = Instant((2025, 1, 1))
    assert root(date).amount == 2
    uprate_parameters(root)
    assert root(date).amount == 4


def test_self_compounds_the_annual_rate_and_counts_future_values() -> None:
    root = _amount_tree(
        {"2020-01-01": 1, "2022-01-01": 4},
        {"parameter": "self", "from": "2020-01-01", "number": 2},
    )
    assert _history(uprate_parameters(root)) == [
        ("2024-01-01", 16),
        ("2023-01-01", 8),
        ("2022-01-01", 4),
        ("2020-01-01", 1),
    ]


@pytest.mark.parametrize(
    ("first", "last", "final"), [(1, 2, 2048), (1, 0, 0), (0, 0, 0)]
)
def test_self_forecast_stays_fixed_on_rerun_and_clone(
    first: int, last: int, final: int
) -> None:
    root = _amount_tree({"2020-01-01": first, "2021-01-01": last}, "self")
    expected = _history(uprate_parameters(root))
    for tree in (root, root.clone()):
        assert _history(uprate_parameters(tree)) == expected
    assert len(expected) == 12
    assert expected[0] == ("2031-01-01", final)


def test_self_rejects_zero_start_with_nonzero_amount() -> None:
    with pytest.raises(ValueError, match="zero"):
        uprate_parameters(_amount_tree({"2020-01-01": 0, "2021-01-01": 1}, "self"))


def test_cadence_stops_before_invalid_windows_after_removal() -> None:
    root = _july_rate_tree(
        [2, 4, 6, 3, None, 12],
        carry_unrounded=False,
        values={"2026-07-01": 2, "2029-07-01": None},
    )
    assert _history(uprate_parameters(root), "rate") == [
        ("2029-07-01", None),
        ("2028-07-01", 6),
        ("2027-07-01", 4),
        ("2026-07-01", 2),
    ]


def test_cadence_skips_null_index_endpoints() -> None:
    root = _july_rate_tree(
        [1, None, 2, 4], carry_unrounded=False, values={"2026-07-01": 1}
    )
    assert _history(uprate_parameters(root), "rate") == [
        ("2029-07-01", 2),
        ("2026-07-01", 1),
    ]


def test_cadence_resets_at_explicit_dates_on_rerun() -> None:
    root = _july_rate_tree(
        [1, 2, 4],
        carry_unrounded=False,
        values={"2026-07-01": 1, "2027-07-01": 3},
        effective="2027-07-01",
    )
    clone = uprate_parameters(root).clone()
    assert _history(uprate_parameters(clone), "rate") == [
        ("2028-07-01", 6),
        ("2027-07-01", 3),
        ("2026-07-01", 1),
    ]


@pytest.mark.parametrize("carry", [False, True])
def test_cadence_with_zero_amount_and_index(*, carry: bool) -> None:
    root = _july_rate_tree([0, 2], carry, {"2026-07-01": 0})
    assert _history(uprate_parameters(root), "rate")[0] == ("2027-07-01", 0)


@pytest.mark.parametrize(
    ("year", "latest"), [(2024, "2025-03-01"), (2096, "2104-02-28")]
)
def test_latest_leap_day_can_precede_the_last_index_year(
    year: int, latest: str
) -> None:
    cadence = {"start": "2000-01-01", "end": "2000-02-29", "enactment": "2000-03-01"}
    root = _amount_tree(
        {f"{year}-02-29": 10},
        {"parameter": "index", "at_defined_interval": cadence},
        {f"{year}-01-01": 1, f"{year}-02-29": 2, latest: 3},
    )
    assert _history(uprate_parameters(root)) == [
        (f"{year}-03-01", 20),
        (f"{year}-02-29", 10),
    ]


@pytest.mark.parametrize("cadence", [False, True])
@pytest.mark.parametrize(
    ("amount", "levels", "expected"),
    [(0.29, [1, 1], 0.29), (0.7, [1, 1], 0.7), (1, [100, 29], 0.29)],
)
def test_rounding_down_to_cents_is_exact(
    amount: float, levels: list[int], expected: float, *, cadence: bool
) -> None:
    root = _july_rate_tree(levels, carry_unrounded=False, values={"2026-07-01": amount})
    if not cadence:
        get_parameter(root, "rate").metadata["uprating"].pop("at_defined_interval")
    date = "2027-07-01" if cadence else "2027-05-01"
    assert _history(uprate_parameters(root), "rate")[0] == (date, expected)


@pytest.mark.parametrize(
    ("amount", "rounding", "expected"),
    [(0.295, 0.01, 0.30), (0.07, {"type": "upwards", "interval": 0.01}, 0.07)],
)
def test_fractional_rounding_at_ties_and_upper_bounds(
    amount: float, rounding: float | dict, expected: float
) -> None:
    root = _amount_tree(
        {"2024-01-01": amount},
        {"parameter": "index", "rounding": rounding},
        {"2024-01-01": 1, "2025-01-01": 1},
    )
    assert _history(uprate_parameters(root))[0] == ("2025-01-01", expected)


def test_self_horizon_limits_dependent_projections() -> None:
    root = _amount_tree(
        {"2020-01-01": 1, "2021-01-01": 2}, {"parameter": "self", "number": 1}
    )
    root.add_child(
        "derived",
        Parameter(
            "derived",
            data={"values": {"2020-01-01": 100}, "metadata": {"uprating": "amount"}},
        ),
    )
    clone = uprate_parameters(root).clone()
    assert _history(uprate_parameters(clone), "derived") == [
        ("2022-01-01", 400),
        ("2021-01-01", 200),
        ("2020-01-01", 100),
    ]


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

    uprated: Any = uprate_parameters(root)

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

    uprated: Any = uprate_parameters(root)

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

    uprated: Any = uprate_parameters(root)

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

    uprated: Any = uprate_parameters(root)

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


def _july_rate_tree(
    index_levels, carry_unrounded, values=None, effective=None, *, index_start_year=2026
):
    from policyengine_core.parameters import ParameterNode

    rounding = {"interval": 0.01, "type": "downwards"}
    if carry_unrounded is not None:
        rounding["carry_unrounded"] = carry_unrounded
    cadence = {
        "start": "0001-05-01",
        "end": "0002-05-01",
        "enactment": "0002-07-01",
    }
    if effective is not None:
        cadence["effective"] = effective

    return ParameterNode(
        data={
            "rate": {
                "values": values if values is not None else {"2026-07-01": 4.36},
                "metadata": {
                    "uprating": {
                        "parameter": "index",
                        "at_defined_interval": cadence,
                        "rounding": rounding,
                    },
                },
            },
            "index": {
                "values": {
                    f"{year}-05-01": level
                    for year, level in enumerate(index_levels, start=index_start_year)
                },
            },
        }
    )


def _project_july_rates(index_levels, carry_unrounded, values=None, effective=None):
    from policyengine_core.parameters import uprate_parameters

    root = _july_rate_tree(index_levels, carry_unrounded, values, effective)
    return uprate_parameters(root).rate


@pytest.mark.parametrize(
    ("carry_unrounded", "expected_2028"), [(None, 4.52), (False, 4.52), (True, 4.53)]
)
def test_cadence_rounding_school_meal_rates(carry_unrounded, expected_2028):
    rate = _project_july_rates([335.123, 340.3, 348.3], carry_unrounded)

    assert rate("2027-07-01") == pytest.approx(4.42)
    assert rate("2028-07-01") == pytest.approx(expected_2028)


@pytest.mark.parametrize(("seed", "projection"), [(4.36, 4.42), (4.3695, 4.43)])
def test_cadence_rounding_seeds_carry_from_explicit_rate(seed, projection):
    rate = _project_july_rates(
        [335.123, 340.3], carry_unrounded=True, values={"2026-07-01": seed}
    )

    assert rate("2026-07-01") == seed
    assert rate("2027-07-01") == projection


def test_cadence_rounding_gap_grows_over_ten_steps():
    index_levels = [100 * 1.01**step for step in range(11)]
    rounded = _project_july_rates(index_levels, carry_unrounded=False)
    unrounded = _project_july_rates(index_levels, carry_unrounded=True)
    dates = [f"{year}-07-01" for year in range(2027, 2037)]

    assert [rounded(date) for date in dates] == pytest.approx(
        [4.40, 4.44, 4.48, 4.52, 4.56, 4.60, 4.64, 4.68, 4.72, 4.76]
    )
    assert [unrounded(date) for date in dates] == pytest.approx(
        [4.40, 4.44, 4.49, 4.53, 4.58, 4.62, 4.67, 4.72, 4.76, 4.81]
    )


@pytest.mark.parametrize("carry_unrounded", [False, True])
def test_cadence_rounding_with_flat_index(carry_unrounded):
    rate = _project_july_rates([100] * 11, carry_unrounded)

    assert [entry.value for entry in rate.values_list] == pytest.approx([4.36] * 11)


@pytest.mark.parametrize(
    ("explicit_date", "expected_2028", "expected_2029", "expected_2030"),
    [("2028-06-01", 5.11, 5.23, 5.35), ("2028-07-01", 5.00, 5.11, 5.22)],
)
def test_cadence_rounding_resets_unrounded_carry(
    explicit_date, expected_2028, expected_2029, expected_2030
):
    rate = _project_july_rates(
        [335.123, 340.3, 348.3, 356.3, 364.3],
        carry_unrounded=True,
        values={"2026-07-01": 4.36, explicit_date: 5.00},
        effective="2027-07-01",
    )

    assert rate("2027-07-01") == pytest.approx(4.42)
    assert rate(explicit_date) == 5.00
    assert rate("2028-07-01") == pytest.approx(expected_2028)
    assert rate("2029-07-01") == pytest.approx(expected_2029)
    assert rate("2030-07-01") == pytest.approx(expected_2030)
    assert sum(entry.instant_str == explicit_date for entry in rate.values_list) == 1


def test_cadence_rounding_keeps_exact_cent():
    rate = _project_july_rates([100, 103, 125], carry_unrounded=True)

    assert rate("2027-07-01") == pytest.approx(4.49)
    assert rate("2028-07-01") == pytest.approx(5.45)


def test_cadence_rounding_pauses_until_reinstatement():
    rate = _project_july_rates(
        [100, 101, 102, 103, 104],
        carry_unrounded=True,
        values={"2026-07-01": 4.36, "2027-12-01": None, "2029-07-01": 5.00},
        effective="2027-07-01",
    )

    assert rate("2027-07-01") == pytest.approx(4.40)
    assert rate("2028-07-01") is None
    assert rate("2029-07-01") == 5.00
    assert rate("2030-07-01") == pytest.approx(5.04)


def test_cadence_rounding_pauses_without_usable_index_pair():
    from policyengine_core.parameters import uprate_parameters

    root = _july_rate_tree(
        [348.3],
        carry_unrounded=True,
        values={"2026-07-01": 4.36, "2027-07-01": None},
        index_start_year=2028,
    )
    uprate_parameters(root)

    assert root.rate("2028-07-01") is None
    assert len(root.rate.values_list) == 2


def test_cadence_rounding_continues_unrounded_carry_after_index_extension():
    from policyengine_core.parameters import uprate_parameters

    root = _july_rate_tree([335.123, 340.3], carry_unrounded=True)
    uprate_parameters(root)
    assert root.rate("2027-07-01") == pytest.approx(4.42)

    root.index.update(start="2028-05-01", value=348.3)
    uprate_parameters(root)
    fresh = _project_july_rates([335.123, 340.3, 348.3], carry_unrounded=True)

    assert fresh("2028-07-01") == pytest.approx(4.53)
    assert root.rate("2028-07-01") == fresh("2028-07-01")
    assert root.rate("2027-07-01") == pytest.approx(4.42)


def test_cadence_rounding_refreshes_tree_lookup_after_index_extension():
    from policyengine_core.parameters import uprate_parameters

    root = _july_rate_tree([335.123, 340.3], carry_unrounded=True)
    uprate_parameters(root)
    root.index.update(start="2028-05-01", value=348.3)
    assert root("2028-07-01").rate == 4.42

    uprate_parameters(root)

    assert root("2028-07-01").rate == 4.53


@pytest.mark.parametrize("carry_unrounded", [False, True])
def test_cadence_uprate_parameter_handles_detached_parameter(carry_unrounded):
    from policyengine_core.parameters import Parameter, ParameterNode
    from policyengine_core.parameters.operations.uprate_parameters import (
        uprate_parameter,
    )

    root = ParameterNode(
        data={
            "index": {
                "values": {"2026-05-01": 335.123, "2027-05-01": 340.3},
            },
        }
    )
    rate = Parameter(
        name="rate",
        data={
            "values": {"2026-07-01": 4.36},
            "metadata": {
                "uprating": {
                    "parameter": "index",
                    "at_defined_interval": {
                        "start": "0001-05-01",
                        "end": "0002-05-01",
                        "enactment": "0002-07-01",
                    },
                    "rounding": {
                        "interval": 0.01,
                        "type": "downwards",
                        "carry_unrounded": carry_unrounded,
                    },
                },
            },
        },
    )
    assert not hasattr(rate, "parent")

    uprate_parameter(rate, root)

    assert rate("2027-07-01") == pytest.approx(4.42)


def test_cadence_rounding_carries_zero_amount():
    rate = _project_july_rates(
        [100, 101, 102], carry_unrounded=True, values={"2026-07-01": 0}
    )

    assert rate("2027-07-01") == 0
    assert rate("2028-07-01") == 0


def test_cadence_rounding_rounds_negative_amount_down():
    rate = _project_july_rates(
        [100, 101, 102], carry_unrounded=True, values={"2026-07-01": -4.36}
    )

    assert rate("2027-07-01") == pytest.approx(-4.41)
    assert rate("2028-07-01") == pytest.approx(-4.45)


def test_cadence_rounding_rejects_zero_starting_index():
    with pytest.raises(ValueError, match="the index index is 0 in 2026"):
        _project_july_rates([0, 100], carry_unrounded=True)


def test_parameter_uprating_two_year_cadence():
    """Test that cadence-based uprating handles a two-year cadence, assessed yearly."""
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
    """Test cadence-based uprating, assessed every year, with a two-year offset."""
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
    """Test custom effective date for uprating."""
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
    """Test custom uprating interval."""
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
    """Test custom monthly uprating when applied within a tighter timeframe."""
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
    """Test that malformed custom effective date for uprating raises error."""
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
        uprate_parameters(root)


def test_parameter_uprating_cadence_date_malformed():
    """Test that malformed cadence start/end date for uprating raises error."""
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
        uprate_parameters(root)


def test_parameter_uprating_cadence_interval_malformed():
    """Test that malformed uprating cadence interval raises error."""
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
        uprate_parameters(root)


def test_parameter_uprating_missing_data():
    """Test that a missing cadence start value raises an error.

    This test should raise a ValueError, as the value at uprating start
    (2016-10-01) is not present within the uprater.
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

    with pytest.raises(ValueError, match="missing values at date 2016-10-01"):
        uprate_parameters(root)


def test_parameter_uprating_with_cadence_malformed_syntax():
    """Ensure that uprating properly fails if cadence options are malformed."""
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
        uprate_parameters(root)


def test_parameter_uprating_cadence_minimal_data():
    """Test that cadence-based uprating works with minimal data.

    It works when there are only two uprating values, and only one value given
    against which to uprate.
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
