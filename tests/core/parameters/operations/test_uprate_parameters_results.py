"""Results of ``sort_parameters_by_uprating_dependencies`` and ``uprate_parameter``.

These tests record the order the sort returns, the values ``uprate_parameter``
adds in each uprating mode, the parent-cache clearing it does, and the
exception type and message of each failure, so that a change to how the
functions are organised can be checked against today's results.
"""

import re

import pytest

from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.parameters.operations.uprate_parameters import (
    get_parameter_paths,
    sort_parameters_by_uprating_dependencies,
    uprate_parameter,
)
from policyengine_core.periods import Instant

INDEX = {
    "2020-01-01": 100,
    "2021-01-01": 110,
    "2022-01-01": 121,
    "2023-01-01": 133.1,
}
CADENCE = {"start": "0001-05-01", "end": "0002-05-01", "enactment": "0002-07-01"}
CADENCE_INDEX = {"2020-05-01": 100, "2021-05-01": 110, "2022-05-01": 121}


def uprated_parameter(name: str, uprating: object = None) -> Parameter:
    data: dict = {"values": {"2020-01-01": 1}}
    if uprating is not None:
        data["metadata"] = {"uprating": uprating}
    return Parameter(name, data=data)


def names(parameters: list[Parameter]) -> list[str]:
    return [parameter.name for parameter in parameters]


def amount_tree(values: dict, uprating: object, index: dict | None) -> ParameterNode:
    data: dict = {"amount": {"values": values, "metadata": {"uprating": uprating}}}
    if index is not None:
        data["index"] = {"values": index}
    return ParameterNode(data=data)


def amount_of(root: ParameterNode) -> Parameter:
    amount = root.children["amount"]
    assert isinstance(amount, Parameter)
    return amount


def history(parameter: Parameter) -> list[tuple[str, object, str]]:
    return [
        (value.instant_str, value.value, type(value).__name__)
        for value in parameter.values_list
    ]


class ClearCounter:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


def uprate_amount(
    monkeypatch: pytest.MonkeyPatch,
    values: dict,
    uprating: object,
    index: dict | None = INDEX,
) -> tuple[ParameterNode, ClearCounter]:
    root = amount_tree(values, uprating, index)
    counter = ClearCounter()
    monkeypatch.setattr(root, "clear_parent_cache", counter)
    uprate_parameter(amount_of(root), root, get_parameter_paths(root))
    return root, counter


def test_sort_puts_dependencies_first_and_drops_parameters_without_uprating():
    first = uprated_parameter("a", "b")
    second = uprated_parameter("b", "c")
    third = uprated_parameter("c", "index")
    index = uprated_parameter("index")
    unrelated = uprated_parameter("z")

    assert names(
        sort_parameters_by_uprating_dependencies(
            [first, second, third, index, unrelated]
        )
    ) == ["c", "b", "a"]
    assert names(
        sort_parameters_by_uprating_dependencies([unrelated, first, third, second])
    ) == ["c", "b", "a"]


def test_sort_orders_independent_parameters_by_name():
    self_uprated = uprated_parameter("x", "self")
    self_uprated_with_options = uprated_parameter(
        "y", {"parameter": "self", "number": 2}
    )
    missing_index = uprated_parameter("a", "b")

    assert names(
        sort_parameters_by_uprating_dependencies(
            [self_uprated_with_options, self_uprated, missing_index]
        )
    ) == ["a", "x", "y"]
    assert sort_parameters_by_uprating_dependencies([]) == []


def test_sort_lists_each_parameter_once():
    first = uprated_parameter("a", "b")
    second = uprated_parameter("b", "c")

    assert names(sort_parameters_by_uprating_dependencies([first, first, second])) == [
        "b",
        "a",
    ]


def test_sort_visits_every_parameter_that_shares_a_name():
    first_duplicate = uprated_parameter("dup", "index2")
    second_duplicate = uprated_parameter("dup", "index2")
    index = uprated_parameter("index2", "base")
    user = uprated_parameter("user", "dup")

    ordered = sort_parameters_by_uprating_dependencies(
        [second_duplicate, index, first_duplicate]
    )
    assert [id(parameter) for parameter in ordered] == [
        id(index),
        id(second_duplicate),
        id(first_duplicate),
    ]
    ordered = sort_parameters_by_uprating_dependencies(
        [user, first_duplicate, second_duplicate]
    )
    assert [id(parameter) for parameter in ordered] == [
        id(first_duplicate),
        id(second_duplicate),
        id(user),
    ]


def test_sort_prefers_the_index_in_the_parameters_own_subtree():
    amount = uprated_parameter("gov.a", "gov.index")
    original_index = uprated_parameter("gov.index", "gov.base")
    copied_index = uprated_parameter("gov.index", "gov.base")
    paths = {
        id(amount): "copy.gov.a",
        id(original_index): "gov.index",
        id(copied_index): "copy.gov.index",
    }

    ordered = sort_parameters_by_uprating_dependencies(
        [amount, original_index, copied_index], paths
    )
    assert [id(parameter) for parameter in ordered] == [
        id(copied_index),
        id(amount),
        id(original_index),
    ]
    ordered = sort_parameters_by_uprating_dependencies(
        [amount, original_index, copied_index]
    )
    assert [id(parameter) for parameter in ordered] == [
        id(original_index),
        id(copied_index),
        id(amount),
    ]
    ordered = sort_parameters_by_uprating_dependencies(
        [amount, original_index], {id(amount): "copy.gov.a"}
    )
    assert [id(parameter) for parameter in ordered] == [
        id(original_index),
        id(amount),
    ]


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        (
            [uprated_parameter("q", "p"), uprated_parameter("p", "q")],
            "Cyclic uprating dependency detected: p -> q -> p",
        ),
        (
            [uprated_parameter("r", "r")],
            "Cyclic uprating dependency detected: r -> r",
        ),
        (
            [uprated_parameter("bad", {"parameter": 3})],
            (
                "Failed to uprate bad: its uprating metadata {'parameter': 3} has no "
                "`parameter` that names an index."
            ),
        ),
        (
            [uprated_parameter("bad", {"base": {}})],
            (
                "Failed to uprate bad: its uprating metadata {'base': {}} has no "
                "`parameter` that names an index."
            ),
        ),
    ],
    ids=["cycle", "self-cycle", "index-not-text", "no-index"],
)
def test_sort_raises(parameters: list[Parameter], message: str):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sort_parameters_by_uprating_dependencies(parameters)


@pytest.mark.parametrize(
    ("values", "uprating", "index", "expected"),
    [
        (
            {"2020-01-01": 10},
            "index",
            INDEX,
            [
                ("2023-01-01", 13.309999999999999, "_Projection"),
                ("2022-01-01", 12.1, "_Projection"),
                ("2021-01-01", 11.0, "_Projection"),
                ("2020-01-01", 10, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-01-01": 10},
            {"parameter": "index", "rounding": {"type": "nearest", "interval": 1}},
            INDEX,
            [
                ("2023-01-01", 13, "_Projection"),
                ("2022-01-01", 12, "_Projection"),
                ("2021-01-01", 11, "_Projection"),
                ("2020-01-01", 10, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-01-01": 10, "2022-01-01": None},
            "index",
            INDEX,
            [
                ("2022-01-01", None, "ParameterAtInstant"),
                ("2021-01-01", 11.0, "_Projection"),
                ("2020-01-01", 10, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-01-01": 5, "2021-01-01": 10},
            {"parameter": "index", "start_instant": "2020-01-01"},
            INDEX,
            [
                ("2023-01-01", 6.654999999999999, "_Projection"),
                ("2022-01-01", 6.05, "_Projection"),
                ("2021-01-01", 10, "ParameterAtInstant"),
                ("2020-01-01", 5, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-01-01": 10},
            "index",
            {"2020-01-01": 100, "2021-01-01": None, "2022-01-01": 120},
            [
                ("2022-01-01", 12.0, "_Projection"),
                ("2020-01-01", 10, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-01-01": 10, "2021-01-01": 20},
            {"parameter": "self", "number": 2, "interval": "month"},
            None,
            [
                ("2021-03-01", 80.0, "_Projection"),
                ("2021-02-01", 40.0, "_Projection"),
                ("2021-01-01", 20, "ParameterAtInstant"),
                ("2020-01-01", 10, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-01-01": 10},
            {
                "parameter": "index",
                "base": {"period": 2020},
                "rounding": {"type": "downwards", "interval": 1},
            },
            INDEX,
            [
                ("2023-01-01", 13.0, "ParameterAtInstant"),
                ("2022-01-01", 12.0, "ParameterAtInstant"),
                ("2021-01-01", 11.0, "ParameterAtInstant"),
                ("2020-01-01", 10, "ParameterAtInstant"),
            ],
        ),
        (
            {"2020-07-01": 10},
            {"parameter": "index", "at_defined_interval": CADENCE},
            CADENCE_INDEX,
            [
                ("2022-07-01", 12.100000000000001, "ParameterAtInstant"),
                ("2021-07-01", 11.0, "ParameterAtInstant"),
                ("2020-07-01", 10, "ParameterAtInstant"),
            ],
        ),
    ],
    ids=[
        "index",
        "rounded",
        "ended",
        "start-instant",
        "null-index-value",
        "self",
        "base-mode",
        "cadence",
    ],
)
def test_uprate_parameter_adds_values_and_clears_the_parent_cache_once(
    monkeypatch: pytest.MonkeyPatch,
    values: dict,
    uprating: object,
    index: dict | None,
    expected: list,
):
    root, counter = uprate_amount(monkeypatch, values, uprating, index)

    assert history(amount_of(root)) == expected
    assert counter.calls == 1


def test_self_uprating_defaults_to_ten_yearly_values(
    monkeypatch: pytest.MonkeyPatch,
):
    root, counter = uprate_amount(
        monkeypatch, {"2020-01-01": 10, "2021-01-01": 20}, "self", None
    )

    assert history(amount_of(root))[:3] == [
        ("2031-01-01", 20480.0, "_Projection"),
        ("2030-01-01", 10240.0, "_Projection"),
        ("2029-01-01", 5120.0, "_Projection"),
    ]
    assert len(amount_of(root).values_list) == 12
    assert counter.calls == 1


@pytest.mark.parametrize(
    ("values", "index"),
    [
        ({"2020-01-01": None}, INDEX),
        ({"2023-01-01": 10}, INDEX),
    ],
    ids=["no-value", "nothing-after-last-value"],
)
def test_uprate_parameter_that_adds_nothing_leaves_the_parent_cache(
    monkeypatch: pytest.MonkeyPatch, values: dict, index: dict
):
    root, counter = uprate_amount(monkeypatch, values, "index", index)

    assert history(amount_of(root)) == [
        (instant_str, value, "ParameterAtInstant")
        for instant_str, value in values.items()
    ]
    assert counter.calls == 0


def test_uprate_parameter_run_twice_adds_nothing_new_and_clears_again(
    monkeypatch: pytest.MonkeyPatch,
):
    root, counter = uprate_amount(monkeypatch, {"2020-01-01": 10}, "index")
    first_history = history(amount_of(root))

    uprate_parameter(amount_of(root), root)

    assert history(amount_of(root)) == first_history
    assert counter.calls == 2


def test_uprate_parameter_refreshes_values_read_through_the_tree():
    root = amount_tree({"2020-01-01": 10}, "index", INDEX)
    assert root(Instant((2022, 6, 1))).amount == 10

    uprate_parameter(amount_of(root), root)

    assert root(Instant((2022, 6, 1))).amount == 12.1


@pytest.mark.parametrize(
    ("values", "uprating", "index", "error", "message"),
    [
        (
            {"2019-01-01": 10},
            "index",
            INDEX,
            ValueError,
            (
                "Failed to uprate using index at 2019-01-01 for amount because the "
                "uprating parameter is not defined at 2019-01-01."
            ),
        ),
        (
            {"2021-01-01": 10},
            {"parameter": "index", "start_instant": "2020-01-01"},
            INDEX,
            TypeError,
            "unsupported operand type(s) for *: 'NoneType' and 'float'",
        ),
        (
            {"2020-01-01": 10},
            "missing",
            INDEX,
            ValueError,
            "Could not find the parameter missing (failed at missing).",
        ),
        (
            {"2020-01-01": 10},
            {"parameter": 3},
            INDEX,
            AttributeError,
            "'int' object has no attribute 'split'",
        ),
        (
            {"2020-07-01": 10},
            {
                "parameter": "index",
                "at_defined_interval": {"start": "0001-05-01", "end": "0002-05-01"},
            },
            CADENCE_INDEX,
            SyntaxError,
            (
                "Failed to uprate amount using cadence; start, end, and enactment "
                "must all be provided"
            ),
        ),
        (
            {"2020-07-01": 10},
            {
                "parameter": "index",
                "at_defined_interval": {**CADENCE, "end": "0001-04-01"},
            },
            CADENCE_INDEX,
            ValueError,
            "Failed to uprate amount using index: end must come after start",
        ),
        (
            {"2020-07-01": 10},
            {
                "parameter": "index",
                "at_defined_interval": {**CADENCE, "enactment": "0002-05-01"},
            },
            CADENCE_INDEX,
            ValueError,
            "Failed to uprate amount using index: enactment must come after end",
        ),
        (
            {"2020-01-01": 10},
            {
                "parameter": "index",
                "at_defined_interval": {
                    "start": "0001-01-01",
                    "end": "0002-01-01",
                    "enactment": "0002-04-01",
                },
            },
            INDEX,
            ValueError,
            (
                "Failed to uprate amount using index: uprater missing values at date "
                "2019-01-01"
            ),
        ),
        (
            {"2020-01-01": 10},
            {"parameter": "index", "base": {"period": 2020, "x": 1}},
            INDEX,
            ValueError,
            (
                "Failed to uprate amount from its base: `base` takes only `period`, "
                "`value` and `floor`, not `x`."
            ),
        ),
    ],
    ids=[
        "index-undefined-at-start",
        "parameter-undefined-at-start-instant",
        "missing-index",
        "index-not-text",
        "cadence-without-enactment",
        "cadence-end-before-start",
        "cadence-enactment-not-after-end",
        "cadence-index-missing",
        "base-mode",
    ],
)
def test_uprate_parameter_raises(
    values: dict,
    uprating: object,
    index: dict,
    error: type[Exception],
    message: str,
):
    root = amount_tree(values, uprating, index)

    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        uprate_parameter(amount_of(root), root, get_parameter_paths(root))
