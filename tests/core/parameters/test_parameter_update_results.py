"""Results of ``Parameter.update``.

Each test reaches one path through ``update`` and records the values it
leaves, in reverse chronological order, what it returns or raises, and what it
changes on the parameter and on the node holding it.
"""

import warnings
from typing import Any

import pytest

from policyengine_core.parameters import Parameter, ParameterNode
from policyengine_core.periods import Instant, period

WRONG_INPUT = (
    "Wrong input for 'update' method: use either 'update(period, value = value)' "
    "or 'update(start = start, stop = stop, value = value)'. You cannot both use "
    "'period' and 'start' or 'stop'."
)


def _rate() -> Parameter:
    return Parameter("tax.rate", {"2015-01-01": 1, "2016-01-01": 2, "2017-01-01": 3})


def _history(parameter):
    return [(value.instant_str, value.value) for value in parameter.values_list]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (
            {"value": 10, "period": "2016"},
            [("2017-01-01", 3), ("2016-01-01", 10), ("2015-01-01", 1)],
        ),
        (
            {"value": 10, "period": period("2016-03")},
            [
                ("2017-01-01", 3),
                ("2016-04-01", 2),
                ("2016-03-01", 10),
                ("2016-01-01", 2),
                ("2015-01-01", 1),
            ],
        ),
        (
            {"value": None, "period": "2016"},
            [("2017-01-01", 3), ("2016-01-01", None), ("2015-01-01", 1)],
        ),
        (
            {"value": 10, "period": "2016", "remove_after": True},
            [("2016-01-01", 10), ("2015-01-01", 1)],
        ),
        (
            {"value": 10, "start": Instant((2016, 6, 1))},
            [("2016-06-01", 10), ("2016-01-01", 2), ("2015-01-01", 1)],
        ),
        (
            {"value": 10, "start": "2016-06-01"},
            [("2016-06-01", 10), ("2016-01-01", 2), ("2015-01-01", 1)],
        ),
        (
            {"value": 10, "start": "0000-01-01"},
            [("0000-01-01", 10)],
        ),
        (
            {"value": 5},
            [("0000-01-01", 5)],
        ),
        (
            {
                "value": 10,
                "start": Instant((2016, 6, 1)),
                "stop": Instant((2016, 12, 31)),
            },
            [
                ("2017-01-01", 3),
                ("2016-06-01", 10),
                ("2016-01-01", 2),
                ("2015-01-01", 1),
            ],
        ),
        (
            {
                "value": 10,
                "start": Instant((2016, 1, 1)),
                "stop": Instant((2016, 12, 31)),
                "remove_after": True,
            },
            [("2016-01-01", 10), ("2015-01-01", 1)],
        ),
        (
            {"value": 10, "stop": Instant((2015, 6, 30))},
            [
                ("2017-01-01", 3),
                ("2016-01-01", 2),
                ("2015-07-01", 1),
                ("0000-01-01", 10),
            ],
        ),
        (
            # The last day there is: no day after it to restore the old value.
            {
                "value": 10,
                "start": Instant((2016, 6, 1)),
                "stop": Instant((9999, 12, 31)),
            },
            [("2016-06-01", 10), ("2016-01-01", 2), ("2015-01-01", 1)],
        ),
        (
            # After every value: the last value comes back after the stop.
            {
                "value": 10,
                "start": Instant((2018, 1, 1)),
                "stop": Instant((2019, 12, 31)),
            },
            [
                ("2020-01-01", 3),
                ("2018-01-01", 10),
                ("2017-01-01", 3),
                ("2016-01-01", 2),
                ("2015-01-01", 1),
            ],
        ),
        (
            # Before every value: nothing to restore after the stop.
            {
                "value": 10,
                "start": Instant((2013, 1, 1)),
                "stop": Instant((2013, 12, 31)),
            },
            [
                ("2017-01-01", 3),
                ("2016-01-01", 2),
                ("2015-01-01", 1),
                ("2014-01-01", None),
                ("2013-01-01", 10),
            ],
        ),
        (
            # The day after the stop already starts a value.
            {
                "value": 10,
                "start": Instant((2014, 1, 1)),
                "stop": Instant((2014, 12, 31)),
            },
            [
                ("2017-01-01", 3),
                ("2016-01-01", 2),
                ("2015-01-01", 1),
                ("2014-01-01", 10),
            ],
        ),
    ],
)
def test_update_values(arguments, expected):
    parameter = _rate()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        assert parameter.update(**arguments) is parameter
    assert not caught
    assert _history(parameter) == expected
    assert [value.name for value in parameter.values_list] == [
        f"tax.rate[{instant_str}]" for instant_str, _ in expected
    ]
    assert parameter.modified is True


@pytest.mark.parametrize(
    "arguments",
    [
        {"start": Instant((2016, 1, 1))},
        {"stop": Instant((2016, 12, 31))},
        {"start": Instant((2016, 1, 1)), "stop": Instant((2016, 12, 31))},
    ],
)
def test_update_refuses_a_period_with_a_start_or_a_stop(arguments):
    parameter = _rate()
    with pytest.raises(TypeError) as error:
        parameter.update(value=1, period="2016", **arguments)
    assert str(error.value) == WRONG_INPUT
    assert _history(parameter) == [
        ("2017-01-01", 3),
        ("2016-01-01", 2),
        ("2015-01-01", 1),
    ]
    assert parameter.modified is False


@pytest.mark.parametrize(
    ("arguments", "first_day"),
    [
        ({"start": period("2026")}, "2026-01-01"),
        ({"start": period("2026-03")}, "2026-03-01"),
    ],
)
def test_period_start_warns_and_uses_first_day(arguments, first_day):
    parameter = _rate()
    with pytest.warns(UserWarning, match=r"start.*period=.*period\.start"):
        parameter.update(**arguments, value=5)
    assert _history(parameter) == _history(_rate().update(start=first_day, value=5))
    assert parameter(first_day) == 5
    assert parameter("2027-01-01") == 5


def test_period_stop_warns_and_includes_last_day():
    parameter = _rate()
    with pytest.warns(UserWarning, match=r"stop.*period=.*period\.stop"):
        parameter.update(start="2026-01-01", stop=period("2026-03"), value=5)
    assert parameter("2026-03-31") == 5
    assert parameter("2026-04-01") == 3
    assert _history(parameter)[0] == ("2026-04-01", 3)


def test_update_refuses_an_invalid_period():
    with pytest.raises(ValueError, match="got: '20x6'"):
        _rate().update(value=1, period="20x6")


def test_update_refuses_an_invalid_start():
    with pytest.raises(ValueError, match="'2016-1-1' is not a valid instant"):
        _rate().update(value=1, start="2016-1-1")


def test_update_clears_the_node_caches_above_and_marks_them_modified():
    root: Any = ParameterNode(
        "",
        data={"tax": {"rate": {"2015-01-01": 1, "2016-01-01": 2}}},
    )
    assert root.tax.rate("2016-06-01") == 2
    assert root("2016-06-01").tax.rate == 2
    changes_before = root._change_count

    root.tax.rate.update(value=7, period="2016")

    assert root.tax.rate("2016-06-01") == 7
    assert root("2016-06-01").tax.rate == 7
    assert root.tax.rate.modified is True
    assert root.tax.modified is True
    assert root.modified is True
    assert root._change_count == changes_before + 1


def test_update_of_a_parameter_without_a_parent():
    parameter: Any = _rate().clone()
    assert parameter.parent is None
    parameter.update(value=7, period="2016")
    assert parameter("2016-06-01") == 7
    assert parameter.modified is True
