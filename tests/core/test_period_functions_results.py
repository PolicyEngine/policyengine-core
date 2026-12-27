"""Results of ``periods.instant``, ``Instant.offset`` and ``Period.__str__``.

Each test reaches one path through these functions and records what it
returns, what it raises and, for ``instant``, what it stores in the cache of
instants built from dates, numbers, tuples and lists.
"""

import datetime

import pytest

from policyengine_core.periods import (
    DAY,
    ETERNITY,
    MONTH,
    YEAR,
    Instant,
    Period,
    helpers,
)

# --- periods.instant ---


def test_instant_of_none_is_none():
    assert helpers.instant(None) is None


def test_instant_of_an_instant_is_the_same_object():
    original = Instant((2014, 3, 2))
    assert helpers.instant(original) is original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2014", (2014, 1, 1)),
        ("2014-02", (2014, 2, 1)),
        ("2014-03-02", (2014, 3, 2)),
    ],
)
def test_instant_of_a_string(text, expected):
    result = helpers.instant(text)
    assert type(result) is Instant
    assert result == expected


def test_instant_of_an_invalid_string_raises():
    with pytest.raises(ValueError, match="'2014/03' is not a valid instant"):
        helpers.instant("2014/03")


def test_instant_of_a_period_is_its_start():
    period = Period((MONTH, Instant((2014, 3, 2)), 4))
    assert helpers.instant(period) is period.start


@pytest.mark.parametrize(
    ("value", "key"),
    [
        (datetime.date(2031, 3, 2), (2031, 3, 2)),
        (datetime.datetime(2031, 4, 5, 10, 30), (2031, 4, 5)),
        (2032, (2032, 1, 1)),
        ((2033,), (2033, 1, 1)),
        ((2033, 4), (2033, 4, 1)),
        ((2033, 4, 5), (2033, 4, 5)),
        ([2034], (2034, 1, 1)),
        ([2034, 6], (2034, 6, 1)),
        ([2034, 6, 7], (2034, 6, 7)),
    ],
)
def test_instant_of_a_date_number_tuple_or_list_is_cached(value, key):
    result = helpers.instant(value)
    assert type(result) is Instant
    assert result == key
    assert helpers._instant_cache[key] is result
    # A second call returns the cached object.
    assert helpers.instant(value) is result


def test_instant_of_true_is_built_from_its_number():
    true_value = True
    result = helpers.instant(true_value)
    assert type(result) is Instant
    assert result == (1, 1, 1)
    assert helpers._instant_cache[(1, 1, 1)] is result


@pytest.mark.parametrize("value", [(), (2014, 1, 1, 1)])
def test_instant_of_a_tuple_of_another_length_fails_its_length_check(value):
    with pytest.raises(AssertionError) as error:
        helpers.instant(value)
    assert error.value.args == ()


@pytest.mark.parametrize("value", [[], [2014, 1, 1, 1], 2014.5, {"year": 2014}])
def test_instant_of_another_value_fails_its_type_check(value):
    with pytest.raises(AssertionError) as error:
        helpers.instant(value)
    assert error.value.args == (value,)


@pytest.mark.parametrize("value", ["ETERNITY", ETERNITY])
def test_period_of_eternity(value):
    result = helpers.period(value)
    assert result is not None
    assert result.unit == ETERNITY
    assert result.start == (1, 1, 1)
    assert result.size == float("inf")


# --- Instant.offset ---


@pytest.mark.parametrize(
    ("start", "offset", "unit", "expected"),
    [
        # "first-of" and "last-of" change the day, or the month and the day.
        ((2014, 2, 3), "first-of", MONTH, (2014, 2, 1)),
        ((2014, 2, 3), "first-of", YEAR, (2014, 1, 1)),
        ((2014, 2, 3), "first-of", DAY, (2014, 2, 3)),
        ((2014, 2, 3), "last-of", MONTH, (2014, 2, 28)),
        ((2012, 2, 3), "last-of", MONTH, (2012, 2, 29)),
        ((2014, 2, 3), "last-of", YEAR, (2014, 12, 31)),
        ((2014, 2, 3), "last-of", DAY, (2014, 2, 3)),
        # Days, forward and back, across months and years.
        ((2014, 1, 30), 3, DAY, (2014, 2, 2)),
        ((2014, 12, 30), 3, DAY, (2015, 1, 2)),
        ((2014, 1, 1), 400, DAY, (2015, 2, 5)),
        ((2014, 1, 1), -1, DAY, (2013, 12, 31)),
        ((2014, 3, 1), -1, DAY, (2014, 2, 28)),
        ((2014, 3, 1), -400, DAY, (2013, 1, 25)),
        ((2014, 3, 1), 0, DAY, (2014, 3, 1)),
        # Months, forward and back, with the day kept within the month.
        ((2014, 1, 31), 1, MONTH, (2014, 2, 28)),
        ((2014, 10, 2), 3, MONTH, (2015, 1, 2)),
        ((2014, 10, 2), 27, MONTH, (2017, 1, 2)),
        ((2014, 3, 31), -1, MONTH, (2014, 2, 28)),
        ((2014, 1, 1), -13, MONTH, (2012, 12, 1)),
        ((2014, 1, 31), 0, MONTH, (2014, 1, 31)),
        # Years, with February 29th kept within the month.
        ((2012, 2, 29), 1, YEAR, (2013, 2, 28)),
        ((2012, 2, 29), 4, YEAR, (2016, 2, 29)),
        ((2012, 2, 29), -1, YEAR, (2011, 2, 28)),
        ((2014, 1, 1), 0, YEAR, (2014, 1, 1)),
    ],
)
def test_instant_offset(start, offset, unit, expected):
    result = Instant(start).offset(offset, unit)
    assert type(result) is Instant
    assert result == expected


def test_instant_offset_keeps_a_subclass():
    class LaterInstant(Instant):
        __slots__ = ()

    result = LaterInstant((2014, 1, 31)).offset(1, DAY)
    assert type(result) is LaterInstant
    assert result == (2014, 2, 1)


def test_instant_offset_refuses_another_unit():
    with pytest.raises(
        AssertionError, match="Invalid unit: week of type <class 'str'>"
    ):
        Instant((2014, 1, 1)).offset(1, "week")


@pytest.mark.parametrize("offset", [1.5, "first-day", None])
def test_instant_offset_refuses_another_offset(offset):
    message = f"Invalid offset: {offset} of type {type(offset)}"
    with pytest.raises(AssertionError) as error:
        Instant((2014, 1, 1)).offset(offset, MONTH)
    assert error.value.args == (message,)


# --- Period.__str__ ---


@pytest.mark.parametrize(
    ("unit", "start", "size", "expected"),
    [
        (ETERNITY, (1, 1, 1), float("inf"), "ETERNITY"),
        (YEAR, (2014, 1, 1), 1, "2014"),
        (MONTH, (2014, 1, 1), 12, "2014"),
        (YEAR, (2014, 3, 1), 1, "year:2014-03"),
        (MONTH, (2014, 3, 1), 12, "year:2014-03"),
        (MONTH, (2014, 3, 1), 1, "2014-03"),
        (YEAR, (2012, 1, 1), 2, "year:2012:2"),
        (DAY, (2014, 3, 2), 1, "2014-03-02"),
        (DAY, (2014, 3, 2), 3, "day:2014-03-02:3"),
        (MONTH, (2012, 1, 1), 2, "month:2012-01:2"),
        (MONTH, (2012, 3, 1), 2, "month:2012-03:2"),
        (YEAR, (2012, 3, 1), 2, "year:2012-03:2"),
        (YEAR, (2012, 3, 4), 2, "year:2012-03:2"),
    ],
)
def test_period_str(unit, start, size, expected):
    assert str(Period((unit, Instant(start), size))) == expected


# --- Period.stop and Period.intersection ---


@pytest.mark.parametrize(
    ("unit", "start", "size", "expected"),
    [
        (MONTH, (2014, 11, 1), 3, (2015, 1, 31)),
        (MONTH, (2014, 1, 31), 1, (2014, 3, 2)),
        (MONTH, (2014, 12, 31), 2, (2015, 3, 2)),
        (YEAR, (2012, 2, 29), 1, (2013, 2, 28)),
        (DAY, (2014, 12, 30), 3, (2015, 1, 1)),
    ],
)
def test_period_stop(unit, start, size, expected):
    assert Period((unit, Instant(start), size)).stop == expected


@pytest.mark.parametrize(
    ("start", "stop", "expected"),
    [
        ((2014, 1, 1), (2015, 12, 31), Period((YEAR, Instant((2014, 1, 1)), 2))),
        ((2014, 3, 1), (2014, 5, 31), Period((MONTH, Instant((2014, 3, 1)), 3))),
        ((2014, 3, 2), (2014, 3, 4), Period((DAY, Instant((2014, 3, 2)), 3))),
    ],
)
def test_period_intersection(start, stop, expected):
    period = Period((YEAR, Instant((2013, 1, 1)), 5))
    assert period.intersection(Instant(start), Instant(stop)) == expected
