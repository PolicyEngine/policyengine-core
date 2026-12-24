from itertools import pairwise
from typing import Any, cast

import pytest

from policyengine_core.periods import DAY, MONTH, YEAR, Instant, Period, instant, period

first_jan = Instant((2014, 1, 1))
first_march = Instant((2014, 3, 1))


"""
Test Period -> String
"""


# Years


def test_year():
    assert str(Period((YEAR, first_jan, 1))) == "2014"


def test_12_months_is_a_year():
    assert str(Period((MONTH, first_jan, 12))) == "2014"


def test_rolling_year():
    assert str(Period((MONTH, first_march, 12))) == "year:2014-03"
    assert str(Period((YEAR, first_march, 1))) == "year:2014-03"


def test_several_years():
    assert str(Period((YEAR, first_jan, 3))) == "year:2014:3"
    assert str(Period((YEAR, first_march, 3))) == "year:2014-03:3"


# Months


def test_month():
    assert str(Period((MONTH, first_jan, 1))) == "2014-01"


def test_several_months():
    assert str(Period((MONTH, first_jan, 3))) == "month:2014-01:3"
    assert str(Period((MONTH, first_march, 3))) == "month:2014-03:3"


# Days


def test_day():
    assert str(Period((DAY, first_jan, 1))) == "2014-01-01"


def test_several_days():
    assert str(Period((DAY, first_jan, 3))) == "day:2014-01-01:3"
    assert str(Period((DAY, first_march, 3))) == "day:2014-03-01:3"


"""
Test String -> Period
"""


# Years


def test_parsing_year():
    assert period("2014") == Period((YEAR, first_jan, 1))


def test_parsing_rolling_year():
    assert period("year:2014-03") == Period((YEAR, first_march, 1))


def test_parsing_several_years():
    assert period("year:2014:2") == Period((YEAR, first_jan, 2))


def test_wrong_syntax_several_years():
    with pytest.raises(ValueError, match="Expected a period"):
        period("2014:2")


# Months


def test_parsing_month():
    assert period("2014-01") == Period((MONTH, first_jan, 1))


def test_parsing_several_months():
    assert period("month:2014-03:3") == Period((MONTH, first_march, 3))


def test_wrong_syntax_several_months():
    with pytest.raises(ValueError, match="Expected a period"):
        period("2014-3:3")


# Days


def test_parsing_day():
    assert period("2014-01-01") == Period((DAY, first_jan, 1))


def test_parsing_several_days():
    assert period("day:2014-03-01:3") == Period((DAY, first_march, 3))


def test_wrong_syntax_several_days():
    with pytest.raises(ValueError, match="Expected a period"):
        period("2014-2-3:2")


def test_day_size_in_days():
    assert Period(("day", Instant((2014, 12, 31)), 1)).size_in_days == 1


def test_3_day_size_in_days():
    assert Period(("day", Instant((2014, 12, 31)), 3)).size_in_days == 3


def test_month_size_in_days():
    assert Period(("month", Instant((2014, 12, 1)), 1)).size_in_days == 31


def test_leap_month_size_in_days():
    assert Period(("month", Instant((2012, 2, 3)), 1)).size_in_days == 29


def test_3_month_size_in_days():
    assert Period(("month", Instant((2013, 1, 3)), 3)).size_in_days == 31 + 28 + 31


def test_leap_3_month_size_in_days():
    assert Period(("month", Instant((2012, 1, 3)), 3)).size_in_days == 31 + 29 + 31


def test_year_size_in_days():
    assert Period(("year", Instant((2014, 12, 1)), 1)).size_in_days == 365


def test_leap_year_size_in_days():
    assert Period(("year", Instant((2012, 1, 1)), 1)).size_in_days == 366


def test_2_years_size_in_days():
    assert Period(("year", Instant((2014, 1, 1)), 2)).size_in_days == 730


# Misc


@pytest.mark.parametrize("key", ["2020\n", "2020-01\n", "2020-01-01\n"])
def test_instant_rejects_trailing_newline(key: str) -> None:
    with pytest.raises(ValueError, match="not a valid instant"):
        instant(key)


def test_wrong_date():
    with pytest.raises(ValueError, match="Expected a period"):
        period("2006-31-03")


def test_ambiguous_period():
    with pytest.raises(ValueError, match="Expected a period"):
        period("month:2014")


def test_deprecated_signature():
    with pytest.raises(TypeError):
        period(MONTH, 2014)


def test_wrong_argument():
    with pytest.raises(ValueError, match="Expected a period"):
        period(cast("Any", {}))


def test_wrong_argument_1():
    with pytest.raises(ValueError, match="Expected a period"):
        period(cast("Any", []))


def test_none():
    with pytest.raises(ValueError, match="Expected a period"):
        period(cast("Any", None))


def test_empty_string():
    with pytest.raises(ValueError, match="Expected a period"):
        period("")


@pytest.mark.parametrize(
    "test",
    [
        (period("year:2014:2"), YEAR, 2, period("2014"), period("2015")),
        (period(2017), MONTH, 12, period("2017-01"), period("2017-12")),
        (
            period("year:2014:2"),
            MONTH,
            24,
            period("2014-01"),
            period("2015-12"),
        ),
        (
            period("month:2014-03:3"),
            MONTH,
            3,
            period("2014-03"),
            period("2014-05"),
        ),
        (period(2017), DAY, 365, period("2017-01-01"), period("2017-12-31")),
        (
            period("year:2014:2"),
            DAY,
            730,
            period("2014-01-01"),
            period("2015-12-31"),
        ),
        (
            period("month:2014-03:3"),
            DAY,
            92,
            period("2014-03-01"),
            period("2014-05-31"),
        ),
    ],
)
def test_subperiods(test):
    def check_subperiods(period, unit, length, first, last):
        subperiods = period.get_subperiods(unit)
        assert len(subperiods) == length
        assert subperiods[0] == first
        assert subperiods[-1] == last

    check_subperiods(*test)


@pytest.mark.parametrize(
    ("value", "stop", "length"),
    [
        ("month:1900-01-29", Instant((1900, 2, 28)), 31),
        ("year:2012-02-29", Instant((2013, 2, 28)), 366),
        ("month:2023-01-31", Instant((2023, 3, 2)), 31),
    ],
)
def test_day_subperiods_include_the_last_day(value, stop, length):
    days = period(value).get_subperiods(DAY)

    assert (days[-1].stop, len(days)) == (stop, length)


@pytest.mark.parametrize(
    ("value", "unit", "first", "last"),
    [
        ("year:2014-03:2", YEAR, "2014", "2015"),
        ("year:2024-01-02", MONTH, "2024-01", "2024-12"),
        ("year:2024-01-31", MONTH, "2024-01", "2024-12"),
        ("month:2024-01-31:2", MONTH, "2024-01", "2024-02"),
    ],
)
def test_subperiods_are_calendar_ones_by_default(value, unit, first, last):
    pieces = period(value).get_subperiods(unit)

    assert (pieces[0], pieces[-1]) == (period(first), period(last))
    assert all(piece.size == 1 for piece in pieces)


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("year:2014-03:2", YEAR, [("2014-03-01", 1), ("2015-03-01", 1)]),
        ("month:1900-01-02:2", MONTH, [("1900-01-02", 1), ("1900-02-02", 1)]),
        ("month:2024-01-31:3", MONTH, [("2024-01-31", 2), ("2024-03-31", 1)]),
        # 2100 has no 29 February, so the next one is in 2104.
        ("year:2096-02-29:9", YEAR, [("2096-02-29", 8), ("2104-02-29", 1)]),
    ],
)
def test_exact_subperiods_start_on_anniversaries(value, unit, expected):
    pieces = period(value).get_subperiods(unit, calendar_aligned=False)

    assert [(str(piece.start), piece.size) for piece in pieces] == expected


@pytest.mark.parametrize(
    ("parent_unit", "unit"),
    [
        (YEAR, YEAR),
        (YEAR, MONTH),
        (YEAR, DAY),
        (MONTH, MONTH),
        (MONTH, DAY),
        (DAY, DAY),
    ],
)
@pytest.mark.parametrize("size", [1, 2, 4])
@pytest.mark.parametrize(
    "start",
    [
        (1900, 1, 1),
        (1900, 1, 2),
        (1900, 1, 29),
        (1900, 1, 30),
        (1900, 1, 31),
        (1900, 3, 1),
        (1900, 3, 31),
        (2012, 2, 29),
        (2012, 12, 31),
    ],
)
def test_exact_subperiods_partition_the_period(parent_unit, unit, size, start):
    parent = Instant(start).period(parent_unit, size)
    pieces = parent.get_subperiods(unit, calendar_aligned=False)

    assert (pieces[0].start, pieces[-1].stop) == (parent.start, parent.stop)
    assert all(piece.unit == unit for piece in pieces)
    assert all(
        left.stop.offset(1, DAY) == right.start for left, right in pairwise(pieces)
    )
    assert sum(piece.days for piece in pieces) == parent.days


@pytest.mark.parametrize("calendar_aligned", [True, False])
@pytest.mark.parametrize("unit", [YEAR, MONTH, DAY])
@pytest.mark.parametrize("size", [0, -1])
def test_periods_without_a_length_have_no_subperiods(unit, size, *, calendar_aligned):
    parent = Period((unit, Instant((2024, 1, 31)), size))

    assert parent.get_subperiods(unit, calendar_aligned=calendar_aligned) == []
