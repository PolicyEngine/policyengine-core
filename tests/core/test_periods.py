# -*- coding: utf-8 -*-


import pytest

from policyengine_core.periods import DAY, MONTH, YEAR, Instant, Period, period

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
    with pytest.raises(ValueError):
        period("2014:2")


# Months


def test_parsing_month():
    assert period("2014-01") == Period((MONTH, first_jan, 1))


def test_parsing_several_months():
    assert period("month:2014-03:3") == Period((MONTH, first_march, 3))


def test_wrong_syntax_several_months():
    with pytest.raises(ValueError):
        period("2014-3:3")


# Days


def test_parsing_day():
    assert period("2014-01-01") == Period((DAY, first_jan, 1))


def test_parsing_several_days():
    assert period("day:2014-03-01:3") == Period((DAY, first_march, 3))


def test_wrong_syntax_several_days():
    with pytest.raises(ValueError):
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


def test_wrong_date():
    with pytest.raises(ValueError):
        period("2006-31-03")


def test_ambiguous_period():
    with pytest.raises(ValueError):
        period("month:2014")


def test_deprecated_signature():
    with pytest.raises(TypeError):
        period(MONTH, 2014)


def test_wrong_argument():
    with pytest.raises(ValueError):
        period({})


def test_wrong_argument_1():
    with pytest.raises(ValueError):
        period([])


def test_none():
    with pytest.raises(ValueError):
        period(None)


def test_empty_string():
    with pytest.raises(ValueError):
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


def test_subperiods_keep_rolling_year_start():
    years = period("year:2014-03:2").get_subperiods(YEAR)

    assert (years[0].start, years[-1].stop, sum(year.days for year in years)) == (
        Instant((2014, 3, 1)),
        Instant((2016, 2, 29)),
        731,
    )


@pytest.mark.parametrize(
    "value, stop, length",
    [
        ("month:1900-01-02", Instant((1900, 2, 1)), 1),
        ("year:1900-01-02", Instant((1901, 1, 1)), 12),
    ],
)
def test_subperiods_keep_midmonth_start(value, stop, length):
    months = period(value).get_subperiods(MONTH)

    assert (months[0].start, months[-1].stop, len(months)) == (
        Instant((1900, 1, 2)),
        stop,
        length,
    )


@pytest.mark.parametrize(
    "value, stop, length",
    [
        ("month:1900-01-29", Instant((1900, 2, 28)), 31),
        ("year:2012-02-29", Instant((2013, 2, 28)), 366),
    ],
)
def test_subperiods_include_last_day(value, stop, length):
    days = period(value).get_subperiods(DAY)

    assert (days[-1].stop, len(days)) == (stop, length)


@pytest.mark.parametrize(
    "parent_unit, subperiod_unit",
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
def test_subperiods_partition_parent(parent_unit, subperiod_unit, size, start):
    parent = Instant(start).period(parent_unit, size)
    pieces = parent.get_subperiods(subperiod_unit)

    assert pieces[0].start == parent.start
    assert pieces[-1].stop == parent.stop
    assert all(piece.unit == subperiod_unit for piece in pieces)
    assert all(
        parent.start <= piece.start <= piece.stop <= parent.stop for piece in pieces
    )
    assert all(
        left.stop.offset(1, DAY) == right.start
        for left, right in zip(pieces, pieces[1:])
    )
    assert sum(piece.days for piece in pieces) == parent.days
