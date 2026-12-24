"""Self uprating's growth per interval, and the index dates and amounts of a cadence."""

import pytest

from policyengine_core.parameters import (
    ParameterNode,
    get_parameter,
    uprate_parameters,
)
from policyengine_core.periods import Instant


def _tree(
    values: dict, uprating: dict, index: dict[str, float] | None = None
) -> ParameterNode:
    data: dict = {"amount": {"values": values, "metadata": {"uprating": uprating}}}
    if index is not None:
        data["index"] = {"values": index}
        uprating["parameter"] = "index"
    return ParameterNode(data=data)


def _projections(root: ParameterNode, recorded: dict) -> dict:
    """Uprate the tree and return the values it adds, by date."""
    entries = get_parameter(uprate_parameters(root), "amount").values_list
    values = {entry.instant_str: entry.value for entry in reversed(entries)}
    assert {date: values.pop(date) for date in recorded} == recorded
    return values


@pytest.mark.parametrize(
    ("interval", "end", "dates"),
    [
        ("year", "2022-01-01", ["2023-01-01", "2024-01-01"]),
        ("month", "2020-03-01", ["2020-04-01", "2020-05-01"]),
        ("day", "2020-01-03", ["2020-01-04", "2020-01-05"]),
    ],
)
def test_self_growth_compounds_per_interval(
    interval: str, end: str, dates: list[str]
) -> None:
    # From 1 to 4 over two intervals doubles in each.
    values = {"2020-01-01": 1, end: 4}
    uprating = {
        "parameter": "self",
        "from": "2020-01-01",
        "interval": interval,
        "number": 2,
    }
    assert _projections(_tree(values, uprating), values) == dict(
        zip(dates, [8, 16], strict=True)
    )


def test_self_growth_over_years_projects_months_at_the_monthly_rate() -> None:
    # Doubling over twelve months: 2 again after the next twelve.
    values = {"2020-01-01": 1, "2021-01-01": 2}
    uprating = {
        "parameter": "self",
        "from": "2020-01-01",
        "interval": "month",
        "number": 12,
    }
    projected = _projections(_tree(values, uprating), values)
    assert projected["2021-07-01"] == pytest.approx(2 * 2**0.5)
    assert projected["2022-01-01"] == pytest.approx(4)


def test_self_growth_counts_the_intervals_up_to_an_earlier_end() -> None:
    values = {"2020-01-01": 2, "2021-01-01": 4, "2022-01-01": 6}
    uprating = {"parameter": "self", "from": "2020-01-01", "to": "2021-01-01"}
    projected = _projections(_tree(values, {**uprating, "number": 1}), values)
    assert projected == {"2023-01-01": 12}


def test_self_growth_matches_the_ends_of_months() -> None:
    values = {"2023-01-31": 1, "2023-02-28": 2}
    uprating = {
        "parameter": "self",
        "from": "2023-01-31",
        "interval": "month",
        "number": 1,
    }
    assert _projections(_tree(values, uprating), values) == {"2023-03-28": 4}


def test_self_growth_keeps_the_sign_of_an_odd_root() -> None:
    values = {"2020-01-01": 1, "2023-01-01": -8}
    uprating = {"parameter": "self", "from": "2020-01-01", "number": 2}
    assert _projections(_tree(values, uprating), values) == {
        "2024-01-01": 16,
        "2025-01-01": -32,
    }


def test_self_growth_keeps_a_finite_ratio_finite() -> None:
    values = {
        "2020-01-01": 7.458340731200208e-155,
        "2022-01-01": 1.3407807929942597e154,
    }
    uprating = {"parameter": "self", "from": "2020-01-01", "number": 1}
    projected = _projections(_tree(values, uprating), values)
    assert projected == {"2023-01-01": 1.7976931348623157e308}


@pytest.mark.parametrize(
    ("last", "options", "message"),
    [
        (-4, {"from": "2020-01-01"}, "no constant growth turns 1 into -4"),
        (4, {"from": "2020-07-01"}, "isn't a whole number of years"),
        (4, {"from": "2022-01-01"}, "isn't a whole number of years"),
        (4, {"number": True}, "`number` must be a whole number"),
        (4, {"number": 1.5}, "`number` must be a whole number"),
        (4, {"number": -1}, "`number` must be a whole number"),
    ],
)
def test_self_growth_rejects_what_it_cannot_compound(
    last: int, options: dict, message: str
) -> None:
    values = {"2020-01-01": 1, "2022-01-01": last}
    with pytest.raises(ValueError, match=message):
        uprate_parameters(_tree(values, {"parameter": "self", **options}))


@pytest.mark.parametrize(
    ("cadence", "last", "index", "enactment"),
    [
        pytest.param(
            {"start": "2002-02-10", "end": "2003-02-10", "enactment": "2003-04-01"},
            "2006-04-01",
            {"2006-02-10": 100, "2007-02-07": 110, "2007-02-10": 125},
            "2007-04-01",
            id="tenth-of-february",
        ),
        pytest.param(
            {"start": "2003-01-01", "end": "2003-02-28", "enactment": "2003-03-29"},
            "2004-02-28",
            {"2004-01-01": 100, "2004-02-28": 125, "2004-02-29": 150},
            "2004-03-29",
            id="end-in-a-leap-year",
        ),
        pytest.param(
            {"start": "2004-02-28", "end": "2005-03-01", "enactment": "2005-03-02"},
            "2006-03-01",
            {"2005-02-28": 100, "2006-03-01": 125},
            "2006-03-02",
            id="start-in-a-leap-year",
        ),
        pytest.param(
            {"start": "2003-02-28", "end": "2004-02-29", "enactment": "2004-07-01"},
            "2004-07-01",
            {"2004-02-28": 100, "2004-02-29": 125, "2008-02-29": 125},
            "2005-07-01",
            id="leap-day-in-a-common-year",
        ),
    ],
)
def test_yearly_cadence_reads_the_configured_month_and_day(
    cadence: dict, last: str, index: dict, enactment: str
) -> None:
    values = {last: 100}
    root = _tree(values, {"at_defined_interval": cadence}, index)
    assert _projections(root, values)[enactment] == 125


@pytest.mark.parametrize("rerun", [False, True])
def test_cadence_grows_from_the_exact_rounded_amount(*, rerun: bool) -> None:
    # A flat index keeps four thirds. The float for four thirds is above the
    # exact multiple, so rounding it up again would give five thirds.
    cadence = {"start": "2026-05-01", "end": "2027-05-01", "enactment": "2027-07-01"}
    uprating = {
        "at_defined_interval": cadence,
        "rounding": {"type": "upwards", "interval": 0.3333333333333333},
    }
    values = {"2026-07-01": 0.4}
    index: dict[str, float] = {"2026-05-01": 100, "2027-05-01": 320}
    if not rerun:
        index["2028-05-01"] = 320
    root = _tree(values, uprating, index)
    if rerun:
        root = uprate_parameters(root).clone()
        get_parameter(root, "index").update(start=Instant((2028, 5, 1)), value=320)
    assert _projections(root, values) == {
        "2027-07-01": 1.3333333333333333,
        "2028-07-01": 1.3333333333333333,
    }


def test_monthly_cadence_reaches_the_last_window_the_index_covers() -> None:
    cadence = {
        "start": "2020-01-12",
        "end": "2020-02-12",
        "enactment": "2020-04-06",
        "interval": "month",
    }
    index: dict[str, float] = {
        "2019-01-01": 100,
        "2020-05-01": 110,
        "2020-05-15": 121,
        "2020-06-01": 133,
    }
    values = {"2020-01-06": 100}
    projected = _projections(
        _tree(values, {"at_defined_interval": cadence}, index), values
    )
    # The window that ends on 12 May takes effect on 6 July.
    assert max(projected) == "2020-07-06"
    assert projected["2020-07-06"] == pytest.approx(110)


def test_cadence_grows_from_a_projection_somebody_replaced() -> None:
    cadence = {"start": "2015-10-01", "end": "2016-10-01", "enactment": "2017-04-01"}
    index: dict[str, float] = {"2015-10-01": 2, "2016-10-01": 3}
    uprating = {"at_defined_interval": cadence, "rounding": 0.01}
    root = uprate_parameters(_tree({"2016-04-01": 2}, uprating, index))
    get_parameter(root, "amount").values_list[0].value = 50
    get_parameter(root, "index").update(start=Instant((2017, 10, 1)), value=6)
    uprate_parameters(root)
    assert get_parameter(root, "amount")("2018-04-01") == 100
