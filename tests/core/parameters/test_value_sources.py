"""Where each dated value of a parameter comes from.

``Parameter.update`` writes the law's values until a reform is applied to the
tree, and a reform's from then on. A parameter keeps both: ``stated_values``
gives the law's own, and ``reform_values`` the changes a reform made.
"""

from __future__ import annotations

import pickle
from typing import Any

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterAtInstant,
    ParameterChange,
    ParameterNode,
    ValueSource,
    interpolate_parameters,
    uprate_parameters,
)
from policyengine_core.parameters._reform_record import record_writes_as_reform
from policyengine_core.parameters.operations.uprate_parameters import _Projection
from policyengine_core.periods import instant
from tests.fixtures.simulation_copy import load_pickle

LAW = ValueSource.LAW
REFORM = ValueSource.REFORM
CALCULATED = ValueSource.CALCULATED


def tree_that_grows() -> Any:
    """Return a grown tree in which an amount follows an index that doubles."""
    return uprate_parameters(
        ParameterNode(
            data={
                "index": {"2020-01-01": 1, "2021-01-01": 2, "2022-01-01": 4},
                "amount": {
                    "values": {"2020-01-01": 100},
                    "metadata": {"uprating": "index"},
                },
            }
        )
    )


def reformed_tree() -> Any:
    """Return a grown tree whose writes are a reform's from now on."""
    tree = tree_that_grows()
    record_writes_as_reform(tree)
    return tree


def dates_values_and_sources(
    values: list[ParameterAtInstant],
) -> list[tuple[str, object, ValueSource]]:
    return [(value.instant_str, value.value, value.source) for value in values]


def test_values_read_from_data_are_the_laws():
    parameter = Parameter("rate", {"2020-01-01": 1, "2021-01-01": 2})

    assert dates_values_and_sources(parameter.values_list) == [
        ("2021-01-01", 2, LAW),
        ("2020-01-01", 1, LAW),
    ]
    assert parameter.stated_values == parameter.values_list
    assert parameter.values_before_steps is parameter.values_list
    assert parameter.reform_values == ()


def test_grown_and_interpolated_values_are_calculated():
    grown = tree_that_grows().amount
    interpolated: Any = interpolate_parameters(
        ParameterNode(
            data={
                "amount": {
                    "values": {"2020-01-01": 10, "2022-01-01": 30},
                    "metadata": {"interpolation": {"interval": "year"}},
                }
            }
        )
    )

    assert dates_values_and_sources(grown.values_list) == [
        ("2022-01-01", 400, CALCULATED),
        ("2021-01-01", 200, CALCULATED),
        ("2020-01-01", 100, LAW),
    ]
    assert dates_values_and_sources(interpolated.amount.values_list) == [
        ("2022-01-01", 30, LAW),
        ("2021-01-01", 20, CALCULATED),
        ("2020-01-01", 10, LAW),
    ]
    assert [value.value for value in grown.stated_values] == [100]
    assert [value.value for value in interpolated.amount.stated_values] == [30, 10]


def test_reform_range_gives_back_the_value_with_its_source():
    """After a reform's range, the law's value applies again as it did before."""
    amount = reformed_tree().amount

    amount.update(start=instant("2021-07-01"), stop=instant("2022-06-30"), value=5)

    assert dates_values_and_sources(amount.values_list) == [
        ("2022-07-01", 400, CALCULATED),
        ("2021-07-01", 5, REFORM),
        ("2021-01-01", 200, CALCULATED),
        ("2020-01-01", 100, LAW),
    ]
    assert amount.reform_values == (
        ParameterChange("amount", "2021-07-01", "2022-06-30", value=5),
    )
    assert [value.value for value in amount.stated_values] == [100]


def test_the_last_applied_of_two_overlapping_changes_applies():
    amount = reformed_tree().amount

    amount.update(start="2021-01-01", value=5)
    amount.update(period="year:2021:1", value=6)
    amount.update(period="month:2021-06:1", value=7)

    assert [
        amount(date)
        for date in ("2020-12-31", "2021-01-01", "2021-06-30", "2021-07-01")
    ] == [100, 6, 7, 6]
    # A change with no end date stays as it is on every later day.
    assert amount("2022-01-01") == amount("2090-01-01") == 5
    assert [(change.start, change.end) for change in amount.reform_values] == [
        ("2021-01-01", None),
        ("2021-01-01", "2021-12-31"),
        ("2021-06-01", "2021-06-30"),
    ]


def test_change_for_all_time_and_removal():
    amount = reformed_tree().amount

    amount.update(value=5)
    amount.update(period="year:2021:1")

    assert amount("1990-01-01") == 5
    assert amount("2021-06-01") is None
    assert amount("2022-01-01") == 5
    assert amount.reform_values == (
        ParameterChange("amount", "0000-01-01", value=5),
        ParameterChange("amount", "2021-01-01", "2021-12-31", value=None),
    )


def test_update_that_removes_what_follows_is_the_laws():
    """``remove_after`` restates the law, from which the parameter grows."""
    amount = reformed_tree().amount

    amount.update(start="2021-01-01", value=300, remove_after=True)

    assert dates_values_and_sources(amount.values_list) == [
        ("2021-01-01", 300, LAW),
        ("2020-01-01", 100, LAW),
    ]
    assert amount.reform_values == ()


def test_assigning_the_list_makes_its_values_the_laws():
    amount = reformed_tree().amount
    amount.update(start="2021-01-01", value=5)

    amount.values_list = [ParameterAtInstant("amount", "2020-01-01", {"value": 8})]

    assert amount("2022-01-01") == 8
    assert amount.reform_values == ()
    assert [value.value for value in amount.stated_values] == [8]


def test_changing_a_reforms_value_in_place_is_recorded_as_a_change():
    """What the record says must be what the parameter reads."""
    amount = reformed_tree().amount
    amount.update(start="2021-01-01", value=5)

    amount.values_list[0].value = 9

    assert amount("2021-01-01") == 9
    assert amount.reform_values == (
        ParameterChange("amount", "2021-01-01", value=5),
        ParameterChange("amount", "2021-01-01", value=9),
    )
    assert [value.value for value in amount.stated_values] == [100]


def test_assigning_an_equal_list_keeps_the_recorded_changes():
    """A country's own copy of a parameter assigns the values it copied."""
    amount = reformed_tree().amount
    amount.update(start="2021-01-01", value=5)

    copied = object.__new__(type(amount))
    copied.__dict__.update(amount.__dict__)
    copied.values_list = list(amount.values_list)

    assert copied.reform_values == amount.reform_values != ()


def test_changes_to_a_clone_leave_the_original_as_it_is():
    tree = reformed_tree()
    tree.amount.update(start="2021-01-01", value=5)

    tree.clone().amount.update(start="2020-01-01", value=6)

    assert tree.amount("2020-01-01") == 100
    assert [change.value for change in tree.amount.reform_values] == [5]


def test_parameters_from_an_earlier_core_have_the_laws_values():
    """A tree pickled before values had a source holds none."""
    amount = tree_that_grows().amount
    for value in amount.values_list:
        value.__dict__.pop("source", None)

    assert [value.source for value in amount.values_list] == [LAW, LAW, LAW]
    assert not hasattr(object.__new__(Parameter), "values_list")


def test_growth_pickled_by_an_earlier_core_is_calculated():
    """Core 3.50 gave grown values a class of their own, which its pickles name."""
    parameter = Parameter("amount", {"2020-01-01": 100})
    grown_value = _Projection("amount", "2021-01-01", {"value": 200})
    parameter.values_list = [grown_value, *parameter.values_list]

    unpickled = load_pickle(pickle.dumps(parameter))

    assert dates_values_and_sources(unpickled.values_list) == [
        ("2021-01-01", 200, CALCULATED),
        ("2020-01-01", 100, LAW),
    ]
    assert [value.value for value in unpickled.stated_values] == [100]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("", "2020-01-01"), "needs a parameter's path"),
        (("rate", "2020"), "must be a full date"),
        (("rate", "2020-02-30"), "is no date"),
        (("rate", "2020-01-01", "2020-1-31"), "must be a full date"),
        (
            ("rate", "2020-01-01", "2019-12-31"),
            r"Range rate\[2020-01-01\.2019-12-31\] ends before it starts",
        ),
    ],
)
def test_changes_with_wrong_dates_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        ParameterChange(*arguments, value=1)
