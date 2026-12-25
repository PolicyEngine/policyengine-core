"""The forms of uprating metadata that core read before the four-part structure.

``tests/fixtures/todays_uprating_forms.json`` holds one parameter for each form
and each rounding type, with the values that core gave it at the revision the
file names.
"""

import json
import re
from pathlib import Path

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    interpolate_parameters,
    uprate_parameters,
)
from policyengine_core.parameters.growth import ParameterDependencies
from policyengine_core.parameters.operations.uprate_parameters import (
    normalize_uprating_metadata,
)

FORMS = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "todays_uprating_forms.json").read_text()
)


TO_ONES = {"type": "nearest", "interval": 1}

GROW_AT_OWN_RATE = "policyengine_core.parameters.calculations:grow_at_own_rate"


def grown_values(metadata, values, index_values):
    """Return the values that growth adds to a parameter, by date."""
    amount = Parameter("amount", {"values": values, "metadata": metadata})
    root = ParameterNode(data={"index": {"values": index_values}})
    root.add_child("amount", amount)
    uprate_parameters(root)
    return {
        entry.instant_str: entry.value
        for entry in reversed(amount.values_list)
        if entry.instant_str not in values
    }


@pytest.mark.parametrize(
    "form", FORMS["cases"], ids=[form["name"] for form in FORMS["cases"]]
)
def test_todays_uprating_forms_give_the_same_values(form):
    grown = grown_values({"uprating": form["uprating"]}, form["values"], FORMS["index"])

    # The text tells a whole number from a float, and 0.0 from -0.0.
    assert json.dumps(grown) == json.dumps(form["grown"])


@pytest.mark.parametrize(
    "uprating",
    [
        "index",
        {"parameter": "index"},
        {"index": {"parameter": "index"}},
        {"index": {"parameter": "index"}, "grow_from": {"base": {"period": 2020}}},
    ],
    ids=["a path", "a mapping", "the structure", "a base"],
)
def test_parameter_that_ended_needs_no_later_index_value(uprating):
    values = {"2019-01-01": 0.05, "2022-01-01": None}

    grown = grown_values(
        {"uprating": uprating}, values, {"2016-12-31": 0, "2032-10-01": 1}
    )

    assert grown == {}


@pytest.mark.parametrize(
    "uprating",
    ["index", {"parameter": "index"}, {"parameter": "index", "rounding": TO_ONES}],
    ids=["a plain path", "an older form", "an older form with rounding"],
)
def test_zero_index_is_refused_with_the_parameters_name(uprating):
    with pytest.raises(ValueError, match="from a zero index") as refusal:
        grown_values(
            {"uprating": uprating},
            {"2024-01-01": 5},
            {"2024-01-01": 0, "2025-01-01": 1},
        )

    assert "Failed to uprate amount" in str(refusal.value)


#: Growth of 100 in 2020 and 140 in 2024 with the years between interpolated: what the
#: uprating block says, and the values from 2025 on.
INTERPOLATED = {
    "its own last rate": (
        {"parameter": "self", "number": 2},
        {"2025-01-01": 150.76923076923077, "2026-01-01": 162.36686390532546},
    ),
    "its own last rate, as text": (
        "self",
        {"2025-01-01": 150.76923076923077, "2026-01-01": 162.36686390532546},
    ),
    "a base between law values, in the older form": (
        {"parameter": "index", "base": {"period": 2022}, "rounding": TO_ONES},
        {"2025-01-01": 144.0},
    ),
    "a base between law values": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2022}},
            "rounding": {**TO_ONES, "applies_to": "increase"},
        },
        {"2025-01-01": 144.0},
    ),
    "a stated amount between law values": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2022, "value": 120}},
            "rounding": {**TO_ONES, "applies_to": "increase"},
        },
        {"2025-01-01": 144.0},
    ),
}


@pytest.mark.parametrize(
    ("uprating", "expected"), INTERPOLATED.values(), ids=INTERPOLATED.keys()
)
def test_growth_reads_interpolated_values(uprating, expected):
    metadata = {"interpolation": {"interval": "year"}, "uprating": uprating}
    values = {"2020-01-01": 100, "2024-01-01": 140}
    amount = Parameter("amount", {"values": values, "metadata": metadata})
    index = {
        "2020-01-01": 100,
        "2022-01-01": 110,
        "2024-01-01": 121,
        "2025-01-01": 132,
    }
    root = ParameterNode(data={"index": {"values": index}})
    root.add_child("amount", amount)

    uprate_parameters(interpolate_parameters(root))

    grown = {
        entry.instant_str: entry.value
        for entry in reversed(amount.values_list)
        if "2024-01-01" < entry.instant_str < "2027-01-01"
    }
    assert grown == pytest.approx(expected, rel=1e-12)


#: An index that rises on its own dates, one of them in the middle of a year.
RISING = {
    "2024-01-01": 100,
    "2025-01-01": 125,
    "2025-07-01": 150,
    "2026-01-01": 200,
    "2027-01-01": 250,
}
#: An index that falls below its first value and rises again.
FALLING = {
    "2024-01-01": 100,
    "2025-01-01": 125,
    "2026-01-01": 50,
    "2027-01-01": 75,
}
TO_TENS = {"type": "nearest", "interval": 10}
BASE_2024 = {"base": {"period": 2024}}

#: Each choice of each part: the rule without its index, the parameter's law values,
#: the index, and the values that growth adds.
PARTS = {
    "index: its own dates": (
        {},
        {"2024-01-01": 50},
        RISING,
        {
            "2025-01-01": 62.5,
            "2025-07-01": 75.0,
            "2026-01-01": 100.0,
            "2027-01-01": 125.0,
        },
    ),
    "index.read: the system's reading day": (
        {"index": {"read": {}}},
        {"2024-01-01": 50},
        RISING,
        {"2025-01-01": 62.5, "2026-01-01": 100.0, "2027-01-01": 125.0},
    ),
    "index.read: month and day": (
        {"index": {"read": {"month": 7, "day": 1}}},
        {"2024-01-01": 50},
        RISING,
        {"2025-01-01": 75.0, "2026-01-01": 100.0, "2027-01-01": 125.0},
    ),
    "index.read: years_before": (
        {"index": {"read": {"years_before": 1}}},
        {"2025-01-01": 50},
        RISING,
        {"2026-01-01": 62.5, "2027-01-01": 100.0},
    ),
    "index.read: between two law values of one year": (
        {"index": {"read": {}}},
        {"2024-01-01": 40, "2024-10-01": 50},
        RISING,
        {"2025-01-01": 62.5, "2026-01-01": 100.0, "2027-01-01": 125.0},
    ),
    "index.values_start": (
        {"index": {"read": {}, "values_start": {"month": 4, "day": 6}}},
        {"2024-04-06": 50},
        RISING,
        {"2025-04-06": 62.5, "2026-04-06": 100.0, "2027-04-06": 125.0},
    ),
    "index.values_start: to the last year whose reading day the index reaches": (
        {
            "index": {
                "read": {"month": 7, "day": 1, "years_before": 1},
                "values_start": {"month": 4, "day": 6},
            }
        },
        {"2025-04-06": 50},
        RISING,
        {"2026-04-06": 75.0, "2027-04-06": 100.0},
    ),
    "grow_from: previous_value": (
        {"grow_from": "previous_value", "rounding": TO_TENS},
        {"2024-01-01": 50},
        RISING,
        {"2025-01-01": 60, "2025-07-01": 80, "2026-01-01": 100, "2027-01-01": 130},
    ),
    "grow_from: previous_rounded_value": (
        {"grow_from": "previous_rounded_value", "rounding": TO_TENS},
        {"2024-01-01": 50},
        RISING,
        {"2025-01-01": 60, "2025-07-01": 70, "2026-01-01": 90, "2027-01-01": 110},
    ),
    "grow_from.base: an earlier year's own amount": (
        {"grow_from": BASE_2024},
        {"2024-01-01": 40, "2026-01-01": 90},
        RISING,
        {"2027-01-01": 100.0},
    ),
    "grow_from.base: a stated amount": (
        {"grow_from": {"base": {"period": 2025, "value": 50}}},
        {"2024-01-01": 50},
        RISING,
        {
            "2025-01-01": 50.0,
            "2025-07-01": 60.0,
            "2026-01-01": 80.0,
            "2027-01-01": 100.0,
        },
    ),
    "grow_from.base: a date": (
        {"grow_from": {"base": {"period": "2025-07-01"}}},
        {"2024-01-01": 30},
        RISING,
        {"2026-01-01": 40.0, "2027-01-01": 50.0},
    ),
    "grow_from.base: first_year": (
        {"grow_from": {"base": {"period": 2024, "first_year": 2026}}},
        {"2024-01-01": 50},
        RISING,
        {"2026-01-01": 100.0, "2027-01-01": 125.0},
    ),
    "rounding: nearest, a half up": (
        {"rounding": {**TO_TENS, "halves": "up"}},
        {"2024-01-01": 50},
        RISING,
        {"2025-01-01": 60, "2025-07-01": 80, "2026-01-01": 100, "2027-01-01": 130},
    ),
    "rounding: nearest, a half to even": (
        {"rounding": {**TO_TENS, "halves": "even"}},
        {"2024-01-01": 50},
        RISING,
        {"2025-01-01": 60, "2025-07-01": 80, "2026-01-01": 100, "2027-01-01": 120},
    ),
    "rounding: upwards": (
        {"rounding": {"type": "upwards", "interval": 10}},
        {"2024-01-01": 50},
        RISING,
        {
            "2025-01-01": 70.0,
            "2025-07-01": 80.0,
            "2026-01-01": 100.0,
            "2027-01-01": 130.0,
        },
    ),
    "rounding: downwards": (
        {"rounding": {"type": "downwards", "interval": 10}},
        {"2024-01-01": 50},
        RISING,
        {
            "2025-01-01": 60.0,
            "2025-07-01": 70.0,
            "2026-01-01": 100.0,
            "2027-01-01": 120.0,
        },
    ),
    "rounding: a fraction of a unit, exactly": (
        # A float product, 0.7 * 1.5 / 0.05, is a little under 21 and gives 1.0.
        {"rounding": {"type": "downwards", "interval": 0.05}},
        {"2024-01-01": 0.7},
        {"2024-01-01": 100, "2025-01-01": 150},
        {"2025-01-01": 1.05},
    ),
    "rounding.applies_to: amount": (
        {"grow_from": BASE_2024, "rounding": {**TO_TENS, "applies_to": "amount"}},
        {"2024-01-01": 52},
        RISING,
        {"2025-01-01": 70, "2025-07-01": 80, "2026-01-01": 100, "2027-01-01": 130},
    ),
    "rounding.applies_to: increase": (
        {"grow_from": BASE_2024, "rounding": {**TO_TENS, "applies_to": "increase"}},
        {"2024-01-01": 52},
        RISING,
        {
            "2025-01-01": 62.0,
            "2025-07-01": 82.0,
            "2026-01-01": 102.0,
            "2027-01-01": 132.0,
        },
    ),
    "limits: none": (
        {},
        {"2024-01-01": 50},
        FALLING,
        {"2025-01-01": 62.5, "2026-01-01": 25.0, "2027-01-01": 37.5},
    ),
    "limits.minimum: previous_value": (
        {"limits": {"minimum": "previous_value"}},
        {"2024-01-01": 50},
        FALLING,
        {"2025-01-01": 62.5, "2026-01-01": 62.5, "2027-01-01": 62.5},
    ),
    "limits.minimum: base": (
        {"grow_from": BASE_2024, "limits": {"minimum": "base"}},
        {"2024-01-01": 50},
        FALLING,
        {"2025-01-01": 62.5, "2026-01-01": 50.0, "2027-01-01": 50.0},
    ),
    "limits.minimum: after rounding": (
        {
            "grow_from": BASE_2024,
            "rounding": {"type": "downwards", "interval": 20},
            "limits": {"minimum": "base"},
        },
        {"2024-01-01": 50},
        RISING,
        {
            "2025-01-01": 60.0,
            "2025-07-01": 60.0,
            "2026-01-01": 100.0,
            "2027-01-01": 120.0,
        },
    ),
}


@pytest.mark.parametrize(
    ("rule", "values", "index_values", "expected"), PARTS.values(), ids=PARTS.keys()
)
def test_uprating_parts(rule, values, index_values, expected):
    metadata = {**rule, "index": {"parameter": "index", **rule.get("index", {})}}

    grown = grown_values({"uprating": metadata}, values, index_values)

    # The text tells a whole number from a float.
    assert json.dumps(grown) == json.dumps(expected)


#: Blocks that core refuses, and what the error says about each.
REFUSED = {
    "an unknown key": (
        {"index": {"parameter": "index"}, "round_to": 5},
        r"`uprating` takes only `index`, .*, not `round_to`",
    ),
    "an unknown key in one of today's forms": (
        {"parameter": "index", "round_to": 5},
        r"it doesn't take `round_to`",
    ),
    "a key of today's beside the structure": (
        {"index": {"parameter": "index"}, "start_instant": "2024-01-01"},
        r"it doesn't take `index`",
    ),
    "an unknown key in a part": (
        {"index": {"parameter": "index", "lag": 1}},
        r"`index` takes only `parameter`, `read`, `values_start`, not `lag`",
    ),
    "no index": (
        {"rounding": TO_TENS},
        r"`index.parameter` names no index",
    ),
    "current law, which only a reform value has": (
        {"index": {"parameter": "current_law"}},
        r"`index.parameter` names no index",
    ),
    "a choice that doesn't exist": (
        {"index": {"parameter": "index"}, "grow_from": "last_value"},
        r"`grow_from` 'last_value' isn't one of",
    ),
    "a day some years don't have": (
        {"index": {"parameter": "index", "read": {"month": 2, "day": 29}}},
        r"`index.read` isn't a day of every year: month 2, day 29",
    ),
    "values_start without read": (
        {"index": {"parameter": "index", "values_start": {"month": 4, "day": 6}}},
        r"`index.values_start` needs `index.read`",
    ),
    "halves with another type": (
        {
            "index": {"parameter": "index"},
            "rounding": {"type": "upwards", "interval": 5, "halves": "even"},
        },
        r"`rounding.halves` goes with `nearest`, not `upwards`",
    ),
    "an interval alone": (
        {"index": {"parameter": "index"}, "rounding": {"interval": 5}},
        r"`rounding` needs both `type` and `interval`",
    ),
    "an interval of zero": (
        {"index": {"parameter": "index"}, "rounding": {**TO_TENS, "interval": 0}},
        r"`rounding.interval` 0 isn't a positive number",
    ),
    "an increase without a base": (
        {
            "index": {"parameter": "index"},
            "rounding": {**TO_TENS, "applies_to": "increase"},
        },
        r"`rounding.applies_to: increase` needs `grow_from.base`",
    ),
    "a minimum of the base without a base": (
        {"index": {"parameter": "index"}, "limits": {"minimum": "base"}},
        r"`limits.minimum: base` needs `grow_from.base`",
    ),
    "a base without a period": (
        {"index": {"parameter": "index"}, "grow_from": {"base": {"value": 50}}},
        r"`grow_from.base` has no `period`",
    ),
    "a first year before the base": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2025, "first_year": 2025}},
        },
        r"`grow_from.base.period` 2025 isn't before the first year grown",
    ),
    "a base amount that isn't the parameter's": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2024, "value": 51}},
        },
        r"51",
    ),
}


@pytest.mark.parametrize(("metadata", "message"), REFUSED.values(), ids=REFUSED.keys())
def test_uprating_block_is_refused(metadata, message):
    with pytest.raises(ValueError, match=message) as refusal:
        grown_values({"uprating": metadata}, {"2024-01-01": 50}, RISING)

    assert "Failed to uprate amount" in str(refusal.value)


#: A rule in the structure, and the mapping with today's keys that gives its values.
TODAYS_MAPPINGS = {
    "the last value": (
        {"rounding": {**TO_TENS, "halves": "even"}},
        {"rounding": TO_TENS},
    ),
    "a base amount": (
        {
            "grow_from": {"base": {"period": 2024, "value": 50}},
            "rounding": {**TO_TENS, "applies_to": "increase"},
            "limits": {"minimum": "base"},
        },
        {
            "base": {"period": 2024, "value": 50, "floor": True},
            "rounding": TO_TENS,
        },
    ),
    "a yearly date": (
        {
            "index": {
                "read": {"month": 1, "day": 1},
                "values_start": {"month": 4, "day": 6},
            },
            "grow_from": "previous_rounded_value",
        },
        {
            "at_defined_interval": {
                "start": "0001-01-01",
                "end": "0002-01-01",
                "enactment": "0002-04-06",
            }
        },
    ),
}


@pytest.mark.parametrize(
    ("rule", "todays"), TODAYS_MAPPINGS.values(), ids=TODAYS_MAPPINGS.keys()
)
def test_normalized_structure_is_todays_mapping(rule, todays):
    index = {"parameter": "index", **rule.get("index", {})}
    structure = {**rule, "index": index}
    values = {"2024-01-01": 50, "2024-04-06": 50}

    mapping = normalize_uprating_metadata(structure)

    assert mapping == {"parameter": "index", **todays}
    assert grown_values({"uprating": mapping}, values, RISING) == grown_values(
        {"uprating": structure}, values, RISING
    )


def yearly_on(month: int, day: int) -> dict:
    """Return a rule that reads its index on this day for a value from 1 January."""
    read = {"month": month, "day": day, "years_before": 1}
    return {
        "index": {
            "parameter": "index",
            "read": read,
            "values_start": {"month": 1, "day": 1},
        },
        "grow_from": "previous_rounded_value",
    }


#: Rules that no mapping with today's keys gives, and what the error says about each.
NOT_IN_TODAYS_KEYS = {
    "a half that goes up": (
        {"index": {"parameter": "index"}, "rounding": TO_TENS},
        "rounded to the nearest with a half up",
    ),
    "a reading day at the end of February": (
        yearly_on(2, 28),
        "months between its dates have different lengths",
    ),
    "a reading day at the end of a short month": (
        yearly_on(9, 30),
        "months between its dates have different lengths",
    ),
    "a minimum of an amount below 0": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2024, "value": -5}},
            "limits": {"minimum": "base"},
        },
        "a minimum of a base amount below 0",
    ),
    "a minimum of an amount that the rule doesn't state": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2024}},
            "limits": {"minimum": "base"},
        },
        "a minimum of a base amount that it doesn't give",
    ),
    # `start_instant` would grow the values between two law values too.
    "a rounded amount from a base": (
        {
            "index": {"parameter": "index"},
            "grow_from": {"base": {"period": 2024}},
            "rounding": {"type": "downwards", "interval": 10},
        },
        "a rounded amount grown from a base amount",
    ),
}


@pytest.mark.parametrize(
    ("structure", "message"), NOT_IN_TODAYS_KEYS.values(), ids=NOT_IN_TODAYS_KEYS.keys()
)
def test_structure_that_todays_forms_cannot_state_is_refused(structure, message):
    with pytest.raises(ValueError, match=message):
        normalize_uprating_metadata(structure)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ("self", "no value on 2023-01-01, from which its own rate is measured"),
        (
            {"parameter": "self", "from": "2024-01-01", "to": "2020-01-01"},
            "no value on 2020-01-01, to which its own rate is measured",
        ),
        (
            {"parameter": "self", "from": "2024-01-01", "to": "2024-07-01"},
            "`from` 2024-01-01 and `to` 2024-07-01 are in one year",
        ),
        (
            {"parameter": "self", "from": "2024-01-01", "to": "2025-01-01"}
            | {"number": "5"},
            "`number` '5' isn't a whole number",
        ),
    ],
    ids=["one value", "no value to measure to", "one year", "a number as text"],
)
def test_older_growth_at_its_own_rate_that_cannot_be_is_refused(metadata, message):
    with pytest.raises(ValueError, match=re.escape(message)) as refusal:
        grown_values({"uprating": metadata}, {"2024-01-01": 50}, RISING)

    assert "Failed to uprate amount" in str(refusal.value)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"uprating": "folder"}, "folder is not a parameter"),
        ({"uprating": {"parameter": "folder"}}, "folder is not a parameter"),
        ({"uprating": {"index": {"parameter": "scale"}}}, "scale is not a parameter"),
        (
            {"calculated": {"function": GROW_AT_OWN_RATE, "inputs": ["folder"]}},
            "folder is not a parameter",
        ),
    ],
    ids=["a plain path", "an older form", "the four parts", "a function's input"],
)
def test_index_that_is_not_a_parameter_is_refused(metadata, message):
    root = ParameterNode(
        data={
            "folder": {"index": {"values": RISING}},
            "scale": {"brackets": [{"threshold": RISING, "amount": RISING}]},
            "amount": {"values": {"2024-01-01": 5}, "metadata": metadata},
        }
    )

    for read in (uprate_parameters, ParameterDependencies):
        with pytest.raises(ValueError, match=message) as refusal:
            read(root)
        assert "amount" in str(refusal.value)
