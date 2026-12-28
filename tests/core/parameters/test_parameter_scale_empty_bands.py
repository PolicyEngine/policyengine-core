"""Brackets that a reform, uprating or rounding moves onto one threshold.

The scale keeps every bracket in its place, and the one that applies there comes
last: the one whose threshold was higher when the scale was built.
"""

import math
import pickle
from itertools import permutations
from typing import Any

import numpy as np
import pytest

# The smoke job collects tests without the dev dependencies.
pytest.importorskip("hypothesis")
from hypothesis import given
from hypothesis import strategies as st

from policyengine_core.country_template import Simulation
from policyengine_core.parameters import (
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
    uprate_parameters,
)
from policyengine_core.periods import Instant, Period
from policyengine_core.reforms import Reform
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE
from tests.fixtures.simulation_copy import load_pickle

START = "2015-01-01"
DATE = "2026-01-01"
IN_2010 = Instant((2010, 1, 1))
IN_2015 = Instant((2015, 1, 1))
IN_2026 = Instant((2026, 1, 1))
JANUARY_2026 = Period(("month", IN_2026, 1))
KINDS = [("amount", "single_amount"), ("amount", "marginal_amount"), ("rate", None)]
REPEATED = "duplicate threshold 0 in brackets {} and {}"


def history(value: Any) -> dict:
    return value if isinstance(value, dict) else {START: value}


def table(
    *rows: tuple[Any, Any],
    component: str = "rate",
    kind: str | None = None,
    path: Any = "tax.yaml",
) -> Any:
    """Build a scale from thresholds and values, each one number or a history."""
    brackets = [{"threshold": history(t), component: history(v)} for t, v in rows]
    data = {"brackets": brackets, "metadata": {"type": kind}}
    return ParameterScale("tax", data, path)


def move(scale: Any, *moves: tuple[int, float]) -> Any:
    """Give brackets new thresholds from 2026."""
    for index, threshold in moves:
        scale[index].threshold.update(start=DATE, value=threshold)
    return scale


def rows_of(scale: Any, instant: Instant = IN_2026) -> list[tuple[float, float]]:
    at_date = scale(instant)
    values = at_date.rates if hasattr(at_date, "rates") else at_date.amounts
    return list(zip(at_date.thresholds, values, strict=True))


def tax(scale: Any, base: float) -> float:
    return scale(IN_2026).calc(np.array([base]))[0]


def test_zero_basic_rate_limit():
    scale = table((0, 0.2), (37_700, 0.4), (125_140, 0.45))
    move(scale, (1, 0))
    # Code that reads the second threshold or the third rate still finds it there.
    assert rows_of(scale) == [(0, 0.2), (0, 0.4), (125_140, 0.45)]
    assert tax(scale, 37_430) == pytest.approx(14_972)  # 40% of 37,430
    assert rows_of(scale, IN_2015) == [(0, 0.2), (37_700, 0.4), (125_140, 0.45)]


def test_no_stamp_duty_nil_rate_band():
    scale = move(table((0, 0), (125_000, 0.02), (250_000, 0.05)), (1, 0))
    assert tax(scale, 300_000) == pytest.approx(7_500)  # 2% of 250,000 + 5% of 50,000


@pytest.mark.parametrize("target", [0, 50, 80])
@pytest.mark.parametrize("listed", list(permutations([0, 50, 80])))
def test_three_brackets_meet_in_any_file_order(listed, target):
    rate = {0: 0.2, 50: 0.4, 80: 0.5}
    scale = table(*[(threshold, rate[threshold]) for threshold in listed])
    move(scale, *[(i, target) for i in range(3)])
    assert rows_of(scale) == [(target, 0.2), (target, 0.4), (target, 0.5)]
    assert tax(scale, target + 100) == pytest.approx(50)  # 50% of 100


def test_file_that_lists_its_highest_bracket_first():
    # A credit of 200% for five stars, 150% for four and 100% for three.
    scale = table(
        (5, 2.0), (4, 1.5), (3, 1.0), component="amount", kind="single_amount"
    )
    assert tax(move(scale, (0, 4)), 4) == pytest.approx(2)


def test_order_comes_from_the_file_on_that_date():
    # The file swaps the two brackets' order in 2026.
    scale = table(({START: 0, DATE: 90}, 0.2), (50, 0.4))
    assert rows_of(move(scale, (0, 50))) == [(50, 0.4), (50, 0.2)]


def test_first_loaded_threshold_orders_earlier_dates():
    scale = table((80, 0.4), (0, 0.2))
    for index in range(2):
        for parameter in (scale[index].threshold, scale[index].rate):
            parameter.update(period="year:2010:5", value=parameter(IN_2015))
    scale[0].threshold.update(period="2010", value=0)
    assert rows_of(scale, IN_2010) == [(0, 0.2), (0, 0.4)]


def test_scale_built_in_code():
    assert rows_of(table((0, 0.2), (0, 0.4), path=None)) == [(0, 0.2), (0, 0.4)]
    scale = move(table((80, 0.4), (0, 0.2), path=None), (0, 0))
    assert rows_of(scale) == [(0, 0.2), (0, 0.4)]


def test_each_rate_keeps_its_base():
    brackets = [
        {"threshold": {START: 0}, "rate": {START: 0.2}, "base": {START: 2}},
        {"threshold": {START: 50}, "rate": {START: 0.4}, "base": {START: 0.5}},
    ]
    scale = move(ParameterScale("tax", {"brackets": brackets}, "tax.yaml"), (1, 0))
    assert rows_of(scale) == [(0, 0.4), (0, 0.2)]  # 20% of twice, 40% of half.


@pytest.mark.parametrize("threshold", [0, -math.inf])
@pytest.mark.parametrize("lowest_first", [True, False])
@pytest.mark.parametrize(
    ("kind", "paid"), [("single_amount", 7), ("marginal_amount", 10)]
)
def test_amounts(kind, paid, lowest_first, threshold):
    rows = [(threshold, 3), (50, 7)] if lowest_first else [(50, 7), (threshold, 3)]
    scale = table(*rows, component="amount", kind=kind)
    move(scale, (rows.index((50, 7)), threshold))
    assert rows_of(scale) == [(threshold, 3), (threshold, 7)]
    assert tax(scale, 100) == paid  # Marginal amounts add up: 3 + 7.


def test_rates_from_minus_infinity():
    scale = move(table((-math.inf, 0.2), (50, 0.4)), (1, -math.inf))
    assert list(scale(IN_2026).marginal_rates(np.array([0.0]))) == [0.4]


def test_brackets_retired_at_infinity_add_up():
    scale = table((0, 3), (50, 7), (math.inf, 9), component="amount")
    assert rows_of(move(scale, (1, math.inf))) == [(0, 3), (math.inf, 16)]


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
def test_average_rates_cannot_share_a_threshold():
    scale = move(table((0, 0.2), (50, 0.4), component="average_rate"), (1, 0))
    with pytest.raises(ValueError, match=REPEATED.format(0, 1)):
        scale(IN_2026)


def test_closed_band_can_open_again():
    scale = move(table((0, 0.2), (50, 0.4)), (1, 0))
    assert rows_of(scale) == [(0, 0.2), (0, 0.4)]
    assert rows_of(move(scale, (1, 60))) == [(0, 0.2), (60, 0.4)]


@pytest.mark.parametrize("change", ["none", "unrelated", "same values"])
def test_file_that_repeats_a_threshold(change):
    scale = table((0, 0.2), (0, 0.4), (80, 0.5))
    if change == "unrelated":
        scale[2].rate.update(start=DATE, value=0.6)
    if change == "same values":
        for bracket in scale.brackets:
            for parameter in (bracket.threshold, bracket.rate):
                parameter.update(start=DATE, value=parameter(IN_2026))
    with pytest.raises(ValueError, match=REPEATED.format(0, 1)):
        scale(IN_2026)


@pytest.mark.parametrize("kept", [(0, 1), (0, 2), (1, 2)])
def test_any_two_of_three_equal_thresholds_in_a_file(kept):
    scale = table((0, 0.2), (0, 0.4), (0, 0.5))
    (other,) = {0, 1, 2} - set(kept)
    move(scale, (other, 90))
    with pytest.raises(ValueError, match=REPEATED.format(*kept)):
        scale(IN_2026)


def test_reform_moves_a_bracket_between_two_that_the_file_repeats():
    scale = move(table((0, 0.2), (50, 0.4), (0, 0.5)), (1, 0))
    with pytest.raises(ValueError, match=REPEATED.format(0, 2)):
        scale(IN_2026)


def test_file_that_repeats_minus_infinity():
    scale = table((-math.inf, 0.2), (-math.inf, 0.4))
    with pytest.raises(
        ValueError, match="duplicate threshold -inf in brackets 0 and 1"
    ):
        scale(IN_2026)


def test_file_that_repeats_a_threshold_copied_to_earlier_dates():
    scale = table((0, 0.2), (0, 0.4))
    for bracket in scale.brackets:
        for parameter in (bracket.threshold, bracket.rate):
            parameter.update(period="year:2010:5", value=parameter(IN_2015))
    with pytest.raises(ValueError, match=REPEATED.format(0, 1)):
        scale(IN_2010)


def test_file_repeats_a_threshold_only_until_2016():
    scale = move(table((0, 0.2), ({START: 0, "2016-01-01": 50}, 0.4)), (1, 0))
    for copied in (scale, scale.clone(), load_pickle(pickle.dumps(scale))):
        with pytest.raises(ValueError, match=REPEATED.format(0, 1)):
            copied(Instant((2015, 12, 31)))
        assert rows_of(copied) == [(0, 0.2), (0, 0.4)]


def test_file_gives_no_rate_where_thresholds_repeat():
    scale = table((0, 0.2), (0, {START: 0.4, DATE: None}))
    assert rows_of(scale) == [(0, 0.2)]
    scale[1].rate.update(start=DATE, value=0.4)
    assert rows_of(scale) == [(0, 0.2), (0, 0.4)]


@pytest.mark.parametrize("retired", [math.inf, None])
def test_file_retires_both_brackets_that_a_reform_brings_back(retired):
    threshold = {START: 90, "2016-01-01": retired}
    scale = table((0, 0.2), (threshold, 0.4), (threshold, 0.5))
    move(scale, (1, 50), (2, 50))
    assert rows_of(scale) == [(0, 0.2), (50, 0.4), (50, 0.5)]


def new_bracket(threshold: float, rate: float) -> ParameterScaleBracket:
    data = {"threshold": {START: threshold}, "rate": {START: rate}}
    return ParameterScaleBracket("new", data=data)


def test_file_repeat_stays_with_its_brackets_when_one_is_inserted():
    scale = table((0, 0.2), (0, 0.4), (80, 0.5))
    scale.brackets.insert(0, new_bracket(-1, 0.1))
    with pytest.raises(ValueError, match=REPEATED.format(1, 2)):
        scale(IN_2026)


def test_file_repeat_goes_when_one_of_its_brackets_is_deleted():
    scale = table((0, 0.2), (0, 0.4), (80, 0.5))
    del scale.brackets[1]
    assert rows_of(move(scale, (1, 0))) == [(0, 0.2), (0, 0.5)]


def test_new_bracket_at_a_threshold_the_file_has():
    scale = table((0, 0.2), (50, 0.4))
    scale.brackets.append(new_bracket(50, 0.6))
    assert rows_of(scale) == [(0, 0.2), (50, 0.4), (50, 0.6)]
    # Moving the file's bracket down onto a new one leaves the file's on top.
    scale = table((0, 0.2), (50, 0.4))
    scale.brackets.append(new_bracket(30, 0.6))
    assert rows_of(move(scale, (1, 30))) == [(0, 0.2), (30, 0.6), (30, 0.4)]


def test_copy_of_a_bracket_is_a_new_bracket():
    scale = table((0, 0.2), (50, 0.4))
    copied = scale[0].clone()
    copied.threshold.update(start=DATE, value=50)
    copied.rate.update(start=DATE, value=0.6)
    scale.brackets.append(copied)
    assert rows_of(scale) == [(0, 0.2), (50, 0.4), (50, 0.6)]
    move(scale, (2, 0))
    assert rows_of(scale) == [(0, 0.2), (0, 0.6), (50, 0.4)]


def test_scale_pickled_by_an_older_core():
    scale = table((0, 0.2), (50, 0.4), (80, 0.5))
    for bracket in scale.brackets:
        del bracket.loaded_values  # Older versions of Core did not record these.
    old = load_pickle(pickle.dumps(scale))
    assert rows_of(old) == [(0, 0.2), (50, 0.4), (80, 0.5)]
    assert rows_of(move(old, (1, 0))) == [(0, 0.2), (0, 0.4), (80, 0.5)]
    assert rows_of(old.clone()) == [(0, 0.2), (0, 0.4), (80, 0.5)]


def test_thresholds_that_meet_through_uprating_and_rounding():
    rounded = {"parameter": "index", "rounding": {"type": "nearest", "interval": 50}}
    brackets = [
        {
            "threshold": {"values": {START: t}, "metadata": {"uprating": rounded}},
            "rate": {START: r},
        }
        for t, r in ((110, 0.4), (100, 0.2))
    ]
    root = ParameterNode(
        data={
            "index": {"values": {START: 100, DATE: 100.5}},
            "tax": {"brackets": brackets},
        },
        file_path="tax.yaml",
    )
    scale: Any = uprate_parameters(root).children["tax"]
    assert rows_of(scale) == [(100, 0.2), (100, 0.4)]


def test_template_simulation():
    reform = Reform.from_dict(
        {"taxes.social_security_contribution[1].threshold": {DATE: 0}}
    )
    sim = Simulation(
        situation={
            "persons": {"adult": {"salary": {"2026-01": 1000}}},
            "households": {"home": {"parents": ["adult"]}},
        },
        reform=reform,
    )
    # The template's second rate now covers the whole salary, 6% of 1,000.
    paid = np.asarray(sim.calculate("social_security_contribution", JANUARY_2026))
    assert paid[0] == pytest.approx(60)


@given(data=st.data(), kind=st.sampled_from(KINDS))
def test_closed_bands_give_what_hair_wide_bands_give(data, kind):
    thresholds = data.draw(
        st.lists(st.integers(-1_000, 1_000), min_size=2, max_size=6, unique=True)
    )
    size = len(thresholds)
    values = data.draw(st.lists(st.integers(0, 9), min_size=size, max_size=size))
    target = data.draw(st.sampled_from(thresholds))
    others = data.draw(st.sets(st.sampled_from(range(size)), min_size=1))
    meeting = sorted({*others, thresholds.index(target)}, key=thresholds.__getitem__)

    def moved(width: float) -> Any:
        rows = zip(thresholds, values, strict=True)
        scale = table(*rows, component=kind[0], kind=kind[1])
        return move(scale, *[(i, target + n * width) for n, i in enumerate(meeting)])

    closed, open_by_a_hair = moved(0), moved(1e-9)
    assert len(closed(IN_2026).thresholds) == size
    for base in (-2_000.5, target - 0.5, target + 0.5, 2_000.5):
        assert tax(closed, base) == pytest.approx(tax(open_by_a_hair, base), abs=1e-6)
