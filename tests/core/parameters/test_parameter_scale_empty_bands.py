"""Empty bands created by reforms and code-built scales."""

import pickle
from typing import Any

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given
from hypothesis import strategies as st

from policyengine_core.country_template import Simulation
from policyengine_core.parameters import ParameterScale
from policyengine_core.periods import Instant, Period
from policyengine_core.reforms import Reform
from tests.fixtures.simulation_copy import load_pickle

START = "2015-01-01"
DATE = "2026-01-01"
IN_2015 = Instant((2015, 1, 1))
IN_2026 = Instant((2026, 1, 1))
JANUARY_2026 = Period(("month", IN_2026, 1))


def table(*rows, component="rate", kind=None, path: Any = "tax.yaml"):
    brackets = [{"threshold": {START: t}, component: {START: v}} for t, v in rows]
    return ParameterScale(
        "tax", {"brackets": brackets, "metadata": {"type": kind}}, path
    )


def bracket(scale: ParameterScale, index: int) -> Any:
    return scale.brackets[index]


def tax(scale, income):
    return scale(IN_2026).calc(np.array([income]))[0]


def test_zero_basic_rate_limit():
    scale = table((0, 0.2), (37_700, 0.4))
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    assert tax(scale, 37_430) == pytest.approx(14_972)  # 40% of 37,430


def test_no_stamp_duty_nil_rate_band():
    scale = table((0, 0), (125_000, 0.02), (250_000, 0.05))
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    assert tax(scale, 300_000) == pytest.approx(7_500)  # 2% of 250,000 + 5% of 50,000


def test_code_built_table():
    scale = table((0, 0.2), (0, 0.4), path=None)
    assert tax(scale, 100) == pytest.approx(40)  # 40% of 100


@pytest.mark.parametrize(("moving", "target"), [(0, 50), (1, 0)])
def test_either_direction(moving, target):
    scale = table((0, 0.2), (50, 0.4))
    bracket(scale, moving).threshold.update(start=DATE, value=target)
    # The next 100 above the shared threshold all face 40%.
    assert tax(scale, target + 100) == pytest.approx(40)


def test_three_brackets():
    scale = table((0, 0.2), (50, 0.4), (80, 0.5))
    for i in (1, 2):
        bracket(scale, i).threshold.update(start=DATE, value=0)
    assert tax(scale, 100) == pytest.approx(50)  # 50% of 100


def test_last_base():
    scale = ParameterScale(
        "tax",
        {
            "brackets": [
                {"threshold": {START: 0}, "rate": {START: 0.2}, "base": {START: 2}},
                {"threshold": {START: 50}, "rate": {START: 0.4}, "base": {START: 0.5}},
            ]
        },
        "tax.yaml",
    )
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    assert tax(scale, 100) == pytest.approx(20)  # 40% of half of 100


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("single_amount", 7),  # Only the later payment of 7.
        ("marginal_amount", 10),  # Both payments, 3 + 7.
    ],
)
def test_amounts(kind, expected):
    scale = table((0, 3), (50, 7), component="amount", kind=kind)
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    assert tax(scale, 100) == expected


def test_average_rates():
    scale = table((0, 0.2), (50, 0.4), component="average_rate")
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    with pytest.raises(ValueError, match="duplicate threshold 0 in brackets 0 and 1"):
        scale(IN_2026)


def test_file_error_survives_updates():
    scale = table((0, 0.2), (0, 0.4), (80, 0.5))
    for stage in ("original", "unrelated", "rewrite"):
        if stage == "unrelated":
            bracket(scale, 2).rate.update(start=DATE, value=0.6)
        if stage == "rewrite":
            for i in range(3):
                for parameter in (bracket(scale, i).threshold, bracket(scale, i).rate):
                    parameter.update(start=DATE, value=parameter(IN_2026))
        with pytest.raises(
            ValueError, match="duplicate threshold 0 in brackets 0 and 1"
        ):
            scale(IN_2026)


def test_all_file_pairs_recorded():
    scale = table((0, 0.2), (0, 0.4), (0, 0.5))
    bracket(scale, 0).threshold.update(start=DATE, value=-1)
    with pytest.raises(ValueError, match="duplicate threshold 0 in brackets 1 and 2"):
        scale(IN_2026)


def test_pair_and_start_date():
    scale = ParameterScale(
        "tax",
        {
            "brackets": [
                {"threshold": {START: 0}, "rate": {START: 0.2}},
                {"threshold": {START: 50}, "rate": {START: 0.4}},
                {"threshold": {START: 80, DATE: 50}, "rate": {START: 0.5}},
            ]
        },
        "tax.yaml",
    )
    bracket(scale, 2).threshold.update(period="2015", value=50)
    assert scale(IN_2015).rates == [
        0.2,
        0.5,
    ]  # The middle band is empty before the file error.
    bracket(scale, 2).threshold.update(start=DATE, value=80)
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    assert tax(scale, 100) == pytest.approx(42)  # 40% of 80 + 50% of 20


def test_file_error_only_in_2015():
    scale = ParameterScale(
        "tax",
        {
            "brackets": [
                {"threshold": {START: 0}, "rate": {START: 0.2}},
                {"threshold": {START: 0, "2016-01-01": 50}, "rate": {START: 0.4}},
            ]
        },
        "tax.yaml",
    )
    bracket(scale, 1).threshold.update(start=DATE, value=0)
    for copy in (scale, scale.clone(), load_pickle(pickle.dumps(scale))):
        with pytest.raises(ValueError, match="duplicate threshold"):
            copy(Instant((2015, 12, 31)))
        assert tax(copy, 100) == pytest.approx(40)  # 40% of 100


def test_explicit_null_ends_overlap():
    scale = ParameterScale(
        "tax",
        {
            "brackets": [
                {"threshold": {START: 0}, "rate": {START: 0.2}},
                {"threshold": {START: 0}, "rate": {START: 0.4, DATE: None}},
            ]
        },
        "tax.yaml",
    )
    assert tax(scale, 100) == pytest.approx(20)  # Only the 20% rate remains on 100.
    bracket(scale, 1).rate.update(start=DATE, value=0.4)
    assert tax(scale, 100) == pytest.approx(40)  # Reform restores 40% on all 100.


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


@given(
    rates=st.lists(st.integers(0, 100), min_size=2, max_size=8),
    data=st.data(),
    extra=st.integers(1, 100_000),
    up=st.booleans(),
)
def test_limit_of_one_cent_band(rates, data, extra, up):
    thresholds = sorted(
        data.draw(
            st.lists(
                st.integers(0, 10000),
                min_size=len(rates),
                max_size=len(rates),
                unique=True,
            )
        )
    )
    scale = table(*[(t, r / 100) for t, r in zip(thresholds, rates, strict=True)])
    left = data.draw(st.integers(0, len(rates) - 2))
    target = thresholds[left + int(up)]
    moving = bracket(scale, left + int(not up)).threshold
    income = target + extra
    moving.update(start=DATE, value=target + (-0.01 if up else 0.01))
    near = tax(scale, income)
    moving.update(start=DATE, value=target)
    # At rates between 0 and 100%, one cent of income changes tax by at most one cent.
    assert tax(scale, income) == pytest.approx(near, abs=0.0100001)
