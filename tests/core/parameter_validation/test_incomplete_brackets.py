"""Check load-time warnings for incomplete scale brackets (issue #125)."""

import math
import warnings

import pytest

from policyengine_core import parameters, periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.warnings import ParameterKeyWarning
from policyengine_core.warnings.parameter_bracket_warning import ParameterBracketWarning


def test_missing_value_warns_once_and_identifies_the_bracket():
    data = {
        "brackets": [
            {"threshold": {"2020-01-01": 0}, "rate": {"2020-01-01": 0.1}},
            {"threshold": {"2020-01-01": 100}},
        ],
    }
    with pytest.warns(ParameterBracketWarning, match=r"scale\[1\]") as record:
        parameters.ParameterScale("scale", data, "scale.yaml")

    messages = [
        str(w.message)
        for w in record
        if issubclass(w.category, ParameterBracketWarning)
    ]
    assert len(messages) == 1
    assert "scale.yaml" in messages[0]
    assert "an amount, rate or average_rate" in messages[0]
    assert "skips" in messages[0]
    assert not issubclass(ParameterBracketWarning, ParameterKeyWarning)


@pytest.mark.parametrize("key", ["amount", "rate", "average_rate"])
def test_missing_threshold_warns(key):
    data = {"scale": {"brackets": [{key: {"2020-01-01": 1}}]}}
    with pytest.warns(ParameterBracketWarning, match=r"scale\[0\].*a threshold"):
        parameters.ParameterNode(data=data)


def test_missing_both_warns_about_both():
    with pytest.warns(
        ParameterBracketWarning,
        match=r"a threshold and an amount, rate or average_rate",
    ):
        parameters.ParameterNode(data={"scale": {"brackets": [{}]}})


def test_base_alone_is_not_a_value():
    bracket = {"threshold": {"2020-01-01": 0}, "base": {"2020-01-01": 1}}
    with pytest.warns(ParameterBracketWarning, match=r"an amount, rate"):
        parameters.ParameterNode(data={"scale": {"brackets": [bracket]}})


@pytest.mark.parametrize(
    "threshold",
    [
        {"2023-01-01": math.inf},
        {"values": {"2023-01-01": math.inf}, "metadata": {"unit": "currency-USD"}},
        {"2020-01-01": math.inf, "2022-01-01": math.inf},
    ],
)
def test_positive_infinity_sentinel_is_silent(threshold):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterBracketWarning)
        parameters.ParameterNode(
            data={"scale": {"brackets": [{"threshold": threshold}]}},
        )


@pytest.mark.parametrize(
    "threshold",
    [
        {},
        {"2020-01-01": None},
        {"2020-01-01": -math.inf},
        {"2020-01-01": 100, "2022-01-01": math.inf},
        {"values": {"2020-01-01": math.inf, "2022-01-01": 100}},
    ],
)
def test_other_threshold_histories_still_warn(threshold):
    with pytest.warns(ParameterBracketWarning, match=r"an amount, rate"):
        parameters.ParameterNode(
            data={"scale": {"brackets": [{"threshold": threshold}]}},
        )


@pytest.mark.parametrize("key", ["amount", "rate", "average_rate"])
def test_complete_bracket_is_silent(key):
    bracket = {"threshold": {"2020-01-01": 0}, key: {"2020-01-01": 1}}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterBracketWarning)
        parameters.ParameterNode(data={"scale": {"brackets": [bracket]}})


def test_complete_bracket_with_base_and_metadata_is_silent():
    bracket = {
        "threshold": {"2020-01-01": 0},
        "rate": {"2020-01-01": 0.1},
        "base": {"2020-01-01": 2},
        "metadata": {"label": "First bracket"},
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterBracketWarning)
        parameters.ParameterNode(data={"scale": {"brackets": [bracket]}})


def test_country_template_loads_without_bracket_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterBracketWarning)
        CountryTaxBenefitSystem()


def test_scale_still_skips_incomplete_bracket():
    brackets = [
        {"threshold": {"2020-01-01": 0}, "rate": {"2020-01-01": 0.1}},
        {"threshold": {"2020-01-01": 100}, "rate": {"2020-01-01": 0.2}},
    ]
    complete = parameters.ParameterScale("scale", {"brackets": brackets}, "scale.yaml")
    data = {"brackets": [*brackets, {"threshold": {"2020-01-01": 1000}}]}
    with pytest.warns(ParameterBracketWarning, match=r"scale\.yaml"):
        scale = parameters.ParameterScale("scale", data, "scale.yaml")

    instant = periods.Instant((2020, 6, 1))
    assert complete.get_at_instant(instant).thresholds == [0, 100]
    assert scale.get_at_instant(instant).thresholds == [0, 100]
