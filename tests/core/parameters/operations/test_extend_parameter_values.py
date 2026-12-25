"""Annual extensions of projected parameter values."""

import pytest

from policyengine_core import parameters
from policyengine_core.parameters import Parameter


def test_october_extension_compounds_and_then_holds():
    index = Parameter("index", {"2033-10-01": 100, "2034-10-01": 110})

    parameters.extend_parameter_values(index, 2034, 2036, period_month=10, period_day=1)

    assert index("2033-10-01") == 100
    assert index("2034-10-01") == index("2035-09-30") == 110
    assert index("2035-10-01") == pytest.approx(121)
    assert index("2036-09-30") == index("2035-10-01")
    assert index("2036-10-01") == pytest.approx(133.1)
    assert index("2100-10-01") == index("2036-10-01")


def test_default_extension_starts_on_january_first():
    index = Parameter("index", {"2033-01-01": 80, "2034-01-01": 60})

    parameters.extend_parameter_values(index, 2034, 2035)

    assert index("2034-12-31") == 60
    assert index("2035-01-01") == index("2036-01-01") == 45


def test_extension_uses_the_specified_day():
    index = Parameter("index", {"2033-04-15": 4, "2034-04-15": 6})

    parameters.extend_parameter_values(index, 2034, 2035, period_month=4, period_day=15)

    assert index("2035-04-14") == 6
    assert index("2035-04-15") == 9


def test_no_extension_leaves_history_untouched():
    index = Parameter("index", {"2034-01-01": 110})
    history = index.values_list.copy()

    parameters.extend_parameter_values(index, 2034, 2034)

    assert index.values_list == history
    assert index("2100-01-01") == 110


def test_zero_previous_value_prevents_extension():
    index = Parameter("index", {"2033-01-01": 0, "2034-01-01": 110})

    with pytest.raises(ValueError, match=r"2033-01-01.*zero"):
        parameters.extend_parameter_values(index, 2034, 2036)
    assert index("2036-01-01") == 110
