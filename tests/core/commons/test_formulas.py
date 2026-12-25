import numpy as np
import pytest
from numpy.testing import assert_array_equal

from policyengine_core import CoreDeprecationWarning, commons


@pytest.fixture(autouse=True)
def expect_deprecation_warning():
    """Each test calls a helper that is deprecated and still works."""
    with pytest.warns(
        CoreDeprecationWarning,
        match=r"model_api\.(apply_thresholds|concat|switch) is deprecated",
    ):
        yield


def test_apply_thresholds_when_several_inputs():
    """Makes a choice for any given input."""
    input_ = np.array([4, 5, 6, 7, 8, 9, 10])
    thresholds = [5, 7, 9]
    choices = [10, 15, 20, 25]

    result = commons.apply_thresholds(input_, thresholds, choices)

    assert_array_equal(result, [10, 10, 15, 15, 20, 20, 25])


def test_apply_thresholds_when_too_many_thresholds():
    """Raises an AssertionError when thresholds > choices."""
    input_ = np.array([6])
    thresholds = [5, 7, 9, 11]
    choices = [10, 15, 20]

    with pytest.raises(AssertionError):
        assert commons.apply_thresholds(input_, thresholds, choices)


def test_apply_thresholds_when_too_many_choices():
    """Raises an AssertionError when thresholds < choices - 1."""
    input_ = np.array([6])
    thresholds = [5, 7]
    choices = [10, 15, 20, 25]

    with pytest.raises(AssertionError):
        assert commons.apply_thresholds(input_, thresholds, choices)


def test_concat_when_this_is_array_not_str():
    """Casts ``this`` to ``str`` when it is a numpy array other than string."""
    this = np.array([1, 2])
    that = np.array(["la", "o"])

    result = commons.concat(this, that)

    assert_array_equal(result, ["1la", "2o"])


def test_concat_when_that_is_array_not_str():
    """Casts ``that`` to ``str`` when it is a numpy array other than string."""
    this = np.array(["ho", "cha"])
    that = np.array([1, 2])

    result = commons.concat(this, that)

    assert_array_equal(result, ["ho1", "cha2"])


@pytest.mark.parametrize(
    ("this", "that", "expected"),
    [
        (
            np.array(["CA"], dtype=np.dtypes.StringDType()),
            np.array([1]),
            "CA1",
        ),
        (
            np.array([1]),
            np.array(["CA"], dtype=np.dtypes.StringDType()),
            "1CA",
        ),
    ],
)
def test_concat_variable_length_strings(this, that, expected):
    result = commons.concat(this, that)

    assert_array_equal(result, [expected])
    assert result.dtype == np.dtypes.StringDType()


def test_concat_when_args_not_str_array_like():
    """Raises a TypeError when args are not a string array-like object."""
    this = (1, 2)
    that = (3, 4)

    with pytest.raises(TypeError):
        commons.concat(this, that)


def test_switch_when_values_are_empty():
    """Raises an AssertionError when the values are empty."""
    conditions = [1, 1, 1, 2]
    value_by_condition = {}

    with pytest.raises(AssertionError):
        assert commons.switch(conditions, value_by_condition)


def test_concat_tuple_inputs():
    with pytest.raises(TypeError, match=r"First argument must not be a tuple."):
        commons.concat(("a", "b"), np.array(["c", "d"]))

    with pytest.raises(TypeError, match=r"Second argument must not be a tuple."):
        commons.concat(np.array(["a", "b"]), ("c", "d"))
