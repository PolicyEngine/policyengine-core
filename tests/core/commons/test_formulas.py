import numpy
import pytest
from numpy.testing import assert_array_equal

from policyengine_core import commons
from policyengine_core.commons.formulas import amount_between


def test_apply_thresholds_when_several_inputs():
    """Makes a choice for any given input."""
    input_ = numpy.array([4, 5, 6, 7, 8, 9, 10])
    thresholds = [5, 7, 9]
    choices = [10, 15, 20, 25]

    result = commons.apply_thresholds(input_, thresholds, choices)

    assert_array_equal(result, [10, 10, 15, 15, 20, 20, 25])


def test_apply_thresholds_when_too_many_thresholds():
    """Raises an AssertionError when thresholds > choices."""
    input_ = numpy.array([6])
    thresholds = [5, 7, 9, 11]
    choices = [10, 15, 20]

    with pytest.raises(AssertionError):
        assert commons.apply_thresholds(input_, thresholds, choices)


def test_apply_thresholds_when_too_many_choices():
    """Raises an AssertionError when thresholds < choices - 1."""
    input_ = numpy.array([6])
    thresholds = [5, 7]
    choices = [10, 15, 20, 25]

    with pytest.raises(AssertionError):
        assert commons.apply_thresholds(input_, thresholds, choices)


def test_concat_when_this_is_array_not_str():
    """Casts ``this`` to ``str`` when it is a numpy array other than string."""
    this = numpy.array([1, 2])
    that = numpy.array(["la", "o"])

    result = commons.concat(this, that)

    assert_array_equal(result, ["1la", "2o"])


def test_concat_when_that_is_array_not_str():
    """Casts ``that`` to ``str`` when it is a numpy array other than string."""
    this = numpy.array(["ho", "cha"])
    that = numpy.array([1, 2])

    result = commons.concat(this, that)

    assert_array_equal(result, ["ho1", "cha2"])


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
    with pytest.raises(TypeError, match="First argument must not be a tuple."):
        commons.concat(("a", "b"), numpy.array(["c", "d"]))

    with pytest.raises(TypeError, match="Second argument must not be a tuple."):
        commons.concat(numpy.array(["a", "b"]), ("c", "d"))


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        pytest.param(1, 0, id="scalar"),
        pytest.param(numpy.array([0, 2]), numpy.array([1, 1]), id="array"),
    ],
)
def test_amount_between_rejects_reversed_thresholds(lower, upper):
    with pytest.raises(ValueError, match="lower threshold"):
        amount_between(numpy.array([0.0]), lower, upper)


def test_amount_between_with_ordered_thresholds():
    amounts = numpy.array([-1.0, 0.5, 2.0])

    assert_array_equal(amount_between(amounts, 0, 1), [0.0, 0.5, 1.0])
