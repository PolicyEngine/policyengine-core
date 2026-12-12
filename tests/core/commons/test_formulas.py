import numpy
import pytest
from numpy.testing import assert_array_equal, assert_raises

from policyengine_core import commons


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


def test_switch_string_choices():
    result = commons.switch(numpy.array([1]), {1: "A"})
    assert_array_equal(result, numpy.array(["A"], dtype="U1"), strict=True)
    assert_array_equal(commons.switch(numpy.array([9]), {1: "A"}), ["0"])
    assert_array_equal(commons.switch(numpy.array([1, 9]), {1: 0.25}), [0.25, 0.0])


def test_switch_unicode_array_choices():
    conditions = numpy.array([[1], [2], [9]])
    unicode_choice = numpy.array(["é", "猫"], dtype="U4")

    result = commons.switch(conditions, {1: unicode_choice, 2: "B"})

    expected = numpy.array([["é", "猫"], ["B", "B"], ["0", "0"]], dtype="U4")
    assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize("condition", [1, 9])
def test_switch_bytes_choice_requires_common_dtype(condition):
    with pytest.raises(TypeError):
        commons.switch(numpy.array([condition]), {1: b"A"})


def test_switch_mixed_choices_with_object_dtype():
    conditions = numpy.array([1, 2, 9])
    numeric_choice = numpy.array(7, dtype=object)

    result = commons.switch(conditions, {1: "A", 2: numeric_choice})

    expected = numpy.array(["A", 7, 0], dtype=object)
    assert_array_equal(result, expected, strict=True)


@pytest.mark.parametrize("conditions", [[1, 2], [9]])
@pytest.mark.parametrize("other_choice", [7, b"B"])
def test_switch_mixed_choices_without_common_dtype(conditions, other_choice):
    with pytest.raises(TypeError):
        commons.switch(numpy.array(conditions), {1: "A", 2: other_choice})


def test_switch_incompatible_broadcast_shapes():
    conditions = numpy.array([1, 9])
    choice = numpy.array(["A", "B", "C"])

    with assert_raises(ValueError):
        commons.switch(conditions, {1: choice})


def test_switch_empty_conditions():
    result = commons.switch(numpy.array([], dtype=int), {1: "A"})

    expected = numpy.array([], dtype="U1")
    assert_array_equal(result, expected, strict=True)


def test_switch_preserves_float32_dtype():
    result = commons.switch(numpy.array([1, 9]), {1: numpy.float32(0.25)})

    expected = numpy.array([0.25, 0.0], dtype=numpy.float32)
    assert_array_equal(result, expected, strict=True)


def test_concat_tuple_inputs():
    with pytest.raises(TypeError, match="First argument must not be a tuple."):
        commons.concat(("a", "b"), numpy.array(["c", "d"]))

    with pytest.raises(TypeError, match="Second argument must not be a tuple."):
        commons.concat(numpy.array(["a", "b"]), ("c", "d"))
