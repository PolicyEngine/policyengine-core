"""Test the is_in function from commons.formulas."""

import numpy as np
import pytest

from policyengine_core.commons.formulas import is_in
from policyengine_core.enums import Enum


class TestIsInFunction:
    """Test the is_in function for checking membership."""

    def test_is_in_basic(self):
        """Test basic is_in functionality."""
        values = np.array([1, 2, 3, 4, 5])
        result = is_in(values, 2, 4)
        expected = np.array([False, True, False, True, False])
        np.testing.assert_array_equal(result, expected)

    def test_is_in_with_list(self):
        """Test is_in with a list of targets."""
        values = np.array([1, 2, 3, 4, 5])
        result = is_in(values, [2, 4])
        expected = np.array([False, True, False, True, False])
        np.testing.assert_array_equal(result, expected)

    def test_is_in_with_strings(self):
        """Test is_in with string values."""
        values = np.array(["apple", "banana", "cherry", "date"])
        result = is_in(values, "banana", "date")
        expected = np.array([False, True, False, True])
        np.testing.assert_array_equal(result, expected)

    def test_is_in_with_mixed_types(self):
        """Test is_in with mixed numeric types."""
        values = np.array([1.0, 2.0, 3.0, 4.0])
        result = is_in(values, 2, 4)  # int targets, float values
        expected = np.array([False, True, False, True])
        np.testing.assert_array_equal(result, expected)

    def test_is_in_single_value(self):
        """Test is_in with a single value."""
        value = 5
        assert is_in(value, 5) == True
        assert is_in(value, 1, 2, 3, 4, 5) == True
        assert is_in(value, 1, 2, 3) == False
        assert is_in(value, [1, 2, 3, 4, 5]) == True

    @pytest.mark.parametrize("targets", [(), ([],)], ids=["omitted", "empty-list"])
    @pytest.mark.parametrize("shape", [(2,), (2, 2), (0,), (2, 0, 3)])
    def test_is_in_empty_targets(self, targets, shape):
        for scalar in (2, np.int64(2), np.array(2)):
            assert is_in(scalar, *targets) is np.False_
            assert is_in(scalar, 2) is np.True_
        values = np.ones(shape)
        mask = is_in(values, *targets)
        assert isinstance(mask, np.ndarray)
        assert mask.dtype == np.bool_
        assert mask.shape == shape
        assert values[mask].shape == (0,)
        assert values[~mask].shape == (values.size,)

    def test_empty_and_populated_target_lists(self):
        class FalseList(list):
            def __bool__(self):
                return False

        values = np.array([1, 2])
        np.testing.assert_array_equal(
            is_in(values, FalseList([2])), [False, True], strict=True
        )
        matrix = np.array([[1, 2], [3, 4]])
        for matches in (is_in(matrix, 2, 4), is_in(matrix, [2, 4])):
            np.testing.assert_array_equal(
                matches, [[False, True], [False, True]], strict=True
            )
        ragged = [[1], [2, 3]]
        assert is_in(ragged) is np.False_
        assert is_in(ragged, [ragged]) is np.True_
        np.testing.assert_array_equal(
            is_in([[1], [2]], []), [[False], [False]], strict=True
        )

    def test_empty_targets_on_array_subclasses(self):
        class NoShapeDispatch(np.ndarray):
            def __array_function__(self, func, types, args, kwargs):
                if func is np.shape:
                    return NotImplemented
                return super().__array_function__(func, types, args, kwargs)

        class Category(Enum):
            A = "A"
            B = "B"

        codes = Category.encode(np.array(["A", "B"]))
        masked = np.ma.array([1, 2], mask=[False, True])
        np.testing.assert_array_equal(
            is_in(codes, Category.B), [False, True], strict=True
        )
        np.testing.assert_array_equal(is_in(masked, 1), [True, False], strict=True)
        for values in (codes, masked, np.arange(2).view(NoShapeDispatch)):
            mask = is_in(values)
            assert type(mask) is np.ndarray
            np.testing.assert_array_equal(mask, [False, False], strict=True)

    def test_is_in_empty_values(self):
        """Test is_in with empty values array."""
        values = np.array([])
        result = is_in(values, 1, 2, 3)
        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    def test_is_in_with_none(self):
        """Test is_in with None values."""
        values = np.array([1, 2, None, 4], dtype=object)
        result = is_in(values, None)
        expected = np.array([False, False, True, False])
        np.testing.assert_array_equal(result, expected)

    def test_is_in_all_match(self):
        """Test is_in where all values match."""
        values = np.array([1, 1, 1, 1])
        result = is_in(values, 1)
        expected = np.array([True, True, True, True])
        np.testing.assert_array_equal(result, expected)

    def test_is_in_no_match(self):
        """Test is_in where no values match."""
        values = np.array([1, 2, 3, 4])
        result = is_in(values, 5, 6, 7)
        expected = np.array([False, False, False, False])
        np.testing.assert_array_equal(result, expected)
