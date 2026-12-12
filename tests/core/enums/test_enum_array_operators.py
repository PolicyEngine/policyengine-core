import operator

import numpy as np
import pytest

from policyengine_core.enums import Enum, EnumArray


class Choice(Enum):
    A = "A"
    B = "B"


@pytest.fixture
def categories() -> EnumArray:
    return Choice.encode(np.array([0, 1]))


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(operator.invert, id="invert"),
        pytest.param(operator.neg, id="negate"),
        pytest.param(lambda array: array - 1, id="subtract"),
        pytest.param(lambda array: 1 - array, id="reflected-subtract"),
        pytest.param(lambda array: operator.isub(array, 1), id="in-place-subtract"),
        pytest.param(lambda array: operator.isub(array[:1], 1), id="in-place-view"),
        pytest.param(lambda array: array - array.copy(), id="subtract-array"),
        pytest.param(lambda array: np.array([2, 3]) - array, id="ndarray-subtract"),
        pytest.param(
            lambda array: np.ma.array([2, 3], mask=[False, True]) - array,
            id="masked-array-subtract",
        ),
        pytest.param(lambda array: ~array[:0], id="invert-empty"),
        pytest.param(lambda array: array.astype(np.int64) - 1, id="subtract-int64"),
    ],
)
def test_enum_array_rejects_arithmetic_operators(categories, operation):
    with pytest.raises(TypeError, match="Forbidden operation"):
        operation(categories)
    np.testing.assert_array_equal(np.asarray(categories), [0, 1])


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [(np.equal, [False, True]), (np.not_equal, [True, False])],
)
def test_numpy_comparison_mask_can_be_inverted(categories, comparison, expected):
    mask = comparison(categories, 0)
    assert isinstance(mask, EnumArray)
    assert mask.possible_values is Choice
    for result in (~mask, np.invert(mask)):
        assert result.dtype == np.bool_
        np.testing.assert_array_equal(np.asarray(result), expected)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (lambda mask: mask - 1, [0, -1]),
        (lambda mask: 1 - mask, [0, 1]),
    ],
)
def test_numpy_comparison_mask_supports_mixed_integer_subtraction(
    categories, operation, expected
):
    mask = np.equal(categories, 0)
    result = operation(mask)
    assert result.dtype.kind == "i"
    np.testing.assert_array_equal(np.asarray(result), expected)


def test_numpy_comparison_mask_preserves_native_boolean_subtraction_error(categories):
    mask = np.equal(categories, 0)
    with pytest.raises(TypeError, match="boolean subtract"):
        operator.sub(mask, mask)


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(np.invert, id="invert"),
        pytest.param(np.negative, id="negative"),
        pytest.param(lambda array: np.subtract(array, 1), id="subtract"),
        pytest.param(lambda array: np.subtract(1, array), id="reverse-subtract"),
        pytest.param(
            lambda array: np.subtract(array, np.float64(0.5)), id="float-promotion"
        ),
        pytest.param(
            lambda array: np.subtract(np.ma.array([2, 3], mask=[False, True]), array),
            id="masked-input",
        ),
        pytest.param(np.subtract.reduce, id="reduce"),
        pytest.param(np.subtract.accumulate, id="accumulate"),
        pytest.param(lambda array: np.subtract.reduceat(array, [0]), id="reduceat"),
        pytest.param(lambda array: np.subtract.outer(array, [1]), id="outer"),
    ],
)
def test_enum_array_rejects_numpy_arithmetic(categories, operation):
    with pytest.raises(TypeError, match="Forbidden operation"):
        operation(categories)


@pytest.mark.parametrize(
    ("operation", "index"),
    [
        pytest.param(lambda view: np.invert(view, out=view), 0, id="invert-out"),
        pytest.param(lambda view: np.negative(view, out=view), 1, id="negative-out"),
        pytest.param(lambda view: np.subtract(view, 1, out=view), 0, id="subtract-out"),
        pytest.param(lambda view: np.subtract(3, view, out=view), 0, id="reverse-out"),
        pytest.param(lambda view: np.subtract([3], 1, out=view), 0, id="out-only"),
        pytest.param(lambda view: np.invert.at(view, [0]), 0, id="invert-at"),
        pytest.param(lambda view: np.negative.at(view, [0]), 1, id="negative-at"),
        pytest.param(lambda view: np.subtract.at(view, [0], 1), 0, id="subtract-at"),
    ],
)
def test_numpy_arithmetic_cannot_mutate_enum_array_view(categories, operation, index):
    view = categories[index : index + 1]
    with pytest.raises(TypeError, match="Forbidden operation"):
        operation(view)
    np.testing.assert_array_equal(np.asarray(categories), [0, 1])


def test_numpy_subtract_at_rejects_categorical_values(categories):
    target = np.array([2, 2])
    with pytest.raises(TypeError, match="Forbidden operation"):
        np.subtract.at(target, [0, 1], categories)
    np.testing.assert_array_equal(target, [2, 2])


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda view: np.invert(view, out=view), id="out"),
        pytest.param(
            lambda view: np.invert(view, out=np.asarray(view)), id="plain-out"
        ),
        pytest.param(lambda view: np.invert.at(view, [0]), id="at"),
    ],
)
def test_numpy_inversion_rejects_writes_through_reinterpreted_codes(
    categories, operation
):
    view = categories.view(np.bool_)
    with pytest.raises(TypeError, match="Forbidden operation"):
        operation(view)
    np.testing.assert_array_equal(np.asarray(categories), [0, 1])


def test_numpy_inversion_rejects_writes_through_memoryview_owner(categories):
    view = np.frombuffer(memoryview(categories), dtype=np.bool_).view(EnumArray)
    view.possible_values = Choice
    with pytest.raises(TypeError, match="Forbidden operation"):
        np.invert(view, out=view)
    np.testing.assert_array_equal(np.asarray(categories), [0, 1])


def test_numpy_subtract_at_rejects_enum_index_alias(categories):
    with pytest.raises(TypeError, match="Forbidden operation"):
        np.subtract.at(np.asarray(categories), categories, 1)
    np.testing.assert_array_equal(np.asarray(categories), [0, 1])


def test_numpy_subtract_rejects_plain_output_with_enum_owner(categories):
    owner = categories.copy()
    mask = np.equal(categories, 0)
    with pytest.raises(TypeError, match="Forbidden operation"):
        np.subtract(mask, 1, out=np.asarray(owner))
    np.testing.assert_array_equal(np.asarray(owner), [0, 1])


def test_numpy_subtract_at_accepts_disjoint_views_of_one_buffer():
    storage = np.array([0, 5, 1, 7], dtype=np.int16)
    indices = storage[::2].view(EnumArray)
    indices.possible_values = Choice
    np.subtract.at(storage[1::2], indices, 1)
    np.testing.assert_array_equal(storage, [0, 4, 1, 6])


def test_enum_array_comparison_and_membership(categories):
    mask = ~(categories == 0)
    assert type(mask) is np.ndarray
    np.testing.assert_array_equal(mask, [False, True])
    np.testing.assert_array_equal(categories[1:] == Choice.B, [True])
    assert Choice.B in categories[1:]
    assert Choice.A not in categories[:0]


def test_numpy_calls_with_raw_codes_or_enum_indices(categories):
    result = categories.view(np.ndarray) - 1
    assert type(result) is np.ndarray
    assert result.dtype == np.int16
    np.testing.assert_array_equal(result, [-1, 0])

    target = np.array([2, 3])
    np.testing.assert_array_equal(target[categories], [2, 3])
    np.subtract.at(target, categories, 1)
    np.testing.assert_array_equal(target, [1, 2])

    reduced = np.subtract.reduceat(np.array([5, 2, 1]), categories)
    assert type(reduced) is np.ndarray
    np.testing.assert_array_equal(reduced, [5, 1])


def test_numpy_comparison_preserves_out_where_and_subok(categories):
    where = np.equal(categories, 1)
    out = np.equal(categories, 0)
    result = np.equal(categories, 1, out=out, where=where)
    assert result is out
    np.testing.assert_array_equal(np.asarray(out), [True, True])

    result = np.equal(categories, 0, subok=False)
    assert type(result) is np.ndarray
    np.testing.assert_array_equal(result, [True, False])


def test_numpy_inversion_can_write_to_comparison_mask(categories):
    mask = np.not_equal(categories, 0)
    out = np.empty(mask.shape, dtype=np.bool_)
    assert np.invert(mask, out=out) is out
    np.testing.assert_array_equal(out, [True, False])
    assert np.invert(mask, out=mask) is mask
    assert np.invert.at(mask, [0]) is None
    np.testing.assert_array_equal(np.asarray(mask), [False, False])
    np.testing.assert_array_equal(np.asarray(categories), [0, 1])


def test_numpy_comparison_delegates_masked_array_wrapping(categories):
    other = np.ma.array([0, 1], mask=[False, True])
    result = np.equal(categories, other)
    assert isinstance(result, np.ma.MaskedArray)
    np.testing.assert_array_equal(result.mask, [False, True])
    np.testing.assert_array_equal(result.compressed(), [True])


@pytest.mark.parametrize("enum_first", [True, False])
def test_numpy_comparison_delegates_to_peer_ufunc(categories, enum_first):
    class Peer(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            inputs = tuple(
                operand.view(np.ndarray) if isinstance(operand, Peer) else operand
                for operand in inputs
            )
            return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

    peer = np.array([0, 1]).view(Peer)
    operands = (categories, peer) if enum_first else (peer, categories)
    result = np.equal(*operands)
    np.testing.assert_array_equal(np.asarray(result), [True, True])


def test_numpy_comparison_wrap_receives_original_operand(categories):
    class Tagged(EnumArray):
        def __array_wrap__(self, array, context=None, return_scalar=None):
            assert context is not None
            operand = context[1][0]
            assert operand is self
            assert operand.possible_values is Choice
            return super().__array_wrap__(array, context, bool(return_scalar))

    result = np.equal(categories.view(Tagged), 0)
    assert isinstance(result, Tagged)
    np.testing.assert_array_equal(np.asarray(result), [True, False])


def test_numpy_comparison_accepts_legacy_wrap_signature(categories):
    def legacy_wrap(self, array, context=None):
        return np.ndarray.__array_wrap__(self, array, context)

    tagged = type("LegacyTagged", (EnumArray,), {"__array_wrap__": legacy_wrap})
    with pytest.warns(DeprecationWarning, match="__array_wrap__"):
        result = np.equal(categories.view(tagged), 0)
    assert isinstance(result, tagged)
    np.testing.assert_array_equal(np.asarray(result), [True, False])


def test_numpy_outer_comparison_wraps_result(categories):
    result = np.equal.outer(categories, [0, 1])
    assert isinstance(result, EnumArray)
    assert result.possible_values is Choice
    np.testing.assert_array_equal(np.asarray(result), [[True, False], [False, True]])


def test_numpy_multiple_outputs_preserve_provided_output(categories):
    out = np.empty(2)
    # Supply the first output positionally and let NumPy allocate the second.
    fractional, integral = np.modf(categories, out)
    assert fractional is out
    np.testing.assert_array_equal(fractional, [0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(integral), [0.0, 1.0])


def test_numpy_signbit_preserves_boolean_mask_metadata(categories):
    result = np.signbit(categories)
    assert isinstance(result, EnumArray)
    assert result.possible_values is Choice
    np.testing.assert_array_equal(np.asarray(result), [False, False])
