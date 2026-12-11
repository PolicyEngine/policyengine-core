import numpy as np
import pytest


def test_index_():
    from policyengine_core.model_api import index_

    assert (
        index_(
            into=np.array([1, 2, 3, 4, 5]),
            indices=np.array([2, 2, 2, 1, 1]),
            where=np.array([True, False, True, False, True]),
            fill=7,
        )
        == np.array([3, 7, 3, 7, 2])
    ).all(), "index_ function didn't output as expected."


def test_index_preserves_fractions():
    from policyengine_core.model_api import index_

    result = index_(
        into=np.array([0.0525]),
        indices=np.array([0, 9]),
        where=np.array([True, False]),
        fill=0.25,
    )

    assert result.dtype == np.dtype(float)
    np.testing.assert_array_equal(result, [0.0525, 0.25])


def test_index_applies_each_parameter_key_before_assigning_fractions():
    from policyengine_core.model_api import index_
    from policyengine_core.parameters import ParameterNode

    into = ParameterNode(
        "rates",
        data={
            "A": {"x": {"2026-01-01": 0.0525}, "y": {"2026-01-01": 0.5}},
            "B": {"x": {"2026-01-01": 0.5}, "y": {"2026-01-01": 0.125}},
        },
    ).get_at_instant("2026-01-01")
    result = index_(
        into=into,
        indices=[np.array(["A", "B", "?"]), np.array(["x", "y", "?"])],
        where=np.array([True, True, False]),
        fill=0.25,
    )

    assert result.dtype == np.dtype(float)
    np.testing.assert_array_equal(result, [0.0525, 0.125, 0.25])


@pytest.mark.parametrize("sequential", [False, True], ids=["single", "sequential"])
def test_index_preserves_a_masked_lookup(sequential):
    from policyengine_core.model_api import index_

    index = np.ma.array([0, 9])
    result = index_(
        into=np.ma.array([7.0], mask=[True]),
        indices=[index, np.array([0, 9])] if sequential else index,
        where=np.array([True, False]),
        fill=2.5,
    )

    np.testing.assert_array_equal(np.ma.getmaskarray(result), [True, False])
    assert result[1] == 2.5


def test_index_applies_second_lookup_to_mask():
    from policyengine_core.model_api import index_

    result = index_(
        into=np.ma.array([0.0525, 0.75, 0.125], mask=[False, True, False]),
        indices=[np.ma.array([2, 1, 9]), np.array([1, 0, 9])],
        where=np.array([True, True, False]),
        fill=0.25,
    )

    assert isinstance(result, np.ma.MaskedArray)
    assert result.dtype == np.dtype(float)
    np.testing.assert_array_equal(np.ma.getmaskarray(result), [True, False, False])
    np.testing.assert_array_equal(result.compressed(), [0.125, 0.25])
