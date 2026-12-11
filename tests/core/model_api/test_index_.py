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


@pytest.mark.parametrize("sequential", [False, True], ids=["single", "sequential"])
def test_index_preserves_fractions(sequential):
    from policyengine_core.model_api import index_

    indices = np.array([0, 9])
    result = index_(
        into=np.array([0.0525]),
        indices=[indices, indices] if sequential else indices,
        where=np.array([True, False]),
        fill=0.25,
    )

    np.testing.assert_array_equal(result, [0.0525, 0.25])
