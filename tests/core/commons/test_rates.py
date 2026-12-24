import numpy as np
from numpy.testing import assert_array_equal

from policyengine_core import commons


def test_average_rate_when_varying_is_zero():
    """Yields infinity when the varying gross income crosses zero."""
    target = np.array([1, 2, 3])
    varying = [0, 0, 0]

    result = commons.average_rate(target, varying)

    assert_array_equal(result, [-np.inf, -np.inf, -np.inf])


def test_marginal_rate_when_varying_is_zero():
    """Yields infinity when the varying gross income crosses zero."""
    target = np.array([1, 2, 3])
    varying = np.array([0, 0, 0])

    result = commons.marginal_rate(target, varying)

    assert_array_equal(result, [np.inf, np.inf])
