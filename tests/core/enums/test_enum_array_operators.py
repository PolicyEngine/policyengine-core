import operator

import numpy as np
import pytest

from policyengine_core.enums import Enum


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(operator.invert, id="invert"),
        pytest.param(operator.neg, id="negate"),
        pytest.param(lambda array: array - 1, id="subtract"),
        pytest.param(lambda array: 1 - array, id="reflected-subtract"),
        pytest.param(lambda array: operator.isub(array, 1), id="in-place-subtract"),
    ],
)
def test_enum_array_rejects_arithmetic_operators(operation):
    class Choice(Enum):
        A = 1
        B = 2

    array = Choice.encode(np.array([0, 1]))
    with pytest.raises(TypeError, match="Forbidden operation"):
        operation(array)
