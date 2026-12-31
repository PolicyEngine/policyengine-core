import math

import pytest

from policyengine_core.parameters import ParameterNode, get_parameter, uprate_parameters

_INDEX = {"2024-01-01": 100, "2025-01-01": 103}


@pytest.mark.parametrize(
    ("rounding", "finite_result"),
    [
        ({"type": "downwards", "interval": 50}, 1000),
        ({"type": "upwards", "interval": 50}, 1050),
        ({"type": "nearest", "interval": 50}, 1050),
        (0.01, 1030),
    ],
)
@pytest.mark.parametrize("cadence", [False, True])
@pytest.mark.parametrize("amount", [1000, math.inf, -math.inf, math.nan])
def test_rounding_preserves_nonfinite_amounts(
    rounding: dict | float, finite_result: float, amount: float, *, cadence: bool
) -> None:
    options = {"parameter": "index", "rounding": rounding}
    date = "2025-01-01"
    if cadence:
        date = "2025-02-01"
        options["at_defined_interval"] = {
            "start": "2024-01-01",
            "end": "2025-01-01",
            "enactment": date,
            "effective": date,
        }
    root = ParameterNode(
        data={
            "index": {"values": _INDEX},
            "amount": {
                "values": {"2024-01-01": amount},
                "metadata": {"uprating": options},
            },
        }
    )
    projected = get_parameter(uprate_parameters(root), "amount").values_list[0]
    assert projected.instant_str == date
    if math.isnan(amount):
        assert math.isnan(projected.value)
    else:
        assert projected.value == (finite_result if amount == 1000 else amount)


def test_rounding_preserves_unlimited_scale_threshold() -> None:
    root = ParameterNode(
        data={
            "index": {"values": _INDEX},
            "scale": {
                "metadata": {
                    "type": "marginal_rate",
                    "threshold_uprating": {
                        "parameter": "index",
                        "rounding": {"type": "nearest", "interval": 50},
                    },
                },
                "brackets": [
                    {
                        "threshold": {"values": {"2024-01-01": threshold}},
                        "rate": {"values": {"2024-01-01": 0.1}},
                    }
                    for threshold in (1000, math.inf)
                ],
            },
        }
    )
    uprate_parameters(root)
    for i, expected in enumerate((1050, math.inf)):
        threshold = get_parameter(root, f"scale[{i}].threshold").values_list[0]
        assert (threshold.instant_str, threshold.value) == ("2025-01-01", expected)
