import os
from pathlib import Path

from policyengine_core.parameters import load_parameter_file

BASE_DIR = str(Path(os.path.abspath(__file__)).parent)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps


def test_propagate_units():
    path = str(Path(BASE_DIR) / "parameter_for_unit_propagation.yaml")
    parameter = load_parameter_file(path)
    parameter.propagate_units()
    for i in range(4):
        assert parameter.brackets[i].threshold.metadata["unit"] == "child"
        assert parameter.brackets[i].amount.metadata["unit"] == (
            "US dollars" if i == 1 else "currency-USD"
        )
