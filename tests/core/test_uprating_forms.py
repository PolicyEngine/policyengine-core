"""The forms of uprating metadata that core read before the four-part structure.

``tests/fixtures/todays_uprating_forms.json`` holds one parameter for each form
and each rounding type, with the values that core gave it at the revision the
file names.
"""

import json
from pathlib import Path

import pytest

from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    uprate_parameters,
)

FORMS = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "todays_uprating_forms.json").read_text()
)


def grown_values(metadata, values, index_values):
    """Return the values that growth adds to a parameter, by date."""
    amount = Parameter("amount", {"values": values, "metadata": metadata})
    root = ParameterNode(data={"index": {"values": index_values}})
    root.add_child("amount", amount)
    uprate_parameters(root)
    return {
        entry.instant_str: entry.value
        for entry in reversed(amount.values_list)
        if entry.instant_str not in values
    }


@pytest.mark.parametrize(
    "form", FORMS["cases"], ids=[form["name"] for form in FORMS["cases"]]
)
def test_todays_uprating_forms_give_the_same_values(form):
    grown = grown_values({"uprating": form["uprating"]}, form["values"], FORMS["index"])

    # The text tells a whole number from a float, and 0.0 from -0.0.
    assert json.dumps(grown) == json.dumps(form["grown"])
