"""Dotted parameter lookup on the country template."""

from typing import Any

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.parameters import get_parameter


@pytest.fixture(scope="module")
def tree():
    return CountryTaxBenefitSystem().parameters


@pytest.mark.parametrize(
    ("part", "suggestion", "detail"),
    [
        ("income_tax_rat", "income_tax_rate", "Did you mean"),
        ("no_such_name", None, "failed at no_such_name"),
        ("social_security_contribution[x]", None, "integer"),
        ("social_security_contribution[99]", None, "out of range"),
        ("social_security_contribution[0", None, "Missing closing bracket"),
        ("income_tax_rate[0]", None, "not a scale"),
    ],
)
def test_path_error(tree, part, suggestion, detail):
    path = "taxes." + part
    with pytest.raises(ValueError) as first:
        tree.get_child(path)
    with pytest.raises(ValueError) as second:
        get_parameter(tree, path)
    errors: tuple[Any, Any] = (first.value, second.value)
    for error in errors:
        assert type(error).__name__ == "ParameterPathError"
        assert error.path == path
        assert error.segment == part
        assert error.suggestion == suggestion
        assert path in str(error)
        assert detail in error.message
        if suggestion:
            assert suggestion in str(error)
    assert str(first.value) == str(second.value)
    assert errors[0].message == errors[1].message


def test_valid_paths(tree):
    scale = tree.taxes.social_security_contribution
    for index in (0, -1):
        path = f"taxes.social_security_contribution[{index}].rate"
        assert tree.get_child(path) is get_parameter(tree, path) is scale[index].rate
