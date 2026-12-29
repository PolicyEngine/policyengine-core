import pytest

from policyengine_core import CoreDeprecationWarning, taxscales


def test_abstract_tax_scale():
    with pytest.warns(
        CoreDeprecationWarning,
        match=r"^policyengine_core\.taxscales\.AbstractRateTaxScale is deprecated",
    ):
        result = taxscales.AbstractRateTaxScale()
    assert type(result) is taxscales.AbstractRateTaxScale
