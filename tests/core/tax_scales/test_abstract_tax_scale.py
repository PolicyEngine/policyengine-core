import pytest

from policyengine_core import CoreDeprecationWarning, taxscales


def test_abstract_tax_scale():
    with pytest.warns(
        CoreDeprecationWarning,
        match=r"^policyengine_core\.taxscales\.AbstractTaxScale is deprecated",
    ):
        result = taxscales.AbstractTaxScale()
    assert type(result) is taxscales.AbstractTaxScale
