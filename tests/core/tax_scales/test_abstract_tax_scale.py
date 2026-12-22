import pytest

from policyengine_core import taxscales


def test_abstract_tax_scale():
    with pytest.warns(
        DeprecationWarning, match="'AbstractTaxScale' class has been deprecated"
    ):
        result = taxscales.AbstractTaxScale()
    assert type(result) is taxscales.AbstractTaxScale
