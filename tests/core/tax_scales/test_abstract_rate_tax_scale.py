import pytest

from policyengine_core import taxscales


def test_abstract_tax_scale():
    with pytest.warns(
        DeprecationWarning, match="'AbstractRateTaxScale' class has been deprecated"
    ):
        result = taxscales.AbstractRateTaxScale()
    assert type(result) is taxscales.AbstractRateTaxScale
