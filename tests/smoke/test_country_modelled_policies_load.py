"""Country packages' modelled-policies files load the same safely.

``TaxBenefitSystem.add_modelled_policy_metadata`` reads the file a country
system names in ``modelled_policies`` with ``yaml.safe_load``. For each
installed country package the smoke job tests, this loads that file the way
``yaml.load(text, Loader=yaml.FullLoader)`` does, which is how it was read
before, and checks both loaders give the same data.
"""

from pathlib import Path

import pytest
import yaml


def load_with_full_loader(text: str) -> object:
    """Load YAML text as ``yaml.load(text, Loader=yaml.FullLoader)`` does."""
    loader = yaml.FullLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


@pytest.mark.smoke
@pytest.mark.parametrize("package_name", ["policyengine_us", "policyengine_uk"])
def test_country_modelled_policies_load_the_same_safely(package_name: str) -> None:
    """Both loaders read the country package's file into equal data."""
    package = pytest.importorskip(package_name)
    modelled_policies = package.CountryTaxBenefitSystem.modelled_policies
    text = Path(modelled_policies).read_text(encoding="utf-8")

    fully_loaded = load_with_full_loader(text)

    assert yaml.safe_load(text) == fully_loaded
    assert fully_loaded
