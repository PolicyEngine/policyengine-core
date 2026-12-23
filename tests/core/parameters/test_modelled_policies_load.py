"""The country template's modelled-policies file loads the same safely.

``TaxBenefitSystem.add_modelled_policy_metadata`` reads the file with
``yaml.safe_load``. The test loads it the way ``yaml.load(text,
Loader=yaml.FullLoader)`` does, which is how it was read before, and checks
both loaders give the same data.
"""

from pathlib import Path

import yaml

from policyengine_core.country_template import CountryTaxBenefitSystem


def load_with_full_loader(text: str) -> object:
    """Load YAML text as ``yaml.load(text, Loader=yaml.FullLoader)`` does."""
    loader = yaml.FullLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def test_template_modelled_policies_load_the_same_safely() -> None:
    """Both loaders read the template's file into equal data."""
    modelled_policies = CountryTaxBenefitSystem.modelled_policies
    text = Path(modelled_policies).read_text(encoding="utf-8")

    fully_loaded = load_with_full_loader(text)

    assert yaml.safe_load(text) == fully_loaded
    assert fully_loaded
