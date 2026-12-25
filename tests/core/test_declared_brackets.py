"""The scale's calculation order is independent of its declared order."""

from typing import Any

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.reforms import Reform


def test_reformed_scale_preserves_brackets():
    path = "taxes.social_security_contribution"
    reform: Any = Reform.from_dict({f"{path}[{i}].threshold": {"2020": 0} for i in (0, 1)})
    tree = reform(CountryTaxBenefitSystem()).parameters
    scale = tree(2020).taxes.social_security_contribution
    assert scale.thresholds == [0, 0, 12400]
    assert scale.rates == [0.02, 0.06, 0.12]
    assert [(b.threshold, b.rate) for b in scale.brackets] == [
        (0, 0.02),
        (0, 0.06),
        (12400, 0.12),
    ]
