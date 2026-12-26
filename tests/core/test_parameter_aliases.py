"""Country declarations apply to reads, updates and reforms."""

from typing import Any

import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.parameters import get_parameter
from policyengine_core.reforms import Reform


class Country(CountryTaxBenefitSystem):
    parameter_aliases = {
        "taxes.old": "taxes.income_tax_rate",
        "legacy.rate": "taxes.income_tax_rate",
        "contributions": "taxes.social_security_contribution",
        "tax": "taxes",
    }
    removed_parameters = {"taxes.gone": "Use the new formula"}


def test_alias_reads_and_updates():
    tree: Any = Country().parameters
    rate = tree.taxes.income_tax_rate
    assert tree.get_child("taxes.old") is get_parameter(tree, "legacy.rate") is rate
    assert tree.tax.old is tree["taxes"]["old"] is tree.legacy.rate is rate
    assert tree.get_child("contributions[1].rate") is tree.contributions[1].rate
    assert tree(2020).taxes.old == rate(2020)
    tree.taxes.old.update(period="2020", value=0.321)
    instant = tree(2020)
    assert instant.legacy.rate == instant.tax.old == rate(2020) == 0.321
    assert "old" not in list(instant.taxes)
    assert instant["taxes"]["old"] == 0.321
    assert instant.contributions is instant.taxes.social_security_contribution
    assert not {"old", "gone"} & tree.taxes.children.keys()
    assert "legacy" not in tree.children
    names = {node.name for node in tree.get_descendants()}
    assert Country.parameter_aliases is not None
    assert Country.removed_parameters is not None
    assert names.isdisjoint(Country.parameter_aliases)
    assert names.isdisjoint(Country.removed_parameters)


def test_reform_uses_own_tree():
    system: Any = Country()
    reform: Any = Reform.from_dict({"legacy.rate": {"2020": 0.123}})
    tree = reform(system).parameters
    assert tree.taxes.old is tree.taxes.income_tax_rate
    assert tree(2020).taxes.old == 0.123
    assert system.parameters(2020).taxes.old != 0.123


def test_alias_scale_reform_updates_the_declared_bracket():
    reform: Any = Reform.from_dict({"contributions[1].rate": {"2020": 0.25}})
    tree = reform(Country()).parameters
    assert tree(2020).taxes.social_security_contribution.brackets[1].rate == 0.25
    assert tree(2020).contributions.rates == [0.02, 0.25, 0.12]


def test_system_without_declarations():
    tree: Any = CountryTaxBenefitSystem().parameters
    with pytest.raises(AttributeError):
        _ = tree.taxes.old
    with pytest.raises(TypeError):
        _ = tree["taxes"]
    assert tree.taxes.income_tax_rate(2020) == tree(2020).taxes.income_tax_rate


@pytest.mark.parametrize(
    "read",
    [
        lambda p: p.get_child("taxes.gone"),
        lambda p: get_parameter(p, "taxes.gone"),
        lambda p: p.taxes.gone.update(period="2020", value=0),
        lambda p: p.taxes["gone"],
        lambda p: p(2020).taxes.gone,
        lambda p: p(2020).taxes["gone"],
        lambda p: _removed_reform(),
    ],
)
def test_removed(read):
    with pytest.raises(ValueError, match="Use the new formula") as error:
        read(Country().parameters)
    assert isinstance(error.value, AttributeError)


def _removed_reform():
    reform: Any = Reform.from_dict({"taxes.gone": 0})
    return reform(Country())
