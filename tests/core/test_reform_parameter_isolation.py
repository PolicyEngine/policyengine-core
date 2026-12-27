"""Regression test: Reform must not mutate baseline parameters (C4).

The ``Reform`` base class previously stored a reference to the baseline's
``parameters`` tree and shared its ``_parameters_at_instant_cache``. Any
direct parameter mutation inside ``apply()`` therefore mutated the baseline
too, and stale cached ``ParameterNodeAtInstant`` objects kept serving the
baseline's pre-reform view.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest

from policyengine_core.country_template.reforms.modify_social_security_taxation import (
    modify_social_security_taxation,
)
from policyengine_core.model_api import Reform
from policyengine_core.parameters import ParameterNode, ParameterNodeAtInstant
from policyengine_core.parameters.parameter_node import deepcopy_without_reads
from policyengine_core.periods import Instant
from policyengine_core.taxscales import MarginalRateTaxScale

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


def _social_security_scale(
    system: TaxBenefitSystem, year: int = 2017
) -> MarginalRateTaxScale:
    taxes = system.get_parameters_at_instant(Instant((year, 1, 1))).taxes
    assert isinstance(taxes, ParameterNodeAtInstant)
    scale = taxes.social_security_contribution
    assert isinstance(scale, MarginalRateTaxScale)
    return scale


def test_modify_parameters_refreshes_scale_and_brackets(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    system = isolated_tax_benefit_system
    assert _social_security_scale(system).thresholds == [0, 6000, 12400]

    system.modify_parameters(modify_social_security_taxation.modify_brackets)

    scale = _social_security_scale(system)
    assert scale.thresholds == [6000, 12400, 40000]
    assert scale.rates == pytest.approx([0.16, 0.12, 0.4])


def test_reform_refreshes_copied_scale_and_preserves_baseline(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    baseline = isolated_tax_benefit_system
    original = _social_security_scale(baseline)
    assert original.thresholds == [0, 6000, 12400]

    reform = modify_social_security_taxation(baseline)

    scale = _social_security_scale(reform)
    assert scale.thresholds == [6000, 12400, 40000]
    assert scale.rates == pytest.approx([0.16, 0.12, 0.4])
    assert _social_security_scale(baseline) is original
    # A previously unread date would expose an edit hidden by the original cache.
    unchanged = _social_security_scale(baseline, 2018)
    assert unchanged.thresholds == [0, 6000, 12400]
    assert unchanged.rates == pytest.approx([0.02, 0.06, 0.12])


def test_failed_modifier_refreshes_a_tree_with_a_cycle(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    system = isolated_tax_benefit_system
    assert _social_security_scale(system).thresholds == [0, 6000, 12400]

    def edit_then_fail(parameters: ParameterNode) -> ParameterNode:
        modify_social_security_taxation.modify_brackets(parameters)
        parameters.children["loop"] = parameters
        message = "brackets changed"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="brackets changed"):
        system.modify_parameters(edit_then_fail)

    assert system.parameters is not None
    del system.parameters.children["loop"]
    assert _social_security_scale(system).thresholds == [6000, 12400, 40000]


def _parameters(system: TaxBenefitSystem) -> Any:
    """Return a system's parameter tree, typed so that its children can be read."""
    assert system.parameters is not None
    return system.parameters


def _cached_dates(parameters: ParameterNode) -> list[tuple[str, int]]:
    """How many dates each parameter node of a tree holds a node at instant for."""
    cached = [(parameters.name, len(parameters._at_instant_cache))]
    for child in parameters.children.values():
        if isinstance(child, ParameterNode):
            cached.extend(_cached_dates(child))
    return cached


def test_modify_parameters_does_not_copy_the_dates_already_read(
    isolated_tax_benefit_system: TaxBenefitSystem,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = isolated_tax_benefit_system
    for year in range(2010, 2030):
        _social_security_scale(baseline, year)
    read_before = _cached_dates(_parameters(baseline))
    assert ("taxes", 20) in read_before
    received = []

    def raise_income_tax(parameters: Any) -> ParameterNode:
        received.extend(_cached_dates(parameters))
        # The copy still resolves its own parameters while it is being changed.
        assert parameters("2017-01-01").taxes.income_tax_rate == pytest.approx(0.15)
        parameters.taxes.income_tax_rate.update(period="year:2017:1", value=0.3)
        return parameters

    class HigherIncomeTax(Reform):
        def apply(self) -> None:
            self.modify_parameters(raise_income_tax)

    def refuse(node: ParameterNodeAtInstant, memo: dict) -> None:
        message = f"copied {node._name}"
        raise AssertionError(message)

    monkeypatch.setattr(ParameterNodeAtInstant, "__deepcopy__", refuse, raising=False)
    reform = HigherIncomeTax(baseline)

    assert received == [(name, 0) for name, _ in read_before]
    assert _cached_dates(_parameters(baseline)) == read_before
    current = _parameters(baseline)("2017-01-01")
    assert current.taxes.income_tax_rate == pytest.approx(0.15)
    reformed = _parameters(reform)("2017-01-01")
    assert reformed.taxes.income_tax_rate == pytest.approx(0.3)


@pytest.mark.parametrize("dates_read", [(), ("2017-01-01",)])
def test_a_modifier_reads_the_same_values_whatever_was_read_before(
    isolated_tax_benefit_system: TaxBenefitSystem,
    dates_read: tuple[str, ...],
) -> None:
    """Check that dates read from the baseline don't decide what a modifier reads."""
    baseline = isolated_tax_benefit_system
    for date in dates_read:
        current = _parameters(baseline)(date)
        assert current.taxes.income_tax_rate == pytest.approx(0.15)
        assert current.benefits.basic_income == pytest.approx(600)
    read = []

    def edit_then_read(parameters: Any) -> ParameterNode:
        held = parameters("2017-01-01")
        parameters.taxes.income_tax_rate.update(period="year:2017:1", value=0.3)
        read.append(held.taxes.income_tax_rate)
        for value in parameters.benefits.basic_income.values_list:
            value.value = 25
        read.append(parameters("2017-01-01").benefits.basic_income)
        return parameters

    class HigherTaxAndLowerIncome(Reform):
        def apply(self) -> None:
            self.modify_parameters(edit_then_read)

    HigherTaxAndLowerIncome(baseline)

    assert read == pytest.approx([0.3, 25])


def test_modify_parameters_skips_the_dates_a_shallow_copy_shares(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    """A top node's shallow copy shares children whose parent is the original."""
    original = _parameters(isolated_tax_benefit_system)
    original("2017-01-01")
    # A tree saved with pickle comes back with a plain dictionary.
    original._at_instant_cache = dict(original._at_instant_cache)
    shared = copy.copy(original)
    shared._at_instant_cache = {}
    assert shared.taxes.parent is original

    copied = deepcopy_without_reads(shared)

    assert copied.taxes.parent is not original
    assert not copied.taxes.parent._at_instant_cache
    assert original._at_instant_cache


class CountryCache(dict):
    """A country package's own kind of cache, which holds more than the nodes."""

    def __init__(self, label: str = "") -> None:
        super().__init__()
        self.label = label


def test_modify_parameters_keeps_a_cache_of_another_kind(
    isolated_tax_benefit_system: TaxBenefitSystem,
) -> None:
    parameters = _parameters(isolated_tax_benefit_system)
    parameters._at_instant_cache = CountryCache("kept")
    parameters("2017-01-01")

    copied = deepcopy_without_reads(parameters)._at_instant_cache

    assert copied is not parameters._at_instant_cache
    assert isinstance(copied, CountryCache)
    assert copied.label == "kept"
    assert copied.keys() == parameters._at_instant_cache.keys()
    assert copied


def test_reform_direct_parameter_mutation_does_not_leak_to_baseline(
    tax_benefit_system,
):
    # Record the baseline's basic income value at a known instant.
    baseline_param = tax_benefit_system.parameters.benefits.basic_income
    baseline_value_before = baseline_param("2017-01-01")

    class BasicIncomeRaised(Reform):
        def apply(self):
            # Directly mutate self.parameters, the exact pattern users follow
            # when writing reforms without the ``modify_parameters`` helper.
            self.parameters.benefits.basic_income.update(
                period="year:2000:100",
                value=baseline_value_before * 2,
            )

    reform = BasicIncomeRaised(tax_benefit_system)

    # The reform tree must see the new value.
    assert reform.parameters.benefits.basic_income("2017-01-01") == (
        baseline_value_before * 2
    )
    # The baseline must be untouched.
    assert (
        tax_benefit_system.parameters.benefits.basic_income("2017-01-01")
        == baseline_value_before
    )


def test_reform_has_independent_parameters_at_instant_cache(tax_benefit_system):
    # Prime the baseline cache.
    tax_benefit_system.get_parameters_at_instant("2017-01-01")
    cached_before = tax_benefit_system._parameters_at_instant_cache

    class NoOp(Reform):
        def apply(self):
            pass

    reform = NoOp(tax_benefit_system)
    # The reform must NOT share the cache dict with the baseline;
    # otherwise parameter mutations under the reform would still be served
    # from cached baseline snapshots.
    assert reform._parameters_at_instant_cache is not cached_before
