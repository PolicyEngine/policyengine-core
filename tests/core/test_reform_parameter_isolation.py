"""Regression test: Reform must not mutate baseline parameters (C4).

The ``Reform`` base class previously stored a reference to the baseline's
``parameters`` tree and shared its ``_parameters_at_instant_cache``. Any
direct parameter mutation inside ``apply()`` therefore mutated the baseline
too, and stale cached ``ParameterNodeAtInstant`` objects kept serving the
baseline's pre-reform view.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from policyengine_core.country_template.reforms.modify_social_security_taxation import (
    modify_social_security_taxation,
)
from policyengine_core.model_api import Reform
from policyengine_core.parameters import ParameterNodeAtInstant
from policyengine_core.periods import Instant
from policyengine_core.taxscales import MarginalRateTaxScale

if TYPE_CHECKING:
    from policyengine_core.parameters import ParameterNode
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
