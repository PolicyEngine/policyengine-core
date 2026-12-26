"""Successive edits to a reform build on its own parameter tree."""

import pickle
from typing import Any

import pytest

from policyengine_core.parameters import ParameterNode
from policyengine_core.reforms import Reform

DATE = "2017-01-01"


def raise_income(tree: Any) -> ParameterNode:
    tree.benefits.basic_income.update(period="2017", value=800)
    return tree


def raise_tax(tree: Any) -> ParameterNode:
    tree.taxes.income_tax_rate.update(period="2017", value=0.3)
    return tree


def amounts(system: Any) -> tuple[float, float]:
    values = system.parameters(DATE)
    return values.benefits.basic_income, values.taxes.income_tax_rate


class IncomeAndTax(Reform):
    def apply(self) -> None:
        raise_income(self.parameters)
        self.modify_parameters(raise_tax)


def test_direct_edit_then_modifier(isolated_tax_benefit_system):
    reform = IncomeAndTax(isolated_tax_benefit_system)
    assert amounts(reform) == pytest.approx((800, 0.3))


@pytest.mark.parametrize("reverse", [False, True])
def test_two_modifiers(isolated_tax_benefit_system, reverse):
    class TwoChanges(Reform):
        def apply(self) -> None:
            changes = (raise_income, raise_tax)
            for change in reversed(changes) if reverse else changes:
                self.modify_parameters(change)

    assert amounts(TwoChanges(isolated_tax_benefit_system)) == pytest.approx((800, 0.3))


def test_later_change_wins(isolated_tax_benefit_system):
    def lower_income(tree: Any) -> ParameterNode:
        tree.benefits.basic_income.update(period="2017", value=400)
        return tree

    reform = IncomeAndTax(isolated_tax_benefit_system)
    reform.modify_parameters(lower_income)
    assert amounts(reform) == pytest.approx((400, 0.3))


def test_instance_matches_apply_reform_set(isolated_tax_benefit_system):
    system = isolated_tax_benefit_system
    reform = IncomeAndTax(system)
    system.apply_reform_set(IncomeAndTax)
    assert amounts(reform) == amounts(system)


def test_stacked_reforms(isolated_tax_benefit_system):
    class HigherIncome(Reform):
        def apply(self) -> None:
            self.modify_parameters(raise_income)

    class HigherTax(Reform):
        def apply(self) -> None:
            self.modify_parameters(raise_tax)

    first = HigherIncome(isolated_tax_benefit_system)
    before = pickle.dumps(first.parameters)
    second = HigherTax(first)
    assert amounts(second) == pytest.approx((800, 0.3))
    assert pickle.dumps(first.parameters) == before


def nested_objects(tree: Any) -> tuple[Any, ...]:
    leaf = tree.benefits.basic_income
    scale = tree.taxes.social_security_contribution
    return tree, leaf, leaf.values_list[0], scale, scale.brackets[0]


@pytest.mark.parametrize("direct_first", [False, True])
def test_nested_edits_leave_baseline_intact(isolated_tax_benefit_system, direct_first):
    baseline = isolated_tax_benefit_system
    tree = baseline.parameters
    tree.benefits.basic_income.update(period="2017", value=700)
    for obj in nested_objects(tree):
        obj.metadata["nested"] = [{"items": []}]
    leaf = tree.benefits.basic_income
    leaf.values_list[0].value = [{"items": []}]
    leaf.values_list[1].value = {"items": [[]]}
    before = pickle.dumps(tree)

    def edit(root: Any) -> ParameterNode:
        for obj in nested_objects(root):
            obj.metadata["nested"][0]["items"].append(1)
        values = root.benefits.basic_income.values_list
        values[0].value[0]["items"].append(2)
        values[1].value["items"][0].append(3)
        brackets = root.taxes.social_security_contribution.brackets
        brackets[0].loaded_values["rate"][DATE] = 0.5
        brackets.pop()
        root.add_child("extra", ParameterNode("extra", data={}))
        del root.children["benefits"]
        del root.benefits
        return root

    class NestedChanges(Reform):
        def apply(self) -> None:
            if direct_first:
                raise_tax(self.parameters)
            self.modify_parameters(edit)

    reform = NestedChanges(baseline)
    assert reform.parameters is not None
    assert "extra" in reform.parameters.children
    assert "benefits" not in reform.parameters.children
    assert pickle.dumps(tree) == before


def test_failed_modifier_keeps_current_tree(isolated_tax_benefit_system):
    reform = IncomeAndTax(isolated_tax_benefit_system)
    original = reform.parameters
    before = pickle.dumps(original)

    def fail(tree: Any) -> ParameterNode:
        tree.metadata["partial"] = True
        tree.benefits.basic_income.update(period="2017", value=0)
        message = "abort"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="abort"):
        reform.modify_parameters(fail)
    assert reform.parameters is original
    assert pickle.dumps(original) == before


def test_previously_read_dates(isolated_tax_benefit_system):
    baseline = isolated_tax_benefit_system
    for year in (2016, 2017, 2018):
        baseline.get_parameters_at_instant(f"{year}-01-01")
    # Pickling resolves lazy children and populates their date caches.
    pickle.dumps(baseline.parameters)
    before = pickle.dumps(baseline.parameters)
    reform = IncomeAndTax(baseline)
    assert amounts(reform) == pytest.approx((800, 0.3))
    assert pickle.dumps(baseline.parameters) == before
