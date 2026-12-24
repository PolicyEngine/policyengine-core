import os
from pathlib import Path

from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import instant

BASE_DIR = str(Path(os.path.abspath(__file__)).parent)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps
year = 2016


def test_clone():
    path = str(Path(BASE_DIR) / "filesystem_hierarchy")
    parameters = ParameterNode("", directory_path=path)
    parameters_at_instant = parameters("2016-01-01")
    assert parameters_at_instant.node1.param == 1.0
    clone = parameters.clone()
    clone_at_instant = clone("2016-01-01")
    assert clone_at_instant.node1.param == 1.0
    assert id(clone) != id(parameters)
    assert id(clone.node1) != id(parameters.node1)
    assert id(clone.node1.param) != id(parameters.node1.param)


def test_clone_parameter(tax_benefit_system):
    param = tax_benefit_system.parameters.taxes.income_tax_rate
    clone = param.clone()

    assert clone is not param
    assert clone.values_list is not param.values_list
    assert clone.values_list[0] is not param.values_list[0]

    assert clone.values_list == param.values_list


def test_clone_parameter_node(tax_benefit_system):
    node = tax_benefit_system.parameters.taxes
    clone = node.clone()

    assert clone is not node
    assert clone.income_tax_rate is not node.income_tax_rate
    assert clone.children["income_tax_rate"] is not node.children["income_tax_rate"]


def test_clone_scale(tax_benefit_system):
    scale = tax_benefit_system.parameters.taxes.social_security_contribution
    clone = scale.clone()

    assert clone.brackets[0] is not scale.brackets[0]
    assert clone.brackets[0].rate is not scale.brackets[0].rate


def test_deep_edit(tax_benefit_system):
    parameters = tax_benefit_system.parameters
    clone = parameters.clone()

    param = parameters.taxes.income_tax_rate
    clone_param = clone.taxes.income_tax_rate

    original_value = param.values_list[0].value
    clone_param.values_list[0].value = 100
    assert param.values_list[0].value == original_value

    scale = parameters.taxes.social_security_contribution
    clone_scale = clone.taxes.social_security_contribution

    original_scale_value = scale.brackets[0].rate.values_list[0].value
    clone_scale.brackets[0].rate.values_list[0].value = 10

    assert scale.brackets[0].rate.values_list[0].value == original_scale_value


def test_clone_parent_references(tax_benefit_system):
    """Cloned children should reference the cloned parent, not the original."""
    parameters = tax_benefit_system.parameters
    clone = parameters.clone()

    # Parameter's parent should be the cloned node, not the original
    assert clone.taxes.income_tax_rate.parent is clone.taxes
    assert clone.taxes.income_tax_rate.parent is not parameters.taxes

    # Nested node's parent should be the cloned root, not the original
    assert clone.taxes.parent is clone
    assert clone.taxes.parent is not parameters


def test_clone_scale_parent_references(tax_benefit_system):
    """Cloned scale brackets should reference the cloned scale, not the original."""
    scale = tax_benefit_system.parameters.taxes.social_security_contribution
    clone = scale.clone()

    for bracket in clone.brackets:
        assert bracket.parent is clone
        assert bracket.parent is not scale


def test_clone_update_invalidates_cloned_cache(tax_benefit_system):
    """Check that ``parameter.update()`` on a cloned tree clears the clone's cache.

    The update should invalidate the clone's cache, not the original's. This is
    the bug that caused NJ reform calculations to silently return null on
    API v1 (PolicyEngine/policyengine-us#7742).
    """
    parameters = tax_benefit_system.parameters
    clone = parameters.clone()

    # Read the original value to populate the clone's cache
    original_rate = clone("2015-01-01").taxes.income_tax_rate
    assert original_rate == 0.15

    # Update the cloned parameter (simulating the API's reform path)
    clone.taxes.income_tax_rate.update(
        start=instant("2015-01-01"),
        stop=instant("2015-12-31"),
        value=0.42,
    )

    # The clone should reflect the updated value, not serve stale cache
    updated_rate = clone("2015-01-01").taxes.income_tax_rate
    assert updated_rate == 0.42

    # The original should be unaffected
    assert parameters("2015-01-01").taxes.income_tax_rate == 0.15
