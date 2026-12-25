"""When a parameter tree gives values it cached, and when it reads them again.

Every member of a tree refers to one state, whose version each change raises.
A cached node at an instant is given again only at the version it was made at.
"""

from __future__ import annotations

import copy
import gc
from typing import Any

import pytest

from policyengine_core.country_template import entities
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterNodeAtInstant,
    ParameterScale,
)
from policyengine_core.parameters._tree_state import tree_state
from policyengine_core.periods import Instant
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tracers import FullTracer, TracingParameterNodeAtInstant

DATE = "2021-01-01"
INSTANT = Instant((2021, 1, 1))


def small_tree() -> Any:
    return ParameterNode(
        data={
            "group": {
                "rate": {"2020-01-01": 1},
                "scale": {
                    "brackets": [
                        {"threshold": {"2020-01-01": 0}, "rate": {"2020-01-01": 0.1}}
                    ]
                },
            },
            "other": {"amount": {"2020-01-01": 10}},
        }
    )


def test_unchanged_tree_gives_the_node_it_holds():
    tree = small_tree()

    assert tree(DATE) is tree(DATE)
    assert tree(DATE).group is tree.group(DATE)


@pytest.mark.parametrize("missing_link", ["rate", "group"])
def test_change_is_read_where_a_parent_link_is_missing(missing_link):
    """The members a node read share its tree's state, whatever their parent says."""
    tree = small_tree()
    member = tree.group if missing_link == "group" else tree.group.rate
    member.parent = None
    assert tree(DATE).group.rate == 1

    tree.group.rate.update(start=DATE, value=2)

    assert tree(DATE).group.rate == 2
    assert tree.group(DATE).rate == 2


def assign_values(tree: Any) -> None:
    values = copy.deepcopy(tree.group.rate.values_list)
    values[0].value = 2
    tree.group.rate.values_list = values


def add_a_parameter(tree: Any) -> None:
    tree.group.add_child("added", Parameter("group.added", {"2020-01-01": 5}))


def replace_a_parameter(tree: Any) -> None:
    tree.group._replace_child("rate", Parameter("group.rate", {"2020-01-01": 2}))


def assign_brackets(tree: Any) -> None:
    tree.group.scale.brackets = ParameterScale(
        "group.scale",
        {"brackets": [{"threshold": {"2020-01-01": 0}, "rate": {"2020-01-01": 0.2}}]},
        "scale.yaml",
    ).brackets


@pytest.mark.parametrize(
    "change",
    [
        assign_values,
        add_a_parameter,
        replace_a_parameter,
        assign_brackets,
        lambda tree: tree.group.rate.update(start=DATE, value=2),
        lambda tree: tree.group.rate.mark_as_modified(),
        lambda tree: tree.group.clear_parent_cache(),
    ],
)
def test_each_kind_of_change_makes_every_node_be_read_again(change):
    tree = small_tree()
    held = tree(DATE)
    held_group = held.group
    version = tree._change_count

    change(tree)

    assert tree(DATE) is not held
    assert tree(DATE).group is not held_group
    assert tree._change_count > version


def test_change_far_below_the_top_counts_there():
    """Also below nodes that nothing has read, which have no state yet."""
    tree: Any = ParameterNode(
        data={"first": {"second": {"third": {"fourth": {"rate": {"2020-01-01": 1}}}}}}
    )
    held = tree(DATE)
    changes_before = tree._change_count

    tree.first.second.third.fourth.add_child(
        "added", Parameter("added", data={"2020-01-01": 2})
    )

    assert tree._change_count > changes_before
    assert tree(DATE) is not held
    assert tree(DATE).first.second.third.fourth.added == 2


def test_nodes_from_before_a_change_are_dropped():
    """A tree that changes often doesn't keep a node for each earlier version."""
    tree = small_tree()
    for year in range(2020, 2030):
        tree(f"{year}-01-01")
    assert len(tree._at_instant_cache) == 10

    tree.group.rate.update(start=DATE, value=2)
    tree(DATE)

    assert list(tree._at_instant_cache) == [DATE]


def test_copy_made_from_the_attributes_is_a_tree_of_its_own():
    """Country packages copy ``__dict__``, which holds no state."""
    tree = small_tree()
    tree(DATE)

    copied: Any = object.__new__(ParameterNode)
    copied.__dict__.update(tree.other.__dict__)
    copied.children = {}
    copied.parent = None

    assert tree_state(copied) is not tree_state(tree.other)


def test_trees_that_share_members_are_read_again_together():
    """Two top nodes can hold the same children, which have only one parent."""
    first = small_tree()
    second = ParameterNode(data={})
    second.children["group"] = first.group
    assert (first(DATE).group.rate, second(DATE).group.rate) == (1, 1)

    first.group.rate.update(start=DATE, value=2)
    assert (first(DATE).group.rate, second(DATE).group.rate) == (2, 2)

    # A change in what they don't share leaves the other's nodes current.
    held = second(DATE)
    first.other.amount.update(start=DATE, value=20)
    second.add_child("own", Parameter("own", {"2020-01-01": 5}))
    assert second(DATE) is not held
    assert second(DATE).own == 5


def test_tree_whose_child_moved_is_read_again():
    """A child added to another tree is shared from then on, though both read it."""
    first, second = small_tree(), ParameterNode(data={"more": {"x": {"2020-01-01": 1}}})
    assert first(DATE).group.rate == 1
    assert second(DATE).more.x == 1
    first.merge(second)
    assert first(DATE).more.x == 1

    first.more.x.update(start=INSTANT, value=5)

    assert first(DATE).more.x == 5
    assert second(DATE).more.x == 5


def test_bracket_in_two_scales_is_read_again_in_both():
    first, second = small_tree(), small_tree()
    bracket = first.group.scale.brackets[0].clone()
    first.group.scale.brackets = [bracket]
    second.group.scale.brackets = [bracket]
    assert first(DATE).group.scale.rates == [0.1]
    assert second(DATE).group.scale.rates == [0.1]

    bracket.rate.update(start=INSTANT, value=0.7)

    assert first(DATE).group.scale.rates == [0.7]
    assert second(DATE).group.scale.rates == [0.7]


def test_tree_no_longer_used_is_not_kept_by_one_it_shared_members_with():
    first = small_tree()
    second = ParameterNode(data={})
    second.children["group"] = first.group
    second(DATE)
    state = tree_state(first)
    assert len(state.readers()) == 1

    del second
    gc.collect()

    assert state.readers() == []


def test_traced_reads_leave_plain_nodes_in_the_tree():
    """A node that records reads is made for each read."""
    tree = small_tree()
    tree.trace = True
    tree.tracer = FullTracer()
    tree.branch_name = "default"

    first, second = tree(DATE), tree(DATE)

    assert type(first) is type(second) is TracingParameterNodeAtInstant
    assert first is not second
    assert first.parameter_node_at_instant is second.parameter_node_at_instant
    assert type(tree._at_instant_cache[DATE]) is ParameterNodeAtInstant
    tree.trace = False
    assert tree(DATE) is first.parameter_node_at_instant


class CountryCache(dict):
    """A country package's own cache of nodes."""


def test_country_cache_is_filled_and_read():
    """An object a country put on a tree or a system holds what is given."""
    system = TaxBenefitSystem(entities.entities)
    tree = system.parameters = small_tree()
    tree.trace = True
    tree.tracer = FullTracer()
    tree._at_instant_cache = CountryCache()
    system._parameters_at_instant_cache = CountryCache()

    given = system.get_parameters_at_instant(INSTANT)

    assert type(tree._at_instant_cache[DATE]) is TracingParameterNodeAtInstant
    assert tree(DATE) is given
    assert list(system._parameters_at_instant_cache.values()) == [given]
    assert system.get_parameters_at_instant(INSTANT) is given


def test_node_in_a_country_cache_is_read_again_after_a_change():
    tree = small_tree()
    tree._at_instant_cache = CountryCache()
    held = tree(DATE)

    tree.group.rate.update(start=DATE, value=2)

    assert tree(DATE) is not held
    assert tree(DATE).group.rate == 2


def test_system_gives_the_node_its_tree_holds():
    """Core fills no second cache on the system."""
    system = TaxBenefitSystem(entities.entities)
    tree = system.parameters = small_tree()

    given: Any = system.get_parameters_at_instant(INSTANT)

    assert given is tree(DATE)
    assert system._parameters_at_instant_cache == {}
    tree.group.rate.update(start=DATE, value=2)
    changed: Any = system.get_parameters_at_instant(INSTANT)
    assert changed.group.rate == 2


def test_modifier_that_edits_lists_in_place_is_read_again():
    """``modify_parameters`` raises the version for edits that don't."""
    system = TaxBenefitSystem(entities.entities)
    tree = system.parameters = small_tree()
    assert tree(DATE).group.rate == 1

    def edit_in_place(parameters: Any) -> ParameterNode:
        parameters.group.rate.values_list[0].value = 2
        return parameters

    system.modify_parameters(edit_in_place)

    assert tree(DATE).group.rate == 2
