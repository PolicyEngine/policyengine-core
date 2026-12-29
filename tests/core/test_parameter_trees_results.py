"""Results of the parameter-tree comparison in ``simulations._parameter_trees``.

These tests fix what ``_canonical_value``, ``_typed_form``,
``compare_parameter_trees`` and ``_garbage_collection_paused`` return and
change, for inputs that reach each of their branches, so that splitting them
into smaller functions keeps every result.
"""

import contextlib
import datetime
import gc

import numpy as np
import pytest

from policyengine_core.parameters import Parameter, ParameterNode, get_parameter
from policyengine_core.simulations._parameter_trees import (
    ParameterChanges,
    _canonical_value,
    _garbage_collection_paused,
    _typed_form,
    compare_parameter_trees,
)

NAN = float("nan")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, ("bool", True)),
        (np.False_, ("bool", False)),
        (3, ("number", 3)),
        (np.int64(4), ("number", 4)),
        (1.0, ("number", 1)),
        (np.float64(-2.0), ("number", -2)),
        (np.float32(2.5), ("number", 2.5)),
        (NAN, ("nan",)),
        (np.float32(NAN), ("nan",)),
        (np.float64(NAN), ("nan",)),
        (float("inf"), ("number", float("inf"))),
        ("text", ("str", "text")),
        (np.array([1, 2.5]), ("list", (("number", 1), ("number", 2.5)))),
        (np.array([NAN]), ("list", (("nan",),))),
        (
            [1, (True, None)],
            ("list", (("number", 1), ("list", (("bool", True), None)))),
        ),
        ((), ("list", ())),
        (
            {"b": 1, "a": [2]},
            (
                "dict",
                (
                    (("str", "a"), ("list", (("number", 2),))),
                    (("str", "b"), ("number", 1)),
                ),
            ),
        ),
        (
            datetime.date(2020, 1, 2),
            ("other", "date", "datetime.date(2020, 1, 2)"),
        ),
    ],
)
def test_canonical_value_of_each_type(value, expected):
    assert _canonical_value(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (NAN, ("float", "nan")),
        (np.float32(NAN), ("float32", "nan")),
        (np.float64(NAN), ("float64", "nan")),
        (np.float16(NAN), ("float16", "nan")),
        (1.5, ("float", 1.5)),
        (np.float64(2.0), ("float64", 2.0)),
        (float("inf"), ("float", float("inf"))),
        (3, ("int", 3)),
        ("text", ("str", "text")),
        ([NAN, 1], ("list", (("float", "nan"), ("int", 1)))),
        ((True,), ("tuple", (("bool", True),))),
        (
            np.array([1.0, NAN]),
            ("ndarray", "<f8", (2,), ("list", (("float", 1.0), ("float", "nan")))),
        ),
        (
            {"b": NAN, "a": 1},
            ("dict", ((("str", "a"), ("int", 1)), (("str", "b"), ("float", "nan")))),
        ),
    ],
)
def test_typed_form_of_each_type(value, expected):
    assert _typed_form(value) == expected


def test_typed_forms_of_nan_items_are_equal():
    assert _typed_form([NAN]) == _typed_form([float("nan")])
    assert _typed_form([np.float32(NAN)]) != _typed_form([NAN])


def _tree(rate, abolished, extra_taxes):
    """Build a parameter tree for the comparison tests.

    It holds an abolition switch, a switch outside ``gov.abolitions``, a
    deeper path under it, a rate and the parameters ``extra_taxes`` adds
    under ``taxes``.
    """
    data = {
        "gov": {
            "abolitions": {
                "income_tax": {"values": {"2000-01-01": abolished}},
                "group": {"member": {"values": {"2000-01-01": False}}},
            },
            "other": {"switch": {"values": {"2000-01-01": rate}}},
        },
        "taxes": {
            "rate": {"values": {"2010-01-01": rate}},
            "whole": {"values": {"2010-01-01": 1}},
            **extra_taxes,
        },
    }
    return ParameterNode("", data=data)


def taxes_node(tree):
    taxes = tree.children["taxes"]
    assert isinstance(taxes, ParameterNode)
    return taxes


def test_comparing_a_tree_with_itself_finds_no_change():
    tree = _tree(0.1, abolished=False, extra_taxes={})
    assert compare_parameter_trees(tree, tree) == ParameterChanges()


def test_equal_trees_built_apart_differ_in_nothing():
    current_law = _tree(0.1, abolished=False, extra_taxes={})
    reform = _tree(0.1, abolished=False, extra_taxes={})
    # 1 and 1.0 give a formula the same value.
    get_parameter(reform, "taxes.whole").values_list[0].value = 1.0
    assert compare_parameter_trees(reform, current_law) == ParameterChanges()


def test_changed_added_and_removed_paths_and_abolished_variables():
    current_law = _tree(
        0.1,
        abolished=False,
        extra_taxes={"old_rate": {"values": {"2010-01-01": 0.3}}},
    )
    taxes_node(current_law).add_child(
        "kept_name",
        Parameter("old.kept_name", data={"values": {"2010-01-01": 1}}),
    )
    taxes_node(current_law).add_child(
        "removed_name",
        Parameter("old.removed_name", data={"values": {"2010-01-01": 1}}),
    )
    reform = _tree(
        0.2,
        abolished=True,
        extra_taxes={"new_node": {"leaf": {"values": {"2010-01-01": 0.3}}}},
    )
    get_parameter(reform, "gov.abolitions.group.member").values_list[0].value = True
    taxes_node(reform).add_child(
        "kept_name",
        Parameter("new.kept_name", data={"values": {"2010-01-01": 2}}),
    )
    taxes_node(reform).add_child(
        "added_name",
        Parameter("new.added_name", data={"values": {"2010-01-01": 5}}),
    )

    changes = compare_parameter_trees(reform, current_law)

    assert changes == ParameterChanges(
        changed_paths=frozenset(
            {
                "gov.abolitions.income_tax",
                "gov.abolitions.group.member",
                "gov.other.switch",
                "taxes.rate",
                "taxes.old_rate",
                "taxes.new_node",
                "taxes.new_node.leaf",
                "taxes.kept_name",
                "old.kept_name",
                "new.kept_name",
                "taxes.removed_name",
                "old.removed_name",
                "taxes.added_name",
                "new.added_name",
            }
        ),
        added_paths=frozenset(
            {"taxes.new_node", "taxes.new_node.leaf", "taxes.added_name"}
        ),
        abolished_variables=frozenset({"income_tax"}),
    )


def test_a_changed_switch_outside_the_abolitions_node_abolishes_nothing():
    current_law = ParameterNode(
        "", data={"gov": {"abolished": {"x": {"values": {"2000-01-01": False}}}}}
    )
    reform = ParameterNode(
        "", data={"gov": {"abolished": {"x": {"values": {"2000-01-01": True}}}}}
    )
    changes = compare_parameter_trees(reform, current_law)
    assert changes.changed_paths == frozenset({"gov.abolished.x"})
    assert changes.abolished_variables == frozenset()


def _set_garbage_collection(*, enabled):
    if enabled:
        gc.enable()
    else:
        gc.disable()


def test_pauses_keep_the_collector_off_until_the_last_ends():
    enabled_before = gc.isenabled()
    try:
        gc.enable()
        first = contextlib.ExitStack()
        second = contextlib.ExitStack()
        # Leaving the ``with`` closes ``second`` last; ``first`` closes earlier.
        with second, first:
            first.enter_context(_garbage_collection_paused())
            assert not gc.isenabled()
            second.enter_context(_garbage_collection_paused())
            first.close()
            assert not gc.isenabled()
        assert gc.isenabled()
    finally:
        _set_garbage_collection(enabled=enabled_before)


def _raise_inside_nested_pauses(collector_states):
    with _garbage_collection_paused():
        with _garbage_collection_paused():
            collector_states.append(gc.isenabled())
        collector_states.append(gc.isenabled())
        msg = "inside"
        raise KeyError(msg)


def test_nested_pauses_turn_the_collector_back_on_after_an_error():
    enabled_before = gc.isenabled()
    collector_states = []
    try:
        gc.enable()
        with pytest.raises(KeyError, match="inside"):
            _raise_inside_nested_pauses(collector_states)
        assert collector_states == [False, False]
        assert gc.isenabled()
    finally:
        _set_garbage_collection(enabled=enabled_before)


def test_a_pause_leaves_a_collector_that_was_off_turned_off():
    enabled_before = gc.isenabled()
    try:
        gc.disable()
        with _garbage_collection_paused():
            assert not gc.isenabled()
        assert not gc.isenabled()
        gc.enable()
        with _garbage_collection_paused():
            assert not gc.isenabled()
        assert gc.isenabled()
    finally:
        _set_garbage_collection(enabled=enabled_before)
