"""Properties of ``modify_parameters`` on generated edits and reads.

* Fresh reads after the last modifier match a tree given the same edits
  without warming its caches. This also holds when the modifier raises.
* Both reform paths leave the same tree for edits independent of cached reads
  and parent links.
* A reform instance leaves the generated baseline and its caches unchanged.
* One modifier makes the same edits as two when their edits are independent
  of intermediate reads and parent links. Reads between calls see prior edits.
* One modifier on a cold baseline matches the former deep copy for the
  generated edits.

See #621 for cache behavior after direct edits without a modifier call.
"""

import copy

import pytest

# The smoke job installs Core without the dev extra but collects every module.
pytest.importorskip("hypothesis")

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from policyengine_core.parameters import ParameterNode  # noqa: E402
from policyengine_core.reforms import Reform  # noqa: E402
from tests.fixtures.parameter_metadata_clones import INSTANTS, snapshot  # noqa: E402
from tests.fixtures.reform_modifiers import (  # noqa: E402
    ModifierFailed,
    apply_steps,
    assert_keeps_its_cached_nodes,
    cached_nodes,
    modifier,
    new_system,
    reads,
    run_as_instance,
    run_in_place,
    system_reads,
    warm,
)

# Positions are taken modulo what the tree holds.
POSITIONS = st.integers(min_value=0, max_value=60)
YEARS = st.integers(2014, 2024)
NUMBERS = st.one_of(st.integers(0, 500), st.floats(0, 500, allow_nan=False))

EDITS = st.one_of(
    st.tuples(st.just("update"), POSITIONS, YEARS, NUMBERS),
    st.tuples(st.just("set value"), POSITIONS, POSITIONS, NUMBERS),
    st.tuples(st.just("remove value"), POSITIONS, POSITIONS),
    st.tuples(st.just("delete bracket"), POSITIONS, POSITIONS),
    st.tuples(st.just("append bracket"), POSITIONS, NUMBERS, NUMBERS),
    st.tuples(st.just("add child"), POSITIONS, NUMBERS),
    st.tuples(st.just("remove child"), POSITIONS, POSITIONS),
    st.tuples(
        st.just("set key"),
        POSITIONS,
        st.sampled_from(["label", "unit", "added"]),
        st.text(max_size=3),
    ),
    st.tuples(st.just("read"), POSITIONS),
)
EDIT_LISTS = st.lists(EDITS, max_size=4)
ENDINGS = st.sampled_from(["same tree", "deep copy", "clone", "no tree"])

MODIFY_STEPS = st.one_of(
    st.tuples(st.just("modify"), EDIT_LISTS, ENDINGS),
    st.tuples(st.just("dict"), YEARS, NUMBERS),
)
STEPS = st.lists(
    st.one_of(
        MODIFY_STEPS,
        st.tuples(st.just("direct"), EDITS),
        st.tuples(st.just("read"), POSITIONS),
    ),
    max_size=3,
)
PATHS = st.sampled_from([run_as_instance, run_in_place])
WARMED = st.lists(st.sampled_from(INSTANTS), unique=True).map(tuple)

_SETTINGS = dict(max_examples=200, deadline=None, derandomize=True)


def without_reads(steps):
    """The same steps, with nothing in them that can fill a cache."""
    kept = []
    for step in steps:
        if step[0] == "modify":
            edits = [edit for edit in step[1] if edit[0] != "read"]
            kept.append(("modify", edits, step[2]))
        elif step[0] == "direct":
            if step[1][0] != "read":
                kept.append(step)
        elif step[0] != "read":
            kept.append(step)
    return kept


def never_read(steps):
    """A system given ``steps`` with no cache ever filled: the reference."""
    return run_in_place(new_system(), without_reads(steps))


def warmed_system(instants):
    system = new_system()
    warm(system, instants)
    return system


@settings(**_SETTINGS)
@given(instants=WARMED, steps=STEPS, last=MODIFY_STEPS, run=PATHS)
def test_reads_after_modify_parameters_match_a_tree_never_read(
    instants, steps, last, run
):
    steps = [*steps, last]

    reformed = run(warmed_system(instants), steps)

    assert system_reads(reformed) == system_reads(never_read(steps))


@settings(**_SETTINGS)
@given(instants=WARMED, steps=STEPS, edits=EDIT_LISTS)
def test_a_modifier_that_raises_leaves_a_tree_that_reads_fresh(instants, steps, edits):
    system = run_in_place(warmed_system(instants), steps)

    with pytest.raises(ModifierFailed):
        system.modify_parameters(modifier(edits, "raises"))

    reference = never_read([*steps, ("modify", edits, "same tree")])
    assert system_reads(system) == system_reads(reference)


@settings(**_SETTINGS)
@given(instants=WARMED, steps=STEPS)
def test_the_two_paths_leave_the_same_tree(instants, steps):
    instance = run_as_instance(warmed_system(instants), steps)
    in_place = run_in_place(warmed_system(instants), steps)

    assert snapshot(instance.parameters) == snapshot(in_place.parameters)


@settings(**_SETTINGS)
@given(instants=WARMED, steps=STEPS, raises=st.booleans())
def test_a_reform_instance_changes_nothing_in_its_baseline(instants, steps, raises):
    system = warmed_system(instants)
    before = snapshot(system.parameters)
    cached = cached_nodes(system.parameters)

    if raises:
        steps = [*steps, ("modify", [("set value", 0, 0, 1)], "raises")]
        with pytest.raises(ModifierFailed):
            run_as_instance(system, steps)
    else:
        run_as_instance(system, steps)

    assert snapshot(system.parameters) == before
    assert_keeps_its_cached_nodes(cached)
    assert reads(system.parameters) == reads(new_system().parameters)


@settings(**_SETTINGS)
@given(instants=WARMED, first=EDIT_LISTS, second=EDIT_LISTS, run=PATHS)
def test_two_modifiers_make_the_edits_of_one(instants, first, second, run):
    expected_after_first = system_reads(never_read([("modify", first, "same tree")]))

    class two_modifiers(Reform):
        def apply(self):
            self.modify_parameters(modifier(first))
            assert system_reads(self) == expected_after_first
            self.modify_parameters(modifier(second))

    system = warmed_system(instants)
    if run is run_as_instance:
        apart = two_modifiers(system)
    else:
        system.apply_reform_set(two_modifiers)
        apart = system
    together = run(warmed_system(instants), [("modify", first + second, "same tree")])

    assert snapshot(apart.parameters) == snapshot(together.parameters)
    assert system_reads(apart) == system_reads(together)


def test_read_dependent_edits_see_the_cache_until_a_modifier_finishes():
    instant = "2020-01-01"
    reads_inside_modifier = []

    def assign(root):
        root.benefit.amount.values_list[0].value = 20
        return root

    def double(root):
        amount = root(instant).benefit.amount
        reads_inside_modifier.append(amount)
        root.benefit.amount.values_list[0].value = 2 * amount
        return root

    def combined(root):
        return double(assign(root))

    class combines(Reform):
        def apply(self):
            self.modify_parameters(combined)

    separate = warmed_system([instant])
    separate.modify_parameters(assign)
    assert separate.parameters(instant).benefit.amount == 20
    separate.modify_parameters(double)
    assert separate.get_parameters_at_instant(instant).benefit.amount == 40

    in_place = warmed_system([instant])
    assert in_place.parameters(instant).benefit.amount == 140
    in_place.apply_reform_set(combines)
    assert in_place.get_parameters_at_instant(instant).benefit.amount == 280

    instance = combines(warmed_system([instant]))
    assert instance.get_parameters_at_instant(instant).benefit.amount == 40
    assert reads_inside_modifier == [20, 140, 20]


class DeepCopyingReform(Reform):
    """A reform with ``modify_parameters`` as Core had it before #618."""

    def modify_parameters(self, modifier_function):
        baseline_parameters_copy = copy.deepcopy(self.baseline.parameters)
        reform_parameters = modifier_function(baseline_parameters_copy)
        if not isinstance(reform_parameters, ParameterNode):
            return ValueError("modifier_function must return a ParameterNode")
        self.parameters = reform_parameters
        self._parameters_at_instant_cache = {}


@settings(**_SETTINGS)
@given(edits=EDIT_LISTS, ending=st.sampled_from(["same tree", "deep copy", "clone"]))
def test_one_modifier_matches_the_deep_copy_on_a_baseline_never_read(edits, ending):
    edits = [edit for edit in edits if edit[0] != "read"]
    steps = [("modify", edits, ending)]

    class deep_copying(DeepCopyingReform):
        def apply(self):
            apply_steps(self, steps)

    reference = deep_copying(new_system())
    reformed = run_as_instance(new_system(), steps)

    assert snapshot(reformed.parameters) == snapshot(reference.parameters)
    assert system_reads(reformed) == system_reads(reference)
