"""``Simulation.temporary_branch``: a branch for one block of code.

A formula that needs a changed copy of its simulation (raised earnings, a
neutralized variable) creates a branch, calculates in it, and should leave
nothing behind. ``with simulation.temporary_branch(name) as branch:`` gives a
new branch, which a plain simulation keeps in ``branches`` only until the
block ends, whether it ends normally or raises. A read-only simulation (see
``make_read_only``) never keeps it, so there is nothing to remove.

The branch must be new: a name the simulation already holds, or its own
branch name, would make ``get_branch`` return a branch the block does not own
(or the simulation itself), which the block would then change and remove. So
those names raise ``ValueError`` before anything changes.
"""

from __future__ import annotations

import numpy as np
import pytest

from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    Simulation,
)
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import MONTH
from policyengine_core.variables import Variable

PERIOD = "2022-01"
SALARY = [4000.0, 2500.0]
RAISED_SALARY = [5000.0, 2500.0]
SITUATION = {
    "persons": {
        "a": {"salary": {PERIOD: SALARY[0]}, "age": {PERIOD: 40}},
        "b": {"salary": {PERIOD: SALARY[1]}, "age": {PERIOD: 30}},
    },
    "households": {"h": {"parents": ["a", "b"]}},
}


class FailureInsideTheBlock(Exception):
    """Raised by a test inside a temporary branch's block."""


@pytest.fixture(scope="module")
def shared_system():
    """A system the tests in this module read but never change."""
    return CountryTaxBenefitSystem()


@pytest.fixture
def simulation(shared_system) -> Simulation:
    return Simulation(tax_benefit_system=shared_system, situation=SITUATION)


def test_a_plain_simulation_keeps_a_temporary_branch_only_inside_its_block(
    simulation,
):
    registered_before = dict(simulation.branches)
    with simulation.temporary_branch("temporary") as branch:
        assert simulation.branches["temporary"] is branch
        assert branch is not simulation
        assert branch.branch_name == "temporary"
        assert branch.parent_branch is simulation
    assert simulation.branches == registered_before


def test_a_temporary_branch_calculates_from_its_own_inputs(simulation):
    income_tax = simulation.calculate("income_tax", PERIOD).copy()
    with simulation.temporary_branch("raised_salary") as branch:
        branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
        raised_income_tax = branch.calculate("income_tax", PERIOD)
    assert raised_income_tax[0] > income_tax[0]
    np.testing.assert_array_equal(raised_income_tax[1], income_tax[1])
    np.testing.assert_array_equal(
        simulation.calculate("income_tax", PERIOD), income_tax
    )
    np.testing.assert_array_equal(simulation.calculate("salary", PERIOD), SALARY)


def test_a_temporary_branch_is_removed_when_its_block_raises(simulation):
    registered_before = dict(simulation.branches)
    with pytest.raises(FailureInsideTheBlock):
        with simulation.temporary_branch("temporary") as branch:
            branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
            raise FailureInsideTheBlock
    assert simulation.branches == registered_before
    # A later block with the same name starts from the simulation again,
    # not from the raised salary the failed block set.
    with simulation.temporary_branch("temporary") as branch:
        np.testing.assert_array_equal(branch.calculate("salary", PERIOD), SALARY)


def test_a_read_only_simulation_never_keeps_a_temporary_branch(simulation):
    income_tax = simulation.calculate("income_tax", PERIOD).copy()
    registered_before = dict(simulation.branches)
    simulation.make_read_only()
    with simulation.temporary_branch("raised_salary") as branch:
        assert simulation.branches == registered_before
        assert branch.parent_branch is simulation
        assert not branch.read_only
        branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
        raised_income_tax = branch.calculate("income_tax", PERIOD)
    assert raised_income_tax[0] > income_tax[0]
    assert simulation.branches == registered_before
    np.testing.assert_array_equal(
        simulation.calculate("income_tax", PERIOD), income_tax
    )


def test_a_read_only_simulation_gives_a_new_temporary_branch_every_time(
    simulation,
):
    simulation.make_read_only()
    with simulation.temporary_branch("temporary") as first:
        first.set_input("salary", PERIOD, np.array(RAISED_SALARY))
    with simulation.temporary_branch("temporary") as second:
        assert second is not first
        np.testing.assert_array_equal(second.calculate("salary", PERIOD), SALARY)


def test_a_temporary_branch_of_a_temporary_branch_is_removed_from_its_parent(
    simulation,
):
    with simulation.temporary_branch("outer") as outer:
        with outer.temporary_branch("inner") as inner:
            assert outer.branches["inner"] is inner
            assert inner.parent_branch is outer
        assert "inner" not in outer.branches
        assert simulation.branches["outer"] is outer
    assert "outer" not in simulation.branches


def test_a_temporary_branch_with_its_own_system_leaves_the_parents_system(
    simulation,
):
    with simulation.temporary_branch("neutralized", clone_system=True) as branch:
        assert branch.tax_benefit_system is not simulation.tax_benefit_system
        branch.tax_benefit_system.neutralize_variable("income_tax")
        np.testing.assert_array_equal(branch.calculate("income_tax", PERIOD), [0, 0])
    assert not simulation.tax_benefit_system.get_variable("income_tax").is_neutralized
    assert np.all(simulation.calculate("income_tax", PERIOD) > 0)


@pytest.mark.parametrize("read_only", [False, True], ids=["plain", "read-only"])
def test_a_temporary_branch_refuses_a_name_the_simulation_holds(simulation, read_only):
    held = simulation.get_branch("taken")
    held.set_input("salary", PERIOD, np.array(RAISED_SALARY))
    if read_only:
        simulation.make_read_only()
    block_ran = False
    with pytest.raises(ValueError, match="taken"):
        with simulation.temporary_branch("taken"):
            block_ran = True
    assert not block_ran
    assert simulation.branches["taken"] is held
    np.testing.assert_array_equal(held.calculate("salary", PERIOD), RAISED_SALARY)


def test_a_temporary_branch_refuses_the_simulations_own_name(simulation):
    branch = simulation.get_branch("own_name")
    block_ran = False
    with pytest.raises(ValueError, match="own_name"):
        with branch.temporary_branch("own_name"):
            block_ran = True
    assert not block_ran
    assert simulation.branches["own_name"] is branch
    np.testing.assert_array_equal(branch.calculate("salary", PERIOD), SALARY)


def test_a_block_that_replaces_its_branch_keeps_the_replacement(simulation):
    """The block's end removes only the branch it gave."""
    with simulation.temporary_branch("temporary") as branch:
        del simulation.branches["temporary"]
        replacement = simulation.get_branch("temporary")
        assert replacement is not branch
    assert simulation.branches["temporary"] is replacement


SALARY_RISE = 1000.0


class income_tax_after_a_salary_rise(Variable):
    """Income tax if salary rose by SALARY_RISE, from a temporary branch."""

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Income tax after a salary rise"

    def formula(person, period, parameters):
        simulation = person.simulation
        raised_salary = person("salary", period) + SALARY_RISE
        with simulation.temporary_branch("salary_rise") as branch:
            branch.set_input("salary", period, raised_salary)
            return branch.calculate("income_tax", period)


@pytest.fixture(scope="module")
def system_with_a_branching_formula():
    """A system the tests in this module read but never change."""
    system = CountryTaxBenefitSystem()
    system.add_variable(income_tax_after_a_salary_rise)
    return system


@pytest.mark.parametrize("read_only", [False, True], ids=["plain", "read-only"])
def test_a_formula_calculates_in_a_temporary_branch_and_keeps_its_result(
    system_with_a_branching_formula, read_only
):
    raised_situation = {
        "persons": {
            name: {**person, "salary": {PERIOD: salary + SALARY_RISE}}
            for (name, person), salary in zip(SITUATION["persons"].items(), SALARY)
        },
        "households": SITUATION["households"],
    }
    expected = Simulation(
        tax_benefit_system=system_with_a_branching_formula,
        situation=raised_situation,
    ).calculate("income_tax", PERIOD)

    simulation = Simulation(
        tax_benefit_system=system_with_a_branching_formula, situation=SITUATION
    )
    if read_only:
        simulation.make_read_only()
    registered_before = dict(simulation.branches)
    value = simulation.calculate("income_tax_after_a_salary_rise", PERIOD)

    np.testing.assert_array_equal(value, expected)
    assert simulation.branches == registered_before
    held = simulation.get_holder("income_tax_after_a_salary_rise").get_array(PERIOD)
    np.testing.assert_array_equal(held, expected)
    np.testing.assert_array_equal(simulation.calculate("salary", PERIOD), SALARY)


class SimulationWithABranchOverride(Simulation):
    """Marks each branch its own ``get_branch`` returns, with the request."""

    def get_branch(self, name="branch", clone_system=False):
        branch = super().get_branch(name, clone_system)
        branch.request_seen_by_the_override = (name, clone_system)
        return branch


def test_a_temporary_branch_is_made_by_the_simulations_own_get_branch(
    shared_system,
):
    simulation = SimulationWithABranchOverride(
        tax_benefit_system=shared_system, situation=SITUATION
    )
    with simulation.temporary_branch("temporary", clone_system=True) as branch:
        assert branch.request_seen_by_the_override == ("temporary", True)
    assert "temporary" not in simulation.branches


class FailureAfterTheBranchIsRegistered(Exception):
    """Raised by a ``get_branch`` override after core registered the branch."""


class SimulationWhoseBranchOverrideFails(Simulation):
    """Its ``get_branch`` registers a branch through core, then raises."""

    def get_branch(self, name="branch", clone_system=False):
        super().get_branch(name, clone_system)
        raise FailureAfterTheBranchIsRegistered


def test_a_branch_whose_creation_fails_after_registering_is_removed(shared_system):
    simulation = SimulationWhoseBranchOverrideFails(
        tax_benefit_system=shared_system, situation=SITUATION
    )
    registered_before = dict(simulation.branches)
    block_ran = False
    with pytest.raises(FailureAfterTheBranchIsRegistered):
        with simulation.temporary_branch("temporary"):
            block_ran = True
    assert not block_ran
    assert simulation.branches == registered_before


def test_a_read_only_simulation_keeps_nothing_when_a_block_raises(simulation):
    simulation.make_read_only()
    registered_before = dict(simulation.branches)
    with pytest.raises(FailureInsideTheBlock):
        with simulation.temporary_branch("temporary") as branch:
            branch.set_input("salary", PERIOD, np.array(RAISED_SALARY))
            raise FailureInsideTheBlock
    assert simulation.branches == registered_before
    with simulation.temporary_branch("temporary") as branch:
        np.testing.assert_array_equal(branch.calculate("salary", PERIOD), SALARY)


def _make_month_variable(name: str, label: str, formula):
    from policyengine_core.variables import Variable

    return type(
        name,
        (Variable,),
        {
            "value_type": float,
            "entity": Person,
            "label": label,
            "definition_period": MONTH,
            "formula": formula,
        },
    )


def _test_period():
    from policyengine_core import periods

    period = periods.period(PERIOD)
    assert period is not None
    return period


def test_temporary_branch_is_collectible_before_enclosing_calculation_returns():
    import gc
    import weakref
    from typing import Any

    observed: dict[str, Any] = {}

    def inner_formula(person: Any, period: Any, parameters: Any):
        with person.simulation.temporary_branch("ephemeral") as branch:
            observed["ref"] = weakref.ref(branch)
            branch.set_input("salary", period, person("salary", period) + 100)
            return branch.calculate("salary", period)

    def outer_formula(person: Any, period: Any, parameters: Any):
        result = person("inner_temp", period)
        gc.collect()
        observed["alive_mid_outer"] = observed["ref"]() is not None
        return result + 1

    system = CountryTaxBenefitSystem()
    system.add_variable(_make_month_variable("inner_temp", "Inner temp", inner_formula))
    system.add_variable(_make_month_variable("outer_temp", "Outer temp", outer_formula))
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    out = sim.calculate("outer_temp", _test_period())
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32) + 101)
    assert observed["alive_mid_outer"] is False


def test_manually_deleted_branch_is_collectible_before_enclosing_calculation_returns():
    import gc
    import weakref
    from typing import Any

    observed: dict[str, Any] = {}

    def inner_formula(person: Any, period: Any, parameters: Any):
        branch = person.simulation.get_branch("manual_tmp")
        observed["ref"] = weakref.ref(branch)
        try:
            branch.set_input("salary", period, person("salary", period) + 50)
            return branch.calculate("salary", period)
        finally:
            del person.simulation.branches["manual_tmp"]

    def outer_formula(person: Any, period: Any, parameters: Any):
        result = person("inner_manual", period)
        gc.collect()
        observed["alive_mid_outer"] = observed["ref"]() is not None
        return result + 2

    system = CountryTaxBenefitSystem()
    system.add_variable(
        _make_month_variable("inner_manual", "Inner manual", inner_formula)
    )
    system.add_variable(
        _make_month_variable("outer_manual", "Outer manual", outer_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    out = sim.calculate("outer_manual", _test_period())
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32) + 52)
    assert observed["alive_mid_outer"] is False


def test_stale_read_on_collected_temporary_branch_still_prevents_caching():
    import gc
    import weakref
    from typing import Any

    observed: dict[str, Any] = {"calls": 0}

    def stale_formula(person: Any, period: Any, parameters: Any):
        observed["calls"] += 1
        with person.simulation.temporary_branch("stale_tmp") as branch:
            observed["ref"] = weakref.ref(branch)
            first = branch.calculate("salary", period)
            branch.set_input("salary", period, first + 10)
        del branch
        gc.collect()
        observed["alive_after_exit"] = observed["ref"]() is not None
        return first

    system = CountryTaxBenefitSystem()
    system.add_variable(
        _make_month_variable("mutates_then_discards", "Mutates", stale_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    out = sim.calculate("mutates_then_discards", _test_period())
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32))
    assert observed["alive_after_exit"] is False
    assert observed["calls"] >= 2


def test_simulation_track_pickling_and_deepcopy():
    import copy
    import pickle

    period = _test_period()
    system = CountryTaxBenefitSystem()
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    sim.set_input("salary", period, np.array(RAISED_SALARY))
    sim.drop_computed_arrays()
    assert sim._input_epoch >= 1
    assert sim._inputs_set >= 1

    # Pickle serialization succeeds once the tracking token exists, and
    # _SimulationTrack restores counters without retaining the old owner ref.
    payload = pickle.dumps(sim)
    assert len(payload) > 0
    track_state = sim.__dict__["_track"].__getstate__()
    assert track_state == (sim._input_epoch, sim._inputs_set)

    # Legacy pickle dicts storing plain integer counters preserve them too.
    legacy = copy.copy(sim)
    legacy.__dict__.pop("_track", None)
    legacy.__dict__["_input_epoch"] = 7
    legacy.__dict__["_inputs_set"] = 9
    assert legacy._input_epoch == 7
    assert legacy._inputs_set == 9
    legacy.drop_computed_arrays()
    assert legacy._input_epoch == 8
    assert legacy._inputs_set == 9

    # Deepcopy rebinds the copied track to the new owner rather than the source.
    deep = copy.deepcopy(sim)
    deep.set_input("salary", period, np.array(SALARY))
    assert deep._inputs_set == sim._inputs_set + 1
    assert sim._inputs_set != deep._inputs_set


def test_simulation_track_shallow_clone_collects_without_cycle():
    import copy
    import gc
    import weakref
    from typing import Any

    period = _test_period()

    # Custom shallow clone (copy.copy(self)) never creates a self-parent track
    # cycle and collects both outer and child simulations cleanly.
    class ShallowCloneSim(Simulation):
        def clone(self, *args: Any, **kwargs: Any) -> Simulation:
            cloned = copy.copy(self)
            cloned.branches = {}
            return cloned

    observed: dict[str, Any] = {}

    def shallow_formula(person: Any, period: Any, parameters: Any):
        local_system = CountryTaxBenefitSystem()
        outer = ShallowCloneSim(tax_benefit_system=local_system, situation=SITUATION)
        branch = outer.get_branch("child")
        observed["outer_ref"] = weakref.ref(outer)
        observed["branch_ref"] = weakref.ref(branch)
        branch.calculate("salary", period)
        branch.drop_computed_arrays()
        del outer.branches["child"]
        del branch
        del outer
        del local_system
        gc.collect()
        observed["outer_alive"] = observed["outer_ref"]() is not None
        observed["branch_alive"] = observed["branch_ref"]() is not None
        return person("salary", period)

    system2 = CountryTaxBenefitSystem()
    system2.add_variable(
        _make_month_variable("shallow_check", "Shallow check", shallow_formula)
    )
    sim2 = Simulation(tax_benefit_system=system2, situation=SITUATION)
    out = sim2.calculate("shallow_check", period)
    np.testing.assert_array_equal(out, np.array(SALARY, dtype=np.float32))
    assert observed["outer_alive"] is False
    assert observed["branch_alive"] is False


def test_renamed_ancestor_preserves_fixed_point_after_gc():
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    holder_var = _make_month_variable(
        "fp_val", "Fixed point value", lambda p, period, params: np.zeros(p.count)
    )
    sequence = ["a", "b", "c", "c", "c"]
    anc_state: dict[str, Any] = {"idx": 0, "alive": []}

    def renamed_ancestor_formula(person: Any, period: Any, parameters: Any):
        name = sequence[min(anc_state["idx"], len(sequence) - 1)]
        anc_state["idx"] += 1
        parent_branch = person.simulation.get_branch("worker")
        parent_branch.branch_name = name
        child_branch = parent_branch.get_branch("leaf")
        p_ref = weakref.ref(parent_branch)
        c_ref = weakref.ref(child_branch)
        val = child_branch.calculate("fp_val", period)
        child_branch.get_holder("fp_val").set_input(
            period, np.array([99.0, 99.0]), branch_name="default"
        )
        del parent_branch.branches["leaf"]
        del person.simulation.branches["worker"]
        del child_branch
        del parent_branch
        gc.collect()
        anc_state["alive"].append((p_ref() is not None, c_ref() is not None))
        return np.minimum(val, 1.0)

    system.add_variable(holder_var)
    system.add_variable(
        _make_month_variable(
            "renamed_ancestor_fp",
            "Renamed ancestor fixed point",
            renamed_ancestor_formula,
        )
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    fp_holder = sim.get_holder("fp_val")
    fp_holder.set_input(period, np.array([1.0, 1.0]), branch_name="a")
    fp_holder.set_input(period, np.array([2.0, 2.0]), branch_name="b")
    fp_holder.set_input(period, np.array([0.0, 0.0]), branch_name="c")

    out_anc = sim.calculate("renamed_ancestor_fp", period)
    np.testing.assert_array_equal(out_anc, np.array([0.0, 0.0], dtype=np.float32))
    assert anc_state["idx"] == 4
    assert all(not p and not c for p, c in anc_state["alive"])
    assert sim.get_holder("renamed_ancestor_fp").get_array(period) is not None


def test_reparented_branch_preserves_fixed_point_after_gc():
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    holder_var = _make_month_variable(
        "fp_val", "Fixed point value", lambda p, period, params: np.zeros(p.count)
    )
    sequence = ["a", "b", "c", "c", "c"]
    rep_state: dict[str, Any] = {"idx": 0, "alive": []}

    def reparented_formula(person: Any, period: Any, parameters: Any):
        name = sequence[min(rep_state["idx"], len(sequence) - 1)]
        rep_state["idx"] += 1
        target_parent = person.simulation.get_branch(f"parent_{name}")
        branch = person.simulation.get_branch("worker")
        branch.branch_name = name
        b_ref = weakref.ref(branch)
        val = branch.calculate("fp_val", period)
        branch.get_holder("fp_val").set_input(
            period, np.array([99.0, 99.0]), branch_name="default"
        )
        branch.branch_name = "worker"
        branch.parent_branch = target_parent
        del person.simulation.branches["worker"]
        del branch
        gc.collect()
        rep_state["alive"].append(b_ref() is not None)
        return np.minimum(val, 1.0)

    system.add_variable(holder_var)
    system.add_variable(
        _make_month_variable(
            "reparented_fp",
            "Reparented fixed point",
            reparented_formula,
        )
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    fp_holder = sim.get_holder("fp_val")
    fp_holder.set_input(period, np.array([1.0, 1.0]), branch_name="a")
    fp_holder.set_input(period, np.array([2.0, 2.0]), branch_name="b")
    fp_holder.set_input(period, np.array([0.0, 0.0]), branch_name="c")

    out_rep = sim.calculate("reparented_fp", period)
    np.testing.assert_array_equal(out_rep, np.array([0.0, 0.0], dtype=np.float32))
    assert rep_state["idx"] == 4
    assert all(not alive for alive in rep_state["alive"])
    assert sim.get_holder("reparented_fp").get_array(period) is not None


def test_drop_epochs_accepts_simulation_keys_without_pinning():
    import gc
    import weakref
    from typing import Any

    from policyengine_core.simulations.simulation import (
        _calculation_frames,
        _DropEpochs,
    )

    period = _test_period()
    observed: dict[str, Any] = {}

    attempts = {"count": 0}

    def external_hook_formula(person: Any, period: Any, parameters: Any):
        attempts["count"] += 1
        with person.simulation.temporary_branch("hooked") as branch:
            observed["ref"] = weakref.ref(branch)
            val = branch.calculate("salary", period)
            branch.set_input("salary", period, [200, 200])
            for frame in _calculation_frames.get():
                frame.drop_epochs.clear()
                frame.drop_epochs |= {branch: {branch._input_epoch}}
        del branch
        gc.collect()
        observed["alive"] = observed["ref"]() is not None
        return val

    system = CountryTaxBenefitSystem()
    system.add_variable(
        _make_month_variable("hook_check", "Hook check", external_hook_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    sim.calculate("hook_check", period)
    assert observed["alive"] is False
    assert attempts["count"] == 2
    assert sim.get_holder("hook_check").get_array(period) is not None

    # _DropEpochs normalizes Simulation keys consistently across dict methods.
    epochs = _DropEpochs({sim: {1}})
    assert epochs.get(sim) == {1}
    epochs.update({sim: {4}})
    assert epochs.get(sim) == {4}
    assert epochs.pop(sim, None) == {4}
    assert epochs.pop(sim, None) is None


def test_shallow_copy_snapshots_counter_epochs_at_copy_time():
    """``copy.copy(sim)`` snapshots counters immediately rather than lazily."""
    import copy

    period = _test_period()
    sim = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    sim.set_input("salary", period, [100, 200])
    sim.drop_computed_arrays()
    initial = (sim._input_epoch, sim._inputs_set)
    assert initial[0] >= 1
    assert initial[1] >= 1

    copy_read_now = copy.copy(sim)
    copy_read_later = copy.copy(sim)
    assert (copy_read_now._input_epoch, copy_read_now._inputs_set) == initial

    sim.set_input("salary", period, [300, 400])
    sim.drop_computed_arrays()
    assert (sim._input_epoch, sim._inputs_set) == (initial[0] + 1, initial[1] + 1)
    assert (copy_read_now._input_epoch, copy_read_now._inputs_set) == initial
    assert (copy_read_later._input_epoch, copy_read_later._inputs_set) == initial


def test_shadowed_branch_name_preserves_fixed_point_invalidation():
    """A subclass shadowing ``branch_name`` still syncs track metadata on GC."""
    import gc
    from typing import Any

    shadowed_sim: Any = type(
        "ShadowedBranchSimulation", (Simulation,), {"branch_name": "default"}
    )
    period = _test_period()
    system = CountryTaxBenefitSystem()
    system.add_variable(
        _make_month_variable(
            "fp_val", "Fixed point value", lambda p, period, params: np.zeros(p.count)
        )
    )
    sequence = ["a", "b", "c", "c"]
    state: dict[str, Any] = {"idx": 0}

    def shadowed_fp_formula(person: Any, period: Any, parameters: Any):
        name = sequence[min(state["idx"], len(sequence) - 1)]
        state["idx"] += 1
        with person.simulation.temporary_branch(name) as branch:
            val = branch.calculate("fp_val", period)
            branch.get_holder("fp_val").set_input(
                period, np.array([99.0, 99.0]), branch_name="default"
            )
        del branch
        gc.collect()
        return np.minimum(val, 1.0)

    system.add_variable(
        _make_month_variable("shadowed_fp", "Shadowed FP", shadowed_fp_formula)
    )
    sim = shadowed_sim(tax_benefit_system=system, situation=SITUATION)
    fp_holder = sim.get_holder("fp_val")
    fp_holder.set_input(period, np.array([1.0, 1.0]), branch_name="a")
    fp_holder.set_input(period, np.array([2.0, 2.0]), branch_name="b")
    fp_holder.set_input(period, np.array([0.0, 0.0]), branch_name="c")
    out = sim.calculate("shadowed_fp", period)
    assert state["idx"] == 4
    np.testing.assert_array_equal(out, np.array([0.0, 0.0], dtype=np.float32))


def test_shadowed_parent_branch_preserves_fixed_point_invalidation():
    """A subclass shadowing ``parent_branch`` still tracks reparenting before GC."""
    import gc
    import weakref
    from typing import Any

    shadowed_sim: Any = type(
        "ShadowedParentSimulation", (Simulation,), {"parent_branch": None}
    )
    period = _test_period()
    system = CountryTaxBenefitSystem()
    system.add_variable(
        _make_month_variable(
            "fp_val", "Fixed point value", lambda p, period, params: np.zeros(p.count)
        )
    )
    sequence = ["a", "b", "c", "c"]
    state: dict[str, Any] = {"idx": 0, "alive": []}

    def reparent_formula(person: Any, period: Any, parameters: Any):
        name = sequence[min(state["idx"], len(sequence) - 1)]
        state["idx"] += 1
        target_parent = person.simulation.get_branch(f"parent_{name}")
        branch = person.simulation.get_branch("worker")
        branch.branch_name = name
        b_ref = weakref.ref(branch)
        val = branch.calculate("fp_val", period)
        branch.get_holder("fp_val").set_input(
            period, np.array([99.0, 99.0]), branch_name="default"
        )
        branch.branch_name = "worker"
        branch.parent_branch = target_parent
        del person.simulation.branches["worker"]
        del branch
        gc.collect()
        state["alive"].append(b_ref() is not None)
        return np.minimum(val, 1.0)

    system.add_variable(
        _make_month_variable("reparent_fp", "Reparent FP", reparent_formula)
    )
    sim = shadowed_sim(tax_benefit_system=system, situation=SITUATION)
    fp_holder = sim.get_holder("fp_val")
    fp_holder.set_input(period, np.array([1.0, 1.0]), branch_name="a")
    fp_holder.set_input(period, np.array([2.0, 2.0]), branch_name="b")
    fp_holder.set_input(period, np.array([0.0, 0.0]), branch_name="c")
    out = sim.calculate("reparent_fp", period)
    assert state["idx"] == 4
    assert all(not alive for alive in state["alive"])
    np.testing.assert_array_equal(out, np.array([0.0, 0.0], dtype=np.float32))


def test_shadowed_input_epoch_preserves_stale_read_invalidation():
    """A subclass shadowing ``_input_epoch`` still invalidates stale foreign reads."""
    from typing import Any

    shadowed_sim: Any = type(
        "ShadowedEpochSimulation", (Simulation,), {"_input_epoch": 0}
    )
    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def stale_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        branch = person.simulation.get_branch("alt")
        val = branch.calculate("salary", period).copy()
        if state["calls"] == 1:
            branch.set_input("salary", period, [5000, 2500])
        return val

    system.add_variable(
        _make_month_variable("stale_epoch", "Stale epoch", stale_formula)
    )
    sim = shadowed_sim(tax_benefit_system=system, situation=SITUATION)
    sim.get_branch("alt").set_input("salary", period, [4000, 2500])
    out = sim.calculate("stale_epoch", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_shallow_copy_preserves_subclass_slots_and_getstate():
    """``copy.copy(sim)`` preserves slots, state hooks, and counter snapshots."""
    import copy

    class SlottedSimulation(Simulation):
        __slots__ = ("__private_tag", "dataset_id", "unset_slot")

        def set_private(self, tag: str) -> None:
            self.__private_tag = tag

        def get_private(self) -> str:
            return self.__private_tag

    class StatefulSimulation(Simulation):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.local_cache: dict[str, int] = {"v": 1}

        def __getstate__(self):
            state = self.__dict__.copy()
            state.pop("local_cache", None)
            return state

        def __setstate__(self, state):
            self.__dict__.update(state)
            self.local_cache = {"v": 1}

    period = _test_period()
    sim = SlottedSimulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    sim.dataset_id = 11
    sim.set_private("ok")
    sim.set_input("salary", period, [100, 200])
    sim.drop_computed_arrays()
    initial = (sim._input_epoch, sim._inputs_set)

    copied = copy.copy(sim)
    assert copied.dataset_id == 11
    assert copied.get_private() == "ok"
    assert not hasattr(copied, "unset_slot")
    assert (copied._input_epoch, copied._inputs_set) == initial

    sim.set_input("salary", period, [300, 400])
    assert (copied._input_epoch, copied._inputs_set) == initial

    stateful = StatefulSimulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    copied_stateful = copy.copy(stateful)
    assert copied_stateful.local_cache is not stateful.local_cache


def test_non_simulation_standin_retains_counters_on_clone_and_branch():
    """A non-Simulation stand-in supports clone() and get_branch()."""
    from typing import Any

    from policyengine_core.simulations.simulation import _track_for

    sim = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)

    class StandIn:
        _input_epoch: int
        _inputs_set: int
        _storage_dir_parent = None
        _requested_variables = None
        _store_history = None
        _open_frames = None
        _fixed_point_branch = False
        _dependency_recorder = None
        _supplied_current_law = None
        read_only = False
        trace = False
        debug = False
        branch_name = "default"
        parent_branch = None
        clone = Simulation.clone
        get_branch = Simulation.get_branch
        _current_law_source = Simulation._current_law_source
        _get_visible_branch_names = Simulation._get_visible_branch_names
        _get_store_history = Simulation._get_store_history
        _get_requested_variables = Simulation._get_requested_variables

    standin: Any = StandIn()
    standin.__dict__.update(sim.__dict__)
    standin._input_epoch = 3
    standin._inputs_set = 2
    track = _track_for(standin)
    assert track.epoch == 3
    assert track.inputs_set == 2
    cloned = standin.clone()
    assert cloned._input_epoch == 3
    branch = standin.get_branch("alt")
    assert branch.parent_branch is standin
    assert standin._input_epoch == 3
    assert standin._inputs_set == 2


def test_detached_parent_and_child_gc_preserves_child_registration():
    """Collecting a detached parent and its registered child keeps the master result."""
    import gc
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def nested_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    system.add_variable(
        _make_month_variable("nested_detach", "Nested detach", nested_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate("nested_detach", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_branch_attribute_deletion_and_normalizing_setter_mirror_to_track():
    """Deleting ``parent_branch`` and normalized ``branch_name`` update tracks."""
    import gc
    from typing import Any

    def _get_norm(self: Any) -> str:
        return self.__dict__.get("_normalized_branch_name", "default")

    def _set_norm(self: Any, value: str) -> None:
        self.__dict__["_normalized_branch_name"] = value.strip().lower()

    normalizing_sim: Any = type(
        "NormalizingBranchSimulation",
        (Simulation,),
        {"branch_name": property(_get_norm, _set_norm)},
    )

    period = _test_period()
    system = CountryTaxBenefitSystem()
    system.add_variable(
        type(
            "fp_val",
            (Variable,),
            {
                "value_type": float,
                "entity": Person,
                "definition_period": MONTH,
                "label": "FP val",
                "default_value": 0.0,
            },
        )
    )
    sequence = ["a", "b", "c", "c"]
    state: dict[str, Any] = {"idx": 0}

    def del_parent_formula(person: Any, period: Any, parameters: Any):
        name = sequence[min(state["idx"], len(sequence) - 1)]
        state["idx"] += 1
        branch = person.simulation.get_branch("worker")
        branch.branch_name = f"  {name.upper()}  "
        assert branch.branch_name == name
        val = branch.calculate("fp_val", period)
        branch.get_holder("fp_val").set_input(
            period, np.array([99.0, 99.0]), branch_name="default"
        )
        branch.branch_name = "  WORKER  " if state["idx"] % 2 else "worker"
        assert branch.branch_name == "worker"
        if name == "a":
            del branch.parent_branch
        del person.simulation.branches["worker"]
        del branch
        gc.collect()
        return np.minimum(val, 1.0)

    system.add_variable(
        _make_month_variable("del_parent_fp", "Del parent FP", del_parent_formula)
    )
    sim = normalizing_sim(tax_benefit_system=system, situation=SITUATION)
    fp_holder = sim.get_holder("fp_val")
    fp_holder.set_input(period, np.array([1.0, 1.0]), branch_name="a")
    fp_holder.set_input(period, np.array([2.0, 2.0]), branch_name="b")
    fp_holder.set_input(period, np.array([0.0, 0.0]), branch_name="c")
    out = sim.calculate("del_parent_fp", period)
    assert state["idx"] == 4
    np.testing.assert_array_equal(out, np.array([0.0, 0.0], dtype=np.float32))


def test_numpy_integer_input_epoch_preserves_stale_read_invalidation():
    """NumPy integer ``_input_epoch`` values still trigger stale-read invalidation."""
    from typing import Any

    shadowed_sim: Any = type(
        "NumpyEpochSimulation", (Simulation,), {"_input_epoch": np.int64(0)}
    )
    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def stale_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        branch = person.simulation.get_branch("alt")
        val = branch.calculate("salary", period).copy()
        if state["calls"] == 1:
            branch.set_input("salary", period, [5000, 2500])
        return val

    system.add_variable(
        _make_month_variable("np_stale_epoch", "NP stale epoch", stale_formula)
    )
    sim = shadowed_sim(tax_benefit_system=system, situation=SITUATION)
    sim.get_branch("alt").set_input("salary", period, [4000, 2500])
    out = sim.calculate("np_stale_epoch", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


@pytest.mark.parametrize(
    "mode",
    ["copy_replace", "fromkeys", "ordered_dict", "alias_dict"],
)
def test_registry_replacement_variants_preserve_gc_detachment(mode: str):
    """Replaced, aliased, and custom-mapping registries track GC detachment."""
    import collections
    import gc
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def copy_replace_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            if mode == "copy_replace":
                a.branches = a.branches.copy()
                del a.branches["b"]
            elif mode == "fromkeys":
                a.branches = a.branches.fromkeys(["b"], b)
                del a.branches["b"]
            elif mode == "ordered_dict":
                a.branches = collections.OrderedDict(a.branches)
                del a.branches["b"]
            else:
                alias = a.branches.copy()
                a.branches = alias
                del alias["b"]
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    system.add_variable(
        _make_month_variable(
            f"replace_detach_{mode}", f"Replace detach {mode}", copy_replace_formula
        )
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate(f"replace_detach_{mode}", period)
    assert state["calls"] == 3
    np.testing.assert_array_equal(out, np.array([4000.0, 2500.0], dtype=np.float32))


def test_empty_branches_pickle_stays_plain_dict_and_deepcopy_tracks_gc():
    """``branches`` stays a plain dict for pickle and deepcopy round-trips."""
    import copy
    import gc
    import pickle
    import threading
    from typing import Any

    from policyengine_core.simulations.simulation import _track_for

    period = _test_period()
    sim = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    sim_any: Any = sim
    sim_any.my_lock = threading.Lock()
    assert type(sim.branches) is dict
    assert len(pickle.dumps(sim.branches)) == len(pickle.dumps({}))
    assert copy.deepcopy(sim.branches) == {}

    base = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    base_a = base.get_branch("a")
    base_a.get_branch("b")
    cloned = copy.deepcopy(base)
    ca = cloned.branches["a"]
    cb = ca.branches["b"]
    cb.calculate("salary", period)
    track_b = _track_for(cb)
    del ca.branches["b"]
    del cloned.branches["a"]
    del ca, cb
    gc.collect()
    assert not track_b.registered_in_parent


@pytest.mark.parametrize("kind", ["slotted", "property"])
def test_slotted_and_property_branches_preserve_gc_detachment(kind: str):
    """Slotted and property-backed ``branches`` registries track GC detachment."""
    import gc
    from typing import Any

    class SlottedBranchesSim(Simulation):
        __slots__ = ("branches",)

    def _get_branches(self: Any) -> dict[str, Simulation]:
        return self.__dict__.setdefault("_prop_branches", {})

    def _set_branches(self: Any, value: dict[str, Simulation]) -> None:
        self.__dict__["_prop_branches"] = value

    prop_cls: Any = type(
        "PropertyBranchesSim",
        (Simulation,),
        {"branches": property(_get_branches, _set_branches)},
    )
    sim_cls: Any = SlottedBranchesSim if kind == "slotted" else prop_cls
    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def detach_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            a.branches = {}
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    system.add_variable(
        _make_month_variable(f"branches_{kind}", f"Branches {kind}", detach_formula)
    )
    sim = sim_cls(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate(f"branches_{kind}", period)
    assert state["calls"] == 3
    np.testing.assert_array_equal(out, np.array([4000.0, 2500.0], dtype=np.float32))


def test_userdict_branches_preserves_registered_child():
    """Mutable mappings such as ``UserDict`` still count as registered branches."""
    import collections
    import gc
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def userdict_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            a_any: Any = a
            a_any.branches = collections.UserDict(a.branches)
            del person.simulation.branches["a"]
            del a_any, a, b
            gc.collect()
        return sal

    system.add_variable(
        _make_month_variable("userdict_reg", "UserDict reg", userdict_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate("userdict_reg", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


@pytest.mark.parametrize("mode", ["shallow_copy", "obsolete_dict"])
def test_shallow_copy_and_obsolete_registry_do_not_detach_registered_children(
    mode: str,
):
    """Shallow copies and obsolete registries cannot falsely detach children."""
    import copy
    import gc
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def guarded_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            if mode == "shallow_copy":
                c = copy.copy(a)
                c.branches = {}
                del c
            else:
                old = a.branches
                a.branches = a.branches.copy()
                old.clear()
                del old
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    system.add_variable(
        _make_month_variable(f"guard_{mode}", f"Guard {mode}", guarded_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate(f"guard_{mode}", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_slotted_parent_branch_calculate_after_clone_and_delete():
    """Slotted ``parent_branch`` subclasses calculate cleanly after clone and del."""

    class SlottedParentSimulation(Simulation):
        __slots__ = ("parent_branch",)

    period = _test_period()
    system = CountryTaxBenefitSystem()
    sim = SlottedParentSimulation(tax_benefit_system=system, situation=SITUATION)
    cloned = sim.clone()
    out = cloned.calculate("age", period)
    assert cloned._calculations_in_flight == 0
    np.testing.assert_array_equal(out, np.array([40, 30], dtype=np.int32))

    branch = sim.get_branch("alt")
    del branch.parent_branch
    out2 = branch.calculate("age", period)
    assert branch._calculations_in_flight == 0
    np.testing.assert_array_equal(out2, np.array([40, 30], dtype=np.int32))


def test_branch_dict_supports_standard_dict_operations():
    """``branches`` supports setdefault, fromkeys, update(self=...), and sequences."""
    from typing import Any

    system = CountryTaxBenefitSystem()
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    branch = sim.get_branch("existing")

    class SeqPairs:
        def __getitem__(self, index: int):
            if index == 0:
                return ("seq", branch)
            raise IndexError(index)

    branches: Any = sim.branches

    assert branches.setdefault("existing") is branch
    from_keys = branches.fromkeys(["x"], branch)
    assert from_keys == {"x": branch}
    branches.update(self=branch)
    assert branches["self"] is branch
    branches.update(SeqPairs())
    assert branches["seq"] is branch


def test_non_weakrefable_standin_clones_and_branches():
    """Non-weakrefable stand-ins support ``clone``, ``get_branch``, and formulas."""
    from typing import Any

    class NoWeakrefStandIn:
        __slots__ = ("__dict__",)
        _storage_dir_parent = None
        _requested_variables = None
        _store_history = None
        _open_frames = None
        _fixed_point_branch = False
        _dependency_recorder = None
        _supplied_current_law = None
        read_only = False
        trace = False
        tracer = None
        debug = False
        branch_name = "default"
        parent_branch = None
        clone = Simulation.clone
        get_branch = Simulation.get_branch
        _current_law_source = Simulation._current_law_source
        _get_visible_branch_names = Simulation._get_visible_branch_names
        _get_store_history = Simulation._get_store_history
        _get_requested_variables = Simulation._get_requested_variables

    period = _test_period()
    system = CountryTaxBenefitSystem()
    standin_box: list[Any] = []

    def standin_formula(person: Any, period: Any, parameters: Any):
        resolved = standin_box[0].get_branch("alt")
        assert resolved.branch_name == "alt"
        return person("age", period)

    system.add_variable(
        _make_month_variable("standin_age", "Standin age", standin_formula)
    )
    real = Simulation(tax_benefit_system=system, situation=SITUATION)
    standin: Any = NoWeakrefStandIn()
    standin.__dict__.update(real.__dict__)
    standin_box.append(standin)

    cloned = standin.clone()
    assert isinstance(cloned, NoWeakrefStandIn)
    branch = standin.get_branch("alt")
    assert branch.branch_name == "alt"
    out = real.calculate("standin_age", period)
    np.testing.assert_array_equal(out, np.array([40, 30], dtype=np.int32))


def test_current_epoch_read_does_not_overwrite_cached_epoch():
    """Reading live epoch does not clobber a newer mirrored epoch on the track."""
    from policyengine_core.simulations.simulation import _track_for

    system = CountryTaxBenefitSystem()
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    track = _track_for(sim)
    sim.__dict__["_input_epoch"] = 1
    track.epoch = 2
    assert track.current_epoch() == 1
    assert track.epoch == 2


def test_custom_del_subclass_preserves_gc_detachment():
    """Subclasses overriding ``__del__`` still record GC child detachment."""
    import gc
    from typing import Any

    class CustomDelSim(Simulation):
        def __del__(self) -> None:
            return

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def custom_del_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            a.branches = a.branches.copy()
            del a.branches["b"]
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    system.add_variable(
        _make_month_variable("custom_del_detach", "Custom del", custom_del_formula)
    )
    sim = CustomDelSim(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate("custom_del_detach", period)
    assert state["calls"] == 3
    np.testing.assert_array_equal(out, np.array([4000.0, 2500.0], dtype=np.float32))


def test_live_non_weakrefable_parent_preserves_registration():
    """Live non-weakrefable parents keep valid child registrations without GC."""
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0, "kept": []}

    def live_standin_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            state["kept"].extend([a, b])
        return sal

    system.add_variable(
        _make_month_variable("live_nw_parent", "Live NW parent", live_standin_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])

    class LiveNoWeakrefParent:
        __slots__ = ("__dict__",)
        get_branch = Simulation.get_branch

        def __getattr__(self, name: str):
            return getattr(a0, name)

    parent_any: Any = LiveNoWeakrefParent()
    sim_branches: Any = sim.branches
    sim_branches["a"] = parent_any
    out = sim.calculate("live_nw_parent", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


@pytest.mark.parametrize("detach", [False, True])
def test_weak_value_branches_preserves_registration_across_gc(detach: bool):
    """``WeakValueDictionary`` branch registries match master across GC."""
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def weak_reg_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            a_any: Any = a
            a_any.branches = weakref.WeakValueDictionary(a.branches)
            if detach:
                del a.branches["b"]
            del person.simulation.branches["a"]
            del a_any, a, b
            gc.collect()
        return sal

    var_name = f"weak_val_reg_{detach}"
    system.add_variable(
        _make_month_variable(var_name, "Weak val reg", weak_reg_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate(var_name, period)
    if detach:
        assert state["calls"] == 3
        np.testing.assert_array_equal(out, np.array([4000.0, 2500.0], dtype=np.float32))
    else:
        assert state["calls"] == 2
        np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_locked_branches_property_does_not_deadlock_on_child_gc():
    """Child GC while caller holds parent's non-reentrant lock does not deadlock."""
    import gc
    import threading
    from typing import Any

    lock = threading.Lock()
    reentered = {"flag": False}

    def _get_locked_branches(self: Any) -> dict[str, Simulation]:
        if not lock.acquire(blocking=False):
            reentered["flag"] = True
            msg = "deadlocked on non-reentrant branches lock"
            raise RuntimeError(msg)
        try:
            return self.__dict__.setdefault("_locked_branches", {})
        finally:
            lock.release()

    def _set_locked_branches(self: Any, value: dict[str, Simulation]) -> None:
        self.__dict__["_locked_branches"] = value

    locked_sim_cls: Any = type(
        "LockedBranchesSim",
        (Simulation,),
        {"branches": property(_get_locked_branches, _set_locked_branches)},
    )
    sim = locked_sim_cls(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    child = sim.get_branch("child")
    del child
    with lock:
        sim.__dict__["_locked_branches"].clear()
        gc.collect()
    assert reentered["flag"] is False


def test_duck_typed_branches_registry_preserves_registration():
    """Duck-typed registries with ``.get()`` stay registered across GC."""
    import gc
    from typing import Any

    class DuckRegistry:
        def __init__(self, data: dict[str, Simulation]) -> None:
            self._data = dict(data)

        def __contains__(self, key: str) -> bool:
            return key in self._data

        def __getitem__(self, key: str) -> Simulation:
            return self._data[key]

        def __setitem__(self, key: str, value: Simulation) -> None:
            self._data[key] = value

        def get(self, key: str, default: Any = None) -> Any:
            return self._data.get(key, default)

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def duck_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if state["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif state["calls"] == 2:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            a_any: Any = a
            a_any.branches = DuckRegistry(a.branches)
            del person.simulation.branches["a"]
            del a_any, a, b
            gc.collect()
        return sal

    system.add_variable(_make_month_variable("duck_reg", "Duck reg", duck_formula))
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate("duck_reg", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))
