"""GC registration and stand-in tests for Simulation branch registries."""

import numpy as np
import pytest

from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.simulations import Simulation
from tests.core.test_temporary_branch import (
    SITUATION,
    _make_month_variable,
    _test_period,
)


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


@pytest.mark.parametrize("sim_kind", ["plain", "slotted_parent"])
@pytest.mark.parametrize("mode", ["shallow_copy", "obsolete_dict"])
def test_shallow_copy_and_obsolete_registry_do_not_detach_registered_children(
    mode: str,
    sim_kind: str,
):
    """Shallow copies and obsolete registries cannot falsely detach children."""
    import copy
    import gc
    from typing import Any

    class SlottedParentSim(Simulation):
        __slots__ = ("parent_branch",)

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
    sim_cls = SlottedParentSim if sim_kind == "slotted_parent" else Simulation
    sim = sim_cls(tax_benefit_system=system, situation=SITUATION)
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


@pytest.mark.parametrize(
    "mode",
    ["retained", "retained_aliased", "detached", "replaced_clone", "deleted_recreated"],
)
def test_weak_value_branches_preserves_registration_across_gc(mode: str):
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
            if mode == "retained_aliased":
                state["alias"] = a.branches
            elif mode == "detached":
                del a.branches["b"]
            elif mode == "replaced_clone":
                a.branches["b"] = b.clone()
            elif mode == "deleted_recreated":
                del a.branches["b"]
                a.get_branch("b")
            del person.simulation.branches["a"]
            del a_any, a, b
            gc.collect()
        return sal

    var_name = f"weak_val_reg_{mode}"
    system.add_variable(
        _make_month_variable(var_name, "Weak val reg", weak_reg_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate(var_name, period)
    if mode in ("detached", "replaced_clone", "deleted_recreated"):
        assert state["calls"] == 3
        np.testing.assert_array_equal(out, np.array([4000.0, 2500.0], dtype=np.float32))
    else:
        assert state["calls"] == 2
        np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_weak_value_branches_retains_inputs_between_attempts():
    """Weak-value branch registries retain inputs across retry attempts."""
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def weak_input_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        b = person.simulation.get_branch("b")
        out = b.calculate("salary", period).copy()
        b.set_input("salary", period, [5000, 2500])
        del b
        gc.collect()
        return out

    system.add_variable(
        _make_month_variable("weak_input_retry", "Weak input retry", weak_input_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    sim_any: Any = sim
    sim_any.branches = weakref.WeakValueDictionary()
    out = sim.calculate("weak_input_retry", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))
    cached = sim.calculate("weak_input_retry", period)
    np.testing.assert_array_equal(cached, np.array([5000.0, 2500.0], dtype=np.float32))


def test_custom_del_clearing_branches_matches_master():
    """A Simulation subclass whose ``__del__`` clears ``branches`` matches master."""
    import gc
    from typing import Any

    class ClearingDelSim(Simulation):
        def __del__(self) -> None:
            self.branches.clear()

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
        _make_month_variable("custom_del_clear", "Custom del clear", nested_formula)
    )
    sim = ClearingDelSim(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])
    del a0
    out = sim.calculate("custom_del_clear", period)
    assert state["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_dictless_non_weakrefable_standin_parent():
    """A slotted, non-weakrefable stand-in without ``__dict__`` works cleanly."""
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0, "kept": []}

    def standin_formula(person: Any, period: Any, parameters: Any):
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
        _make_month_variable("dictless_nw_parent", "Dictless NW", standin_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])

    class DictlessStandIn:
        __slots__ = ()
        get_branch = Simulation.get_branch

        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return getattr(a0, name)

    parent_any: Any = DictlessStandIn()
    sim_branches: Any = sim.branches
    sim_branches["a"] = parent_any
    out = sim.calculate("dictless_nw_parent", period)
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
    child.get_branch("grandchild")
    del child
    with lock:
        sim.__dict__["_locked_branches"].clear()
        gc.collect()
    assert reentered["flag"] is False


def test_locked_dict_branches_does_not_deadlock_on_clear():
    """A ``dict`` subclass locking in ``.get()``/``.clear()`` never deadlocks."""
    import gc
    import threading
    from typing import Any

    lock = threading.Lock()
    reentered = {"flag": False}

    class LockedBranchesDict(dict[str, Simulation]):
        def get(self, key: Any, default: Any = None) -> Any:
            if not lock.acquire(blocking=False):
                reentered["flag"] = True
                msg = "deadlocked on non-reentrant dict lock"
                raise RuntimeError(msg)
            try:
                return super().get(key, default)
            finally:
                lock.release()

        def clear(self) -> None:
            with lock:
                super().clear()
                gc.collect()

    sim = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    sim_any: Any = sim
    sim_any.branches = LockedBranchesDict()
    child = sim.get_branch("child")
    child.get_branch("grandchild")
    with lock:
        child.clone()
    with lock:
        sim.branches["alt"] = sim.branches.pop("child")
        child.branch_name = "alt"
    del child
    sim.branches.clear()
    assert reentered["flag"] is False


def test_locking_class_descriptor_and_parent_branch_do_not_reenter():
    """Static descriptor lookup avoids invoking locking descriptors during GC."""
    import gc
    import threading
    from typing import Any

    lock = threading.Lock()
    reentered = {"flag": False}

    class LockingDescriptor:
        def __init__(self, slot: str, default: Any = None) -> None:
            self._slot = slot
            self._default = default

        def __get__(self, instance: Any, owner: Any = None) -> Any:
            if not lock.acquire(blocking=False):
                reentered["flag"] = True
                msg = "reentered descriptor lock"
                raise RuntimeError(msg)
            try:
                if instance is None:
                    return self
                return instance.__dict__.get(self._slot, self._default)
            finally:
                lock.release()

        def __set__(self, instance: Any, value: Any) -> None:
            instance.__dict__[self._slot] = value

    desc_sim_cls: Any = type(
        "LockingDescSim",
        (Simulation,),
        {
            "branches": LockingDescriptor("_locked_branches"),
            "parent_branch": LockingDescriptor("_locked_parent"),
            "branch_name": LockingDescriptor("_locked_name", "default"),
        },
    )
    sim = desc_sim_cls(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    child = sim.get_branch("child")
    child.get_branch("grandchild")
    fresh_parent = desc_sim_cls(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    with lock:
        child.branch_name = "alt"
        child.parent_branch = fresh_parent
    del child
    with lock:
        sim.__dict__["_locked_branches"].clear()
        gc.collect()
    assert reentered["flag"] is False


def test_weak_value_preexisting_ref_and_isolated_context_retains_inputs():
    """Preexisting weak refs and isolated worker contexts retain inputs."""
    import contextvars
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any

    period = _test_period()

    for mode in ("preexisting", "context", "thread"):
        system = CountryTaxBenefitSystem()
        state: dict[str, Any] = {"calls": 0}

        def _make_formula(run_mode: str, st: dict[str, Any]):
            def formula(person: Any, period: Any, parameters: Any):
                st["calls"] += 1

                def worker():
                    b = st.pop("seed", None) or person.simulation.get_branch("b")
                    out = b.calculate("salary", period).copy()
                    if st["calls"] == 1:
                        b.set_input("salary", period, [5000, 2500])
                    del b
                    gc.collect()
                    return out

                if run_mode == "context":
                    return contextvars.Context().run(worker)
                if run_mode == "thread":
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        return pool.submit(worker).result()
                return worker()

            return formula

        var_name = f"weak_ctx_{mode}"
        system.add_variable(
            _make_month_variable(var_name, "Weak ctx", _make_formula(mode, state))
        )
        sim = Simulation(tax_benefit_system=system, situation=SITUATION)
        sim_any: Any = sim
        sim_any.branches = weakref.WeakValueDictionary()
        if mode == "preexisting":
            state["seed"] = sim.get_branch("b")
        out = sim.calculate(var_name, period)
        assert state["calls"] == 2
        np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))
        cached = sim.calculate(var_name, period)
        np.testing.assert_array_equal(
            cached, np.array([5000.0, 2500.0], dtype=np.float32)
        )


def test_dictless_standin_forwarding_dunder_dict_preserves_backing_track():
    """A dictless stand-in forwarding ``__dict__`` keeps backing simulation intact."""
    from typing import Any

    period = _test_period()
    system = CountryTaxBenefitSystem()
    state: dict[str, Any] = {"calls": 0}

    def standin_formula(person: Any, period: Any, parameters: Any):
        state["calls"] += 1
        a = person.simulation.get_branch("a")
        _ = a.calculate("age", period)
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
        return sal

    system.add_variable(
        _make_month_variable("dictless_fwd", "Dictless fwd", standin_formula)
    )
    sim = Simulation(tax_benefit_system=system, situation=SITUATION)
    a0 = sim.get_branch("a")
    a0.set_input("salary", period, [5000, 2500])

    class ForwardingStandIn:
        __slots__ = ()
        get_branch = Simulation.get_branch

        def __getattr__(self, name: str):
            return getattr(a0, name)

    property_dict_standin_cls: Any = type(
        "PropertyDictStandIn",
        (),
        {
            "__slots__": (),
            "get_branch": Simulation.get_branch,
            "__dict__": property(lambda self: a0.__dict__),
            "__getattr__": lambda self, name: getattr(a0, name),
        },
    )

    for standin_cls in (ForwardingStandIn, property_dict_standin_cls):
        state["calls"] = 0
        sim = Simulation(tax_benefit_system=system, situation=SITUATION)
        a0 = sim.get_branch("a")
        a0.set_input("salary", period, [5000, 2500])
        parent_any: Any = standin_cls()
        sim_branches: Any = sim.branches
        sim_branches["a"] = parent_any
        out = sim.calculate("dictless_fwd", period)
        assert state["calls"] == 2
        np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_nested_branch_calculations_deduplicate_retained_references():
    """Nested calculations do not duplicate retained weak-registry refs."""
    import weakref
    from typing import Any

    from policyengine_core.simulations.simulation import _calculation_frames

    period = _test_period()
    depth = 16
    sys_nested = CountryTaxBenefitSystem()
    observed_counts: list[int] = []

    def _make_chain_fn(level: int):
        def fn(person: Any, period: Any, parameters: Any):
            if level == depth - 1:
                leaf = person.simulation.get_branch("leaf")
                return leaf.calculate("salary", period).copy()
            nxt = person.simulation.get_branch(f"n{level}")
            out = nxt.calculate(f"chain_{level + 1}", period)
            if level == 0:
                frames = _calculation_frames.get()
                if frames:
                    observed_counts.append(len(frames[0].retained_branches))
            return out

        return fn

    for lv in range(depth):
        sys_nested.add_variable(
            _make_month_variable(f"chain_{lv}", f"Chain {lv}", _make_chain_fn(lv))
        )
    sim_n = Simulation(tax_benefit_system=sys_nested, situation=SITUATION)
    cur_b: Any = sim_n
    for lv in range(depth - 1):
        cur_b = cur_b.get_branch(f"n{lv}")
    cur_b.branches = weakref.WeakValueDictionary()
    _ = sim_n.calculate("chain_0", period)
    assert observed_counts == [1]


@pytest.mark.parametrize("mode", ["direct", "context", "thread"])
def test_weakly_registered_ancestor_survives_preexisting_grandchild(mode: str):
    """Preexisting grandchild under weakly registered ancestor stays alive."""
    import contextvars
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any

    period = _test_period()
    sys_gc = CountryTaxBenefitSystem()
    st: dict[str, Any] = {"calls": 0}

    def fn(person: Any, period: Any, parameters: Any):
        st["calls"] += 1

        def worker():
            b = st.pop("seed", None) or person.simulation.get_branch("a").get_branch(
                "b"
            )
            out = b.calculate("salary", period).copy()
            if st["calls"] == 1:
                b.set_input("salary", period, [5000, 2500])
            del b
            gc.collect()
            return out

        if mode == "context":
            return contextvars.Context().run(worker)
        if mode == "thread":
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(worker).result()
        return worker()

    vname = f"weak_anc_{mode}"
    sys_gc.add_variable(_make_month_variable(vname, "Weak anc", fn))
    sim_g = Simulation(tax_benefit_system=sys_gc, situation=SITUATION)
    sim_g_any: Any = sim_g
    sim_g_any.branches = weakref.WeakValueDictionary()
    st["seed"] = sim_g.get_branch("a").get_branch("b")
    out = sim_g.calculate(vname, period)
    assert st["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


@pytest.mark.parametrize("mode", ["context", "thread"])
def test_converting_registry_to_weak_inside_worker_retains_branch(mode: str):
    """Converting a registry to WeakValueDictionary inside a worker retains branch."""
    import contextvars
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any

    period = _test_period()
    sys_wc = CountryTaxBenefitSystem()
    st_w: dict[str, Any] = {"calls": 0}

    def fn(person: Any, period: Any, parameters: Any):
        st_w["calls"] += 1
        root: Any = person.simulation

        def worker():
            b = root.get_branch("b")
            out = b.calculate("salary", period).copy()
            if st_w["calls"] == 1:
                b.set_input("salary", period, [5000, 2500])
                root.branches = weakref.WeakValueDictionary(root.branches)
            del b
            gc.collect()
            return out

        if mode == "context":
            return contextvars.Context().run(worker)
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(worker).result()

    vname = f"weak_conv_{mode}"
    sys_wc.add_variable(_make_month_variable(vname, "Weak conv", fn))
    sim_w = Simulation(tax_benefit_system=sys_wc, situation=SITUATION)
    out = sim_w.calculate(vname, period)
    assert st_w["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_drop_computed_arrays_retains_preexisting_weak_branch():
    """``drop_computed_arrays()`` retains preexisting weakly registered branch."""
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    sys_dc = CountryTaxBenefitSystem()
    st_dc: dict[str, Any] = {}

    def drop_fn(person: Any, period: Any, parameters: Any):
        b = st_dc.pop("seed")
        b.drop_computed_arrays()
        del b
        gc.collect()
        return person.simulation.get_branch("b").calculate("salary", period).copy()

    sys_dc.add_variable(_make_month_variable("weak_drop", "Weak drop", drop_fn))
    sim_dc = Simulation(tax_benefit_system=sys_dc, situation=SITUATION)
    sim_dc_any: Any = sim_dc
    sim_dc_any.branches = weakref.WeakValueDictionary()
    seed_b = sim_dc.get_branch("b")
    seed_b.set_input("salary", period, [5000, 2500])
    st_dc["seed"] = seed_b
    del seed_b
    out = sim_dc.calculate("weak_drop", period)
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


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


@pytest.mark.parametrize("mode", ["context", "thread"])
def test_nested_worker_registry_conversion_retains_outer_observed_branch(mode: str):
    """Registry conversion inside a nested worker frame retains outer reads."""
    import contextvars
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any

    period = _test_period()
    sys_nw = CountryTaxBenefitSystem()

    def worker_var_fn(person: Any, period: Any, parameters: Any):
        root: Any = person.simulation.parent_branch
        root.branches = weakref.WeakValueDictionary(root.branches)
        return person("salary", period)

    def outer_fn(person: Any, period: Any, parameters: Any):
        root = person.simulation
        _ = root.get_branch("b").calculate("salary", period)
        sib = root.get_branch("a")

        def run_worker():
            return sib.calculate("worker_conv", period)

        if mode == "context":
            contextvars.Context().run(run_worker)
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(run_worker).result()
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    sys_nw.add_variable(_make_month_variable("worker_conv", "Worker", worker_var_fn))
    sys_nw.add_variable(_make_month_variable("outer_conv", "Outer", outer_fn))
    sim = Simulation(tax_benefit_system=sys_nw, situation=SITUATION)
    sim.get_branch("b").set_input("salary", period, [5000, 2500])
    out = sim.calculate("outer_conv", period)
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))
    cached = sim.calculate("outer_conv", period)
    np.testing.assert_array_equal(cached, np.array([5000.0, 2500.0], dtype=np.float32))


def test_rebuilding_weak_registry_retains_previously_observed_branch():
    """Deleting then rebuilding a weak registry retains observed branches."""
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    sys_rw = CountryTaxBenefitSystem()

    def rebuild_fn(person: Any, period: Any, parameters: Any):
        root: Any = person.simulation
        b = root.get_branch("b")
        b.calculate("salary", period)
        del root.branches["b"]
        root.branches = weakref.WeakValueDictionary()
        root.branches["b"] = b
        del b
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    sys_rw.add_variable(_make_month_variable("rebuild_weak", "Rebuild", rebuild_fn))
    sim = Simulation(tax_benefit_system=sys_rw, situation=SITUATION)
    sim.get_branch("b").set_input("salary", period, [5000, 2500])
    out = sim.calculate("rebuild_weak", period)
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_reparented_grandchild_still_retains_weak_ancestor():
    """Reparenting a grandchild does not release its observed weak ancestor."""
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    sys_rp = CountryTaxBenefitSystem()
    saved: dict[str, Any] = {}

    def reparent_fn(person: Any, period: Any, parameters: Any):
        root = person.simulation
        c = saved["c"]
        c.calculate("salary", period)
        del c.parent_branch.branches["c"]
        c.parent_branch = root
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    sys_rp.add_variable(_make_month_variable("reparent_gc", "Reparent", reparent_fn))
    sim = Simulation(tax_benefit_system=sys_rp, situation=SITUATION)
    sim_any: Any = sim
    sim_any.branches = weakref.WeakValueDictionary()
    b = sim.get_branch("b")
    b.set_input("salary", period, [5000, 2500])
    saved["c"] = b.get_branch("c")
    del b
    out = sim.calculate("reparent_gc", period)
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))


def test_simulation_subclass_with_locking_dict_property():
    """Locking ``__dict__`` Simulation subclass tracks clones, deps, and GC."""
    import gc
    from threading import Lock
    from typing import Any

    period = _test_period()
    lock = Lock()
    reentered = {"flag": False}
    sim_dict_desc: Any = Simulation.__dict__["__dict__"]

    def _dict_getter(self: Any) -> dict[str, Any]:
        if not lock.acquire(blocking=False):
            reentered["flag"] = True
            raise RuntimeError
        try:
            return sim_dict_desc.__get__(self, Simulation)
        finally:
            lock.release()

    dict_sim_cls: Any = type(
        "LockingDictSim",
        (Simulation,),
        {
            "default_tax_benefit_system": CountryTaxBenefitSystem,
            "default_tax_benefit_system_instance": CountryTaxBenefitSystem(),
            "__dict__": property(_dict_getter),
        },
    )

    # 1. Stale clone retry
    sys_cl = CountryTaxBenefitSystem()
    st_cl: dict[str, Any] = {"calls": 0, "vals": [4000, 2500]}

    def clone_fn(person: Any, period: Any, parameters: Any):
        st_cl["calls"] += 1
        c = person.simulation.clone()
        c.set_input("salary", period, st_cl["vals"])
        out = c.calculate("salary", period).copy()
        if st_cl["calls"] == 1:
            st_cl["vals"] = [5000, 2500]
            c.set_input("salary", period, st_cl["vals"])
            c.drop_computed_arrays()
        del c
        gc.collect()
        return out

    sys_cl.add_variable(_make_month_variable("dict_clone", "Dict clone", clone_fn))
    sim_cl = dict_sim_cls(tax_benefit_system=sys_cl, situation=SITUATION)
    out = sim_cl.calculate("dict_clone", period)
    assert st_cl["calls"] == 2
    np.testing.assert_array_equal(out, np.array([5000.0, 2500.0], dtype=np.float32))

    # 2. Current-law dependency recording
    def cl_dep_fn(person: Any, period: Any, parameters: Any):
        return person.simulation.current_law_simulation().calculate("salary", period)

    sim_dp = dict_sim_cls(situation=SITUATION, reform=())
    sim_dp.tax_benefit_system.add_variable(
        _make_month_variable("dict_cl_dep", "Dict cl", cl_dep_fn)
    )
    with sim_dp.record_dependencies() as deps:
        sim_dp.calculate("dict_cl_dep", period)
    assert deps.record().system_changes == {}

    # 3. Finalization under lock does not invoke locking __dict__ property
    sim_gc = dict_sim_cls(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ch = sim_gc.get_branch("child")
    ch.get_branch("grandchild")
    del ch
    with lock:
        sim_dict_desc.__get__(sim_gc, Simulation)["branches"].clear()
        gc.collect()
    assert reentered["flag"] is False


def test_assigning_locking_weak_registry_outside_calculation_does_not_reenter():
    """Assigning a locking WeakValueDictionary outside calculations skips values()."""
    import weakref
    from threading import Lock
    from typing import Any

    lock = Lock()
    reentered = {"flag": False}

    class LockingWeakDict(weakref.WeakValueDictionary):
        def values(self):
            if not lock.acquire(blocking=False):
                reentered["flag"] = True
                raise RuntimeError
            try:
                return super().values()
            finally:
                lock.release()

    sim: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    with lock:
        sim.branches = LockingWeakDict()
    assert reentered["flag"] is False

    # Also inside a formula calculation (must not call values())
    period = _test_period()
    sys_lw = CountryTaxBenefitSystem()

    def swap_in_formula(person: Any, period: Any, parameters: Any):
        with lock:
            person.simulation.branches = LockingWeakDict()
        return person("salary", period)

    sys_lw.add_variable(_make_month_variable("lw_swap", "LW swap", swap_in_formula))
    sim2 = Simulation(tax_benefit_system=sys_lw, situation=SITUATION)
    sim2.calculate("lw_swap", period)
    assert reentered["flag"] is False


def test_r19_sibling_worker_and_popped_vs_unobserved_weak_conversion():
    """Sibling worker conversion retains observed reads without pinning unobserved."""
    import contextvars
    import gc
    import weakref
    from typing import Any

    period = _test_period()
    sys_sib = CountryTaxBenefitSystem()

    def w_fn(person: Any, period: Any, parameters: Any):
        root: Any = person.simulation.parent_branch
        root.branches = weakref.WeakValueDictionary(root.branches)
        return person("salary", period)

    def a_fn(person: Any, period: Any, parameters: Any):
        root = person.simulation.parent_branch
        _ = root.get_branch("b").calculate("salary", period)
        sib_c = root.get_branch("c")
        contextvars.Context().run(lambda: sib_c.calculate("sib_w", period))
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    sys_sib.add_variable(_make_month_variable("sib_w", "Sib w", w_fn))
    sys_sib.add_variable(_make_month_variable("sib_a", "Sib a", a_fn))
    s1 = Simulation(tax_benefit_system=sys_sib, situation=SITUATION)
    s1.get_branch("b").set_input("salary", period, [5000, 2500])
    out1 = s1.get_branch("a").calculate("sib_a", period)
    np.testing.assert_array_equal(out1, np.array([5000.0, 2500.0], dtype=np.float32))

    sys_pop = CountryTaxBenefitSystem()

    def pop_fn(person: Any, period: Any, parameters: Any):
        root: Any = person.simulation
        b = root.branches.pop("b")
        b.calculate("salary", period)
        root.branches = weakref.WeakValueDictionary()
        root.branches["b"] = b
        del b
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    def unobs_fn(person: Any, period: Any, parameters: Any):
        root: Any = person.simulation
        root.branches = weakref.WeakValueDictionary(root.branches)
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    sys_pop.add_variable(_make_month_variable("pop_rd", "Pop rd", pop_fn))
    sys_pop.add_variable(_make_month_variable("unobs_rd", "Unobs rd", unobs_fn))
    s2 = Simulation(tax_benefit_system=sys_pop, situation=SITUATION)
    s2.get_branch("b").set_input("salary", period, [5000, 2500])
    out2 = s2.calculate("pop_rd", period)
    np.testing.assert_array_equal(out2, np.array([5000.0, 2500.0], dtype=np.float32))

    s3 = Simulation(tax_benefit_system=sys_pop, situation=SITUATION)
    s3.get_branch("b").set_input("salary", period, [5000, 2500])
    out3 = s3.calculate("unobs_rd", period)
    np.testing.assert_array_equal(out3, np.array([4000.0, 2500.0], dtype=np.float32))


def test_r19_mid_calc_reparent_proxy_and_locking_getattribute():
    """Mid-calc reparent, property parent, weakref proxy, and __getattribute__ lock."""
    import gc
    import weakref
    from threading import Lock
    from typing import Any

    period = _test_period()
    sys_rp = CountryTaxBenefitSystem()

    def inner_reparent(person: Any, period: Any, parameters: Any):
        c = person.simulation
        b = c.parent_branch
        root = b.parent_branch
        del b.branches["c"]
        c.parent_branch = root
        return person("salary", period)

    def outer_reparent(person: Any, period: Any, parameters: Any):
        saved_c.calculate("inner_rp", period)
        gc.collect()
        return person.simulation.get_branch("b").calculate("salary", period).copy()

    sys_rp.add_variable(_make_month_variable("inner_rp", "In rp", inner_reparent))
    sys_rp.add_variable(_make_month_variable("outer_rp", "Out rp", outer_reparent))

    prop_parent_cls: Any = type(
        "PropParentSim",
        (Simulation,),
        {
            "parent_branch": property(
                lambda self: self.__dict__.get("_prop_parent"),
                lambda self, val: self.__dict__.__setitem__("_prop_parent", val),
            )
        },
    )
    s4: Any = prop_parent_cls(tax_benefit_system=sys_rp, situation=SITUATION)
    s4.branches = weakref.WeakValueDictionary()
    b4 = s4.get_branch("b")
    b4.set_input("salary", period, [5000, 2500])
    saved_c = b4.get_branch("c")
    del b4
    out4 = s4.calculate("outer_rp", period)
    np.testing.assert_array_equal(out4, np.array([5000.0, 2500.0], dtype=np.float32))

    s5 = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    child5: Any = s5.get_branch("child")
    child5.parent_branch = weakref.proxy(s5)

    glock = Lock()
    greentered = {"flag": False}

    class LockingGetAttrSim(Simulation):
        def __getattribute__(self, name: str) -> Any:
            if name in ("branch_name", "parent_branch"):
                if not glock.acquire(blocking=False):
                    greentered["flag"] = True
                    raise RuntimeError
                try:
                    return object.__getattribute__(self, name)
                finally:
                    glock.release()
            return object.__getattribute__(self, name)

    s6 = LockingGetAttrSim(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ch6 = s6.get_branch("child")
    ch6.get_branch("grandchild")
    with glock:
        ch6.branch_name = "alt"
        del ch6.parent_branch
    del ch6
    with glock:
        object.__getattribute__(s6, "__dict__")["branches"].clear()
        gc.collect()
    assert greentered["flag"] is False
