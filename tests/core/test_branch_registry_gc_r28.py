"""R28 regression tests for branch-clone zero retention, weak aliases, and GC safety."""

from __future__ import annotations

import collections
import contextlib
import contextvars
import copy
import gc
import weakref
from threading import Lock
from typing import Any

import numpy as np
from policyengine_core.simulations import Simulation

from tests.core.test_temporary_branch import (
    SITUATION,
    CountryTaxBenefitSystem,
    _make_month_variable,
    _test_period,
)


def test_r28_branch_clone_derivative_and_temp_child_zero_retention():
    """Verify existing-branch clones, derivatives, and temp-branch children release."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    refs: list[weakref.ref] = []
    peak = [0, 0]

    def f_many(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        cur_f = next(iter(r._open_frames))
        for i in range(64):
            b = r.get_branch(f"b{i}")
            b.calculate("salary", period)
            refs.append(weakref.ref(b))
            del r.branches[f"b{i}"]
            del b
        peak[0] = max(peak[0], len(cur_f.retained_branches))
        peak[1] = max(peak[1], len(cur_f.export_retained))
        gc.collect()
        return r.calculate("salary", period).copy()

    def f_temp_child(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        cur_f = next(iter(r._open_frames))
        for i in range(64):
            with r.temporary_branch(f"tmp{i}") as tb:
                ch = tb.get_branch("child")
                ch.calculate("salary", period)
                refs.append(weakref.ref(tb))
                refs.append(weakref.ref(ch))
                del ch
            del tb
        peak[0] = max(peak[0], len(cur_f.retained_branches))
        peak[1] = max(peak[1], len(cur_f.export_retained))
        gc.collect()
        return r.calculate("salary", period).copy()

    t.add_variable(_make_month_variable("f_many", "FM", f_many))
    t.add_variable(_make_month_variable("f_temp_child", "FTC", f_temp_child))

    root = Simulation(tax_benefit_system=t, situation=SITUATION)
    br_clone = root.get_branch("br").clone()
    br_clone.calculate("f_many", p)
    assert sum(ref() is not None for ref in refs) == 0
    assert peak == [0, 0]

    refs.clear()
    peak[:] = [0, 0]
    root2 = Simulation(tax_benefit_system=t, situation=SITUATION)
    root2.get_branch("br").derivative("f_many", "salary", p)
    assert sum(ref() is not None for ref in refs) == 0
    assert peak == [0, 0]

    refs.clear()
    peak[:] = [0, 0]
    root3 = Simulation(tax_benefit_system=t, situation=SITUATION)
    root3.get_branch("br").clone().calculate("f_temp_child", p)
    assert sum(ref() is not None for ref in refs) == 0
    assert peak == [0, 0]


def test_r28_temp_weak_alias_and_popped_foreign_branch():
    """Verify temp-branch weak aliases and popped foreign branches keep inputs."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)

    t1 = CountryTaxBenefitSystem()
    other1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    other1.branches = weakref.WeakValueDictionary()

    def f_tmp_alias(person: Any, period: Any, _p: Any):
        with person.simulation.temporary_branch("tmp") as tb:
            tb.set_input("salary", period, [5000, 2500])
            other1.branches["alias"] = tb
            other1.get_branch("alias").calculate("salary", period)
        del tb
        gc.collect()
        return other1.get_branch("alias").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("f_tmp_alias", "FTA", f_tmp_alias))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    np.testing.assert_array_equal(s1.calculate("f_tmp_alias", p), exp5)

    for op in ("read", "mutate", "drop"):
        t2: Any = CountryTaxBenefitSystem()
        hold2: dict[str, Any] = {}
        dup_box: dict[str, Any] = {}

        def f_popped(
            person: Any,
            period: Any,
            _p: Any,
            action: str = op,
            h: dict[str, Any] = hold2,
            db: dict[str, Any] = dup_box,
        ):
            al = h["b"]
            if action == "read":
                al.calculate("salary", period)
            elif action == "mutate":
                al.set_input("salary", period, [5200, 2500])
            else:
                al.drop_computed_arrays()
            del al
            h.clear()
            gc.collect()
            return db["dup"].get_branch("b").calculate("salary", period).copy()

        t2.add_variable(_make_month_variable("f_popped", "FPOP", f_popped))
        orig: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
        orig.branches = weakref.WeakValueDictionary()
        dup: Any = copy.deepcopy(orig)
        foreign = Simulation(tax_benefit_system=t2, situation=SITUATION)
        del orig
        gc.collect()
        src = Simulation(tax_benefit_system=t2, situation=SITUATION)
        al = src.get_branch("x")
        del src.branches["x"]
        al.set_input("salary", p, [5000, 2500])
        t2.simulation = foreign
        dup.branches["b"] = al
        hold2["b"] = al
        dup_box["dup"] = dup
        del al
        want = exp52 if op == "mutate" else exp5
        np.testing.assert_array_equal(foreign.calculate("f_popped", p), want)


def test_r28_foreign_alias_child_and_ctor_weak_alias():
    """Verify foreign alias child reads and constructor-only weak aliases."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    for kind in ("clone", "fresh"):
        t3 = CountryTaxBenefitSystem()
        saved3: dict[str, Any] = {}

        def f_child_read(
            person: Any, period: Any, _p: Any, box: dict[str, Any] = saved3
        ):
            r: Any = person.simulation
            box.pop("c").calculate("salary", period)
            gc.collect()
            return r.get_branch("b").calculate("salary", period).copy()

        t3.add_variable(_make_month_variable("f_child_read", "FCR", f_child_read))
        owner: Any = Simulation(tax_benefit_system=t3, situation=SITUATION)
        owner.branches = weakref.WeakValueDictionary()
        alias: Any = (
            owner.clone()
            if kind == "clone"
            else Simulation(
                tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
            )
        )
        alias.set_input("salary", p, [5000, 2500])
        owner.branches["b"] = alias
        saved3["c"] = alias.get_branch("c")
        del alias
        np.testing.assert_array_equal(owner.calculate("f_child_read", p), exp5)

    first_person = next(iter(SITUATION["persons"]))
    t4 = CountryTaxBenefitSystem()

    def f_ctor(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        sit = copy.deepcopy(SITUATION)
        sit["persons"][first_person]["salary"] = {str(period): 5000}
        al = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=sit)
        r.branches["alias"] = al
        del al
        gc.collect()
        return r.get_branch("alias").calculate("salary", period).copy()

    t4.add_variable(_make_month_variable("f_ctor", "FCT", f_ctor))
    s4: Any = Simulation(tax_benefit_system=t4, situation=SITUATION)
    s4.branches = weakref.WeakValueDictionary()
    np.testing.assert_array_equal(s4.calculate("f_ctor", p), exp5)


def test_r28_locked_eq_rekey_during_gc():
    """Verify locked str __eq__ keys do not reenter during GC rekey."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    eqlock = Lock()

    class LockedEqStr(str):
        __slots__ = ()
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            if not eqlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return str.__eq__(self, other)
            finally:
                eqlock.release()

    t1 = CountryTaxBenefitSystem()
    st1 = {"calls": 0}
    rekey_call = 2

    def f_rekey_locked(person: Any, period: Any, _p: Any):
        st1["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st1["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif st1["calls"] == rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            del a.branches["b"]
            a.branches[LockedEqStr("b")] = b
            del person.simulation.branches["a"]
            del a, b
            with eqlock:
                gc.collect()
        return sal

    t1.add_variable(_make_month_variable("f_rekey_locked", "FRL", f_rekey_locked))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("a").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s1.calculate("f_rekey_locked", p), exp5)
    assert st1["calls"] == rekey_call


def test_r28_guarded_counters_fast_cache_delete_and_put():
    """Verify fast-cache hits, delete_arrays, and put_in_cache avoid reentry."""
    p = _test_period()

    for attr in ("_input_epoch", "_inputs_set"):
        lk = Lock()

        def _make_getter(a: str, lock: Lock):
            def _get(self: Any) -> int:
                if not lock.acquire(blocking=False):
                    raise RuntimeError
                try:
                    return self.__dict__.get(f"_raw_{a}", 0)
                finally:
                    lock.release()

            return _get

        cls: Any = type(
            f"FastGuard_{attr}",
            (Simulation,),
            {
                attr: property(
                    _make_getter(attr, lk),
                    lambda self, val, a=attr: self.__dict__.__setitem__(
                        f"_raw_{a}", val
                    ),
                )
            },
        )
        t2 = CountryTaxBenefitSystem()
        sim: Any = cls(tax_benefit_system=t2, situation=SITUATION)
        warmed = sim.calculate("income_tax", p).copy()
        with lk:
            np.testing.assert_array_equal(sim.calculate("income_tax", p), warmed)

        def f_foreign_fast(
            person: Any, period: Any, _p: Any, lock: Lock = lk, s: Any = sim
        ):
            with lock:
                return s.calculate("income_tax", period).copy()

        def f_del_put(person: Any, period: Any, _p: Any, lock: Lock = lk, s: Any = sim):
            with lock:
                s.delete_arrays("salary", period)
                s.get_holder("salary").put_in_cache(
                    np.array([4000.0, 2500.0], np.float32), period
                )
            return person("salary", period)

        t2.add_variable(_make_month_variable("f_foreign_fast", "FFF", f_foreign_fast))
        t2.add_variable(_make_month_variable("f_del_put", "FDP", f_del_put))
        other = Simulation(tax_benefit_system=t2, situation=SITUATION)
        if attr == "_inputs_set":
            np.testing.assert_array_equal(other.calculate("f_foreign_fast", p), warmed)
        other.calculate("f_del_put", p)


def test_r30_cross_branch_ctor_and_child_weak_aliases():
    """Verify cross-branch constructor-only and child-read weak aliases."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    first_person = next(iter(SITUATION["persons"]))
    t1 = CountryTaxBenefitSystem()

    def f_ctor_parent(person: Any, period: Any, _p: Any):
        r: Any = person.simulation.parent_branch
        sit = copy.deepcopy(SITUATION)
        sit["persons"][first_person]["salary"] = {str(period): 5000}
        al = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=sit)
        r.branches["alias"] = al
        del al
        gc.collect()
        return r.get_branch("alias").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("f_ctor_parent", "FCP", f_ctor_parent))
    s1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.branches = weakref.WeakValueDictionary()
    np.testing.assert_array_equal(
        s1.get_branch("caller").calculate("f_ctor_parent", p), exp5
    )

    for mode in ("fresh", "popped", "detached"):
        t2: Any = CountryTaxBenefitSystem()
        saved2: dict[str, Any] = {}

        def f_child_parent(
            person: Any, period: Any, _p: Any, box: dict[str, Any] = saved2
        ):
            r: Any = person.simulation.parent_branch
            box.pop("c").calculate("salary", period)
            gc.collect()
            return r.get_branch("b").calculate("salary", period).copy()

        t2.add_variable(_make_month_variable("f_child_parent", "FCHP", f_child_parent))
        owner: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
        owner.branches = weakref.WeakValueDictionary()
        if mode == "fresh":
            alias: Any = Simulation(
                tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
            )
        else:
            src = Simulation(
                tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
            )
            alias = src.get_branch("x")
            del src.branches["x"]
            if mode == "detached":
                alias.parent_branch = None
        alias.set_input("salary", p, [5000, 2500])
        owner.branches["b"] = alias
        saved2["c"] = alias.get_branch("c")
        del alias
        np.testing.assert_array_equal(
            owner.get_branch("caller").calculate("f_child_parent", p), exp5
        )


def test_r30_direct_temp_weak_alias_and_raw_object_setattr_swap():
    """Verify direct temporary_branch weak-alias reads and raw object.__setattr__."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    for mode in ("alias", "tb"):
        t3 = CountryTaxBenefitSystem()
        other3: Any = Simulation(tax_benefit_system=t3, situation=SITUATION)
        other3.branches = weakref.WeakValueDictionary()

        def f_tmp_direct(
            person: Any,
            period: Any,
            _p: Any,
            read_mode: str = mode,
            o: Any = other3,
        ):
            with person.simulation.temporary_branch("tmp") as tb:
                tb.set_input("salary", period, [5000, 2500])
                o.branches["alias"] = tb
                if read_mode == "tb":
                    tb.calculate("salary", period)
                else:
                    o.branches["alias"].calculate("salary", period)
            del tb
            gc.collect()
            return o.get_branch("alias").calculate("salary", period).copy()

        t3.add_variable(_make_month_variable("f_tmp_direct", "FTD", f_tmp_direct))
        s3 = Simulation(tax_benefit_system=t3, situation=SITUATION)
        np.testing.assert_array_equal(s3.calculate("f_tmp_direct", p), exp5)

    t4 = CountryTaxBenefitSystem()
    hold4: dict[str, Any] = {}

    def o_obj_setattr(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
        del b
        hold4.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t4.add_variable(_make_month_variable("o_obj_setattr", "OOS", o_obj_setattr))
    s4 = Simulation(tax_benefit_system=t4, situation=SITUATION)
    b4 = s4.get_branch("b")
    b4.set_input("salary", p, [5000, 2500])
    hold4["b"] = b4
    del b4
    np.testing.assert_array_equal(s4.calculate("o_obj_setattr", p), exp5)


def test_r30_locked_hash_gc():
    """Verify LockedHashStr in _gc_registered_as never reenters __hash__."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)

    hlock = Lock()

    class LockedHashStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            if not hlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return str.__hash__(self)
            finally:
                hlock.release()

    t1 = CountryTaxBenefitSystem()
    st1 = {"calls": 0}
    rekey_call = 2

    def f_locked_hash(person: Any, period: Any, _p: Any):
        st1["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st1["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif st1["calls"] == rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            del a.branches["b"]
            a.branches["alias"] = b
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    t1.add_variable(_make_month_variable("f_locked_hash", "FLH", f_locked_hash))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    a1 = s1.get_branch("a")
    a1.set_input("salary", p, [5000, 2500])
    a1.branches[LockedHashStr("alias")] = a1.get_branch("placeholder")
    del a1
    with hlock:
        np.testing.assert_array_equal(s1.calculate("f_locked_hash", p), exp4)
    expected_calls = 3
    assert st1["calls"] == expected_calls


def test_r30_dictless_parent_fast_cache():
    """Verify dictless parent stand-in avoids guarded counters on child fast-cache."""
    p = _test_period()
    for attr in ("_input_epoch", "_inputs_set"):
        lk = Lock()

        def _make_err(lock: Lock):
            def _get(_self: Any) -> int:
                if not lock.acquire(blocking=False):
                    raise RuntimeError
                try:
                    return 0
                finally:
                    lock.release()

            return _get

        standin_cls: Any = type(
            f"DictlessParent_{attr}",
            (),
            {
                "__slots__": (
                    "parent_branch",
                    "branches",
                    "_open_frames",
                    "_calculations_in_flight",
                ),
                attr: property(_make_err(lk)),
            },
        )
        parent = standin_cls()
        parent.parent_branch = None
        parent.branches = {}
        parent._open_frames = set()
        parent._calculations_in_flight = 0
        ch: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        ch.parent_branch = parent
        warmed = ch.calculate("income_tax", p).copy()
        with lk:
            np.testing.assert_array_equal(ch.calculate("income_tax", p), warmed)


def test_r30_copied_property_epoch_and_separate_clone_temp_branch():
    """Verify copied property-epoch caching and separate clone temporary_branch GC."""
    p = _test_period()

    prop_cls: Any = type(
        "PropCopyEpochSim",
        (Simulation,),
        {
            "_input_epoch": property(
                lambda self: self.__dict__.get("_ep", 0),
                lambda self, val: self.__dict__.__setitem__("_ep", val),
            )
        },
    )
    for copier in (copy.copy, copy.deepcopy):
        t3 = CountryTaxBenefitSystem()
        src3: Any = prop_cls(tax_benefit_system=t3, situation=SITUATION)
        src3.drop_computed_arrays()
        want3 = src3.calculate("income_tax", p).copy()
        dup3 = copier(src3)
        calls3 = {"n": 0}

        def f_read_dup(
            person: Any, period: Any, _p: Any, d: Any = dup3, c: dict[str, int] = calls3
        ):
            c["n"] += 1
            return d.calculate("income_tax", period).copy()

        t3.add_variable(_make_month_variable("f_read_dup", "FRD", f_read_dup))
        reader3 = Simulation(tax_benefit_system=t3, situation=SITUATION)
        np.testing.assert_array_equal(reader3.calculate("f_read_dup", p), want3)
        assert calls3["n"] == 1
        np.testing.assert_array_equal(reader3.calculate("f_read_dup", p), want3)
        assert calls3["n"] == 1

    t4 = CountryTaxBenefitSystem()
    refs4: list[weakref.ref] = []

    def f_clone_temp(person: Any, period: Any, _p: Any):
        owner = person.simulation.clone()
        for i in range(16):
            with owner.temporary_branch(f"t{i}") as tb:
                tb.calculate("salary", period)
                refs4.append(weakref.ref(tb))
            del tb
        gc.collect()
        return person("salary", period)

    t4.add_variable(_make_month_variable("f_clone_temp", "FCTMP", f_clone_temp))
    s4 = Simulation(tax_benefit_system=t4, situation=SITUATION)
    s4.calculate("f_clone_temp", p)
    assert sum(ref() is not None for ref in refs4) == 0


def test_r33_raw_swap_resurrection_and_temp():
    """Verify raw-swap rescue refreshes track refs and skips temp deletions."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)

    t1 = CountryTaxBenefitSystem()
    st1 = {"n": 0}

    def f_resurrect(person: Any, period: Any, _p: Any):
        st1["n"] += 1
        r: Any = person.simulation
        b = r.get_branch("b")
        val = b.calculate("salary", period).copy()
        if st1["n"] == 1:
            object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
            del b
            gc.collect()
            r.get_branch("b").set_input("salary", period, [5200, 2500])
        return val

    t1.add_variable(_make_month_variable("f_resurrect", "FRES", f_resurrect))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s1.calculate("f_resurrect", p), exp52)
    np.testing.assert_array_equal(s1.calculate("f_resurrect", p), exp52)

    t2 = CountryTaxBenefitSystem()

    def f_tmp_swap(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        with r.temporary_branch("tmp") as b:
            b.set_input("salary", period, [5000, 2500])
            b.calculate("salary", period)
            object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
        del b
        gc.collect()
        return r.get_branch("tmp").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_tmp_swap", "FTS", f_tmp_swap))
    s2 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    np.testing.assert_array_equal(s2.calculate("f_tmp_swap", p), exp4)


def test_r33_raw_swap_observed_mutations_and_child():
    """Verify raw-swap rescue preserves mutations, child reads, and drops."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)
    for mode in ("mutate", "child_read", "drop"):
        t3 = CountryTaxBenefitSystem()

        def f_obs(person: Any, period: Any, _p: Any, m: str = mode):
            r: Any = person.simulation
            b = r.get_branch("b")
            if m == "mutate":
                b.set_input("salary", period, [5200, 2500])
            elif m == "child_read":
                c = b.get_branch("c")
                c.calculate("salary", period)
                del c
            else:
                b.drop_computed_arrays()
            object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
            del b
            gc.collect()
            return r.get_branch("b").calculate("salary", period).copy()

        t3.add_variable(_make_month_variable("f_obs", "FOBS", f_obs))
        s3 = Simulation(tax_benefit_system=t3, situation=SITUATION)
        s3.get_branch("b").set_input("salary", p, [5000, 2500])
        np.testing.assert_array_equal(
            s3.calculate("f_obs", p), exp52 if mode == "mutate" else exp5
        )


def test_r33_foreign_weak_aliases_and_branch_clone_gc():
    """Verify post-read/deepcopy/custom weak aliases stay alive and branch clones GC."""
    from tests.core.test_branch_registry_gc_edges import (
        _DictWeakMap,
        _SlottedWeakMap,
    )

    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    for kind in (
        "wvd_after",
        "wvd_deepcopy",
        "slotted_before",
        "slotted_after",
        "slotted_deepcopy",
        "dictweak_before",
        "dictweak_after",
        "dictweak_deepcopy",
    ):
        t4 = CountryTaxBenefitSystem()
        other: Any = Simulation(tax_benefit_system=t4, situation=SITUATION)
        if kind.startswith("wvd"):
            other.branches = weakref.WeakValueDictionary()
        elif kind.startswith("slotted"):
            other.branches = _SlottedWeakMap()
        else:
            other.branches = _DictWeakMap()
        if kind.endswith("deepcopy"):
            other = copy.deepcopy(other)

        def f_alias(person: Any, period: Any, _p: Any, o: Any = other, k: str = kind):
            r: Any = person.simulation
            with r.temporary_branch("tmp") as b:
                b.set_input("salary", period, [5000, 2500])
                if not k.endswith("after"):
                    o.branches["alias"] = b
                b.calculate("salary", period)
                if k.endswith("after"):
                    o.branches["alias"] = b
            del b
            gc.collect()
            return o.branches["alias"].calculate("salary", period).copy()

        t4.add_variable(_make_month_variable("f_alias", "FALI", f_alias))
        s4 = Simulation(tax_benefit_system=t4, situation=SITUATION)
        np.testing.assert_array_equal(s4.calculate("f_alias", p), exp5)

    t5 = CountryTaxBenefitSystem()
    refs5: list[weakref.ref] = []

    def f_br_clone(person: Any, period: Any, _p: Any):
        owner = person.simulation.get_branch("existing").clone()
        for i in range(3):
            with owner.temporary_branch(f"tmp{i}") as tb:
                tb.set_input("salary", period, [5000 + i, 2500])
                ch = tb.get_branch("ch")
                ch.calculate("salary", period)
                refs5.append(weakref.ref(tb))
                refs5.append(weakref.ref(ch))
                del ch
            del tb
            gc.collect()
        return person("salary", period)

    t5.add_variable(_make_month_variable("f_br_clone", "FBC", f_br_clone))
    s5 = Simulation(tax_benefit_system=t5, situation=SITUATION)
    s5.get_branch("existing")
    s5.calculate("f_br_clone", p)
    assert sum(ref() is not None for ref in refs5) == 0


def test_r33_copied_prop_epoch_and_locked_hash_swap():
    """Verify copied property-epoch caching and LockedHashStr raw-swap GC."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    prop_cls: Any = type(
        "PropCopyEpochR33",
        (Simulation,),
        {
            "_input_epoch": property(
                lambda self: self.__dict__.get("_ep", 0),
                lambda self, val: self.__dict__.__setitem__("_ep", val),
            )
        },
    )
    for copier in (copy.copy, copy.deepcopy):
        t6 = CountryTaxBenefitSystem()
        calls6 = {"n": 0}

        def f_copy_ep(person: Any, period: Any, _p: Any, c: dict[str, int] = calls6):
            c["n"] += 1
            r: Any = person.simulation
            if "b" in r.branches:
                b = r.get_branch("b")
                val = b.calculate("income_tax", period).copy()
                del r.branches["b"]
                del b
                gc.collect()
                return val
            return r.calculate("income_tax", period).copy()

        t6.add_variable(_make_month_variable("f_copy_ep", "FCEP", f_copy_ep))
        src6: Any = prop_cls(tax_benefit_system=t6, situation=SITUATION)
        b6 = src6.get_branch("b")
        b6.set_input("salary", p, [5000, 2500])
        b6.drop_computed_arrays()
        want6 = b6.calculate("income_tax", p).copy()
        del b6
        if copier is copy.deepcopy:
            dup6 = copy.deepcopy(src6)
        else:
            dup6 = src6
            dup6.branches = {k: copy.copy(v) for k, v in src6.branches.items()}
        np.testing.assert_array_equal(dup6.calculate("f_copy_ep", p), want6)
        assert calls6["n"] == 1

    hlock = Lock()

    class LockedHashStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            if not hlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return str.__hash__(self)
            finally:
                hlock.release()

    t7 = CountryTaxBenefitSystem()

    def f_hash_swap(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
        b.branch_name = LockedHashStr("b")
        del b
        with hlock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t7.add_variable(_make_month_variable("f_hash_swap", "FHS", f_hash_swap))
    s7 = Simulation(tax_benefit_system=t7, situation=SITUATION)
    s7.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s7.calculate("f_hash_swap", p), exp5)


def test_r33_locked_eq_alias():
    """Verify LockedEqStr unrelated alias skips __eq__ in _gc_registered_as."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    eqlock = Lock()

    class LockedEqStr(str):
        __slots__ = ()

        def __eq__(self, other: object) -> bool:
            if not eqlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return str.__eq__(self, other)
            finally:
                eqlock.release()

        __hash__ = str.__hash__

    t8 = CountryTaxBenefitSystem()
    st8 = {"calls": 0}
    rekey_call = 2

    def f_eq_alias(person: Any, period: Any, _p: Any):
        st8["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st8["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif st8["calls"] == rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            del a.branches["b"]
            a.branches[LockedEqStr("alias")] = b
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    t8.add_variable(_make_month_variable("f_eq_alias", "FEA", f_eq_alias))
    s8 = Simulation(tax_benefit_system=t8, situation=SITUATION)
    a8 = s8.get_branch("a")
    a8.set_input("salary", p, [5000, 2500])
    del a8
    with eqlock:
        np.testing.assert_array_equal(s8.calculate("f_eq_alias", p), exp4)
    expected_calls = 3
    assert st8["calls"] == expected_calls


def test_r33_dictless_parent_warm_under_lock():
    """Verify dictless parent avoids guarded counters during initial warm."""
    p = _test_period()
    for attr in ("_input_epoch", "_inputs_set"):
        lk = Lock()

        def _make_err(lock: Lock):
            def _get(_self: Any) -> int:
                if not lock.acquire(blocking=False):
                    raise RuntimeError
                try:
                    return 0
                finally:
                    lock.release()

            return _get

        standin_cls: Any = type(
            f"DictlessWarm_{attr}",
            (),
            {
                "__slots__": (
                    "parent_branch",
                    "branches",
                    "_open_frames",
                    "_calculations_in_flight",
                ),
                attr: property(_make_err(lk)),
            },
        )
        parent = standin_cls()
        parent.parent_branch = None
        parent.branches = {}
        parent._open_frames = set()
        parent._calculations_in_flight = 0
        ch: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        ch.parent_branch = parent
        with lk:
            warmed = ch.calculate("income_tax", p).copy()
            np.testing.assert_array_equal(ch.calculate("income_tax", p), warmed)


def test_r37_pre_gc_weak_swap_descendant_and_copy():
    """Verify pre-GC weak-swap keeps descendants and shallow-copied branches live."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    t1 = CountryTaxBenefitSystem()
    st1 = {"n": 0}

    def f_desc(person: Any, period: Any, _p: Any):
        st1["n"] += 1
        r: Any = person.simulation
        c = r.get_branch("b").get_branch("c")
        val = c.calculate("salary", period).copy()
        if st1["n"] == 1:
            object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
            del c
            gc.collect()
            r.get_branch("b").get_branch("c").set_input("salary", period, [5200, 2500])
        return val

    t1.add_variable(_make_month_variable("f_desc", "FDESC", f_desc))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("b").get_branch("c").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s1.calculate("f_desc", p), exp52)
    np.testing.assert_array_equal(s1.calculate("f_desc", p), exp52)

    t2 = CountryTaxBenefitSystem()
    st2 = {"n": 0}
    hold2: dict[str, Any] = {}

    def f_copy_fin(person: Any, period: Any, _p: Any):
        st2["n"] += 1
        r: Any = person.simulation
        b = r.get_branch("b")
        val = b.calculate("salary", period).copy()
        if st2["n"] == 1:
            object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
            dup = copy.copy(b)
            del dup, b
            gc.collect()
            hold2["b"].set_input("salary", period, [5200, 2500])
        return val

    t2.add_variable(_make_month_variable("f_copy_fin", "FCF", f_copy_fin))
    s2 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    b2 = s2.get_branch("b")
    b2.set_input("salary", p, [5000, 2500])
    hold2["b"] = b2
    del b2
    np.testing.assert_array_equal(s2.calculate("f_copy_fin", p), exp52)


def test_r37_explicit_delete_after_weak_swap_and_former_cache():
    """Verify explicit deletes after weak-swap and former weak caches do not retain."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)

    t3 = CountryTaxBenefitSystem()

    def f_del_swap(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
        del r.branches["b"], b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t3.add_variable(_make_month_variable("f_del_swap", "FDS", f_del_swap))
    s3 = Simulation(tax_benefit_system=t3, situation=SITUATION)
    s3.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s3.calculate("f_del_swap", p), exp4)

    t11 = CountryTaxBenefitSystem()
    cache11: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
    other11: Any = Simulation(tax_benefit_system=t11, situation=SITUATION)
    other11.branches = cache11
    other11.branches = {}
    refs11: list[weakref.ref] = []

    def f_former(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(3):
            with r.temporary_branch(f"t{i}") as tb:
                cache11[f"t{i}"] = tb
                tb.calculate("salary", period)
                refs11.append(weakref.ref(tb))
            del tb
            gc.collect()
        return r.calculate("salary", period).copy()

    t11.add_variable(_make_month_variable("f_former", "FFRM", f_former))
    s11 = Simulation(tax_benefit_system=t11, situation=SITUATION)
    s11.calculate("f_former", p)
    assert sum(ref() is not None for ref in refs11) == 0


def test_r37_post_read_child_alias_and_slotted_chainmap_owners():
    """Verify post-read aliases and slotted-deepcopy / ChainMap weak owners."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for mode in ("temp_child", "manual_delete"):
        t4 = CountryTaxBenefitSystem()
        other4: Any = Simulation(tax_benefit_system=t4, situation=SITUATION)
        other4.branches = weakref.WeakValueDictionary()

        def f_post(person: Any, period: Any, _p: Any, o: Any = other4, md: str = mode):
            r: Any = person.simulation
            if md == "temp_child":
                with r.temporary_branch("tmp") as parent:
                    b = parent.get_branch("child")
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    o.branches["alias"] = b
                del parent, b
            else:
                b = r.get_branch("b")
                b.set_input("salary", period, [5200, 2500])
                b.calculate("salary", period)
                o.branches["alias"] = b
                del r.branches["b"], b
            gc.collect()
            return o.get_branch("alias").calculate("salary", period).copy()

        t4.add_variable(_make_month_variable("f_post", "FPST", f_post))
        s4 = Simulation(tax_benefit_system=t4, situation=SITUATION)
        np.testing.assert_array_equal(s4.calculate("f_post", p), exp52)

    class SlottedSim(Simulation):
        __slots__ = ("branches",)

    for kind in ("slotted_deepcopy", "chainmap"):
        t5 = CountryTaxBenefitSystem()
        if kind == "slotted_deepcopy":
            o5: Any = SlottedSim(tax_benefit_system=t5, situation=SITUATION)
            o5.branches = weakref.WeakValueDictionary()
            o5 = copy.deepcopy(o5)
        else:
            o5 = Simulation(tax_benefit_system=t5, situation=SITUATION)
            o5.branches = collections.ChainMap(weakref.WeakValueDictionary())

        def f_wrap(person: Any, period: Any, _p: Any, o: Any = o5):
            r: Any = person.simulation
            with r.temporary_branch("tmp") as b:
                b.set_input("salary", period, [5000, 2500])
                o.branches["alias"] = b
                b.calculate("salary", period)
            del b
            gc.collect()
            return o.branches["alias"].calculate("salary", period).copy()

        t5.add_variable(_make_month_variable("f_wrap", "FWRP", f_wrap))
        s5 = Simulation(tax_benefit_system=t5, situation=SITUATION)
        np.testing.assert_array_equal(s5.calculate("f_wrap", p), exp5)


def test_r37_failed_child_epoch_and_locked_wvd_setitem():
    """Verify failed child epochs and guarded WVD __setitem__ during GC."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    exp5 = np.array([5000.0, 2500.0], np.float32)

    prop_cls: Any = type(
        "PropFailEpochR37",
        (Simulation,),
        {
            "_input_epoch": property(
                lambda self: self.__dict__.get("_ep", 0),
                lambda self, val: self.__dict__.__setitem__("_ep", val),
            )
        },
    )
    t6 = CountryTaxBenefitSystem()

    def bad6(person: Any, period: Any, _p: Any):
        person.simulation.set_input("salary", period, [5200, 2500])
        raise RuntimeError

    def f_fail_ep(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        if "b" in r.branches:
            b = r.get_branch("b")
            val = b.calculate("salary", period).copy()
            with contextlib.suppress(RuntimeError):
                contextvars.Context().run(b.calculate, "bad6", period)
            del r.branches["b"], b
            gc.collect()
            return val
        return r.calculate("salary", period).copy()

    t6.add_variable(_make_month_variable("bad6", "BAD6", bad6))
    t6.add_variable(_make_month_variable("f_fail_ep", "FFEP", f_fail_ep))
    s6: Any = prop_cls(tax_benefit_system=t6, situation=SITUATION)
    s6.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s6.calculate("f_fail_ep", p), exp4)

    hlock = Lock()

    class LockedSetitemWVD(weakref.WeakValueDictionary):
        def __setitem__(self, key: Any, value: Any) -> None:
            if not hlock.acquire(blocking=False):
                raise RuntimeError
            try:
                super().__setitem__(key, value)
            finally:
                hlock.release()

    t8 = CountryTaxBenefitSystem()

    def f_locked_wvd(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        object.__setattr__(r, "branches", LockedSetitemWVD(r.branches))
        del b
        with hlock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t8.add_variable(_make_month_variable("f_locked_wvd", "FLW", f_locked_wvd))
    s8 = Simulation(tax_benefit_system=t8, situation=SITUATION)
    s8.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s8.calculate("f_locked_wvd", p), exp5)


def test_r37_type_sensitive_and_np_str_weak_swap_keys():
    """Verify TypeSensitiveStr and np.str_ keys survive weak-swap without clobber."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)

    class TypeSensitiveStr(str):
        __slots__ = ()

        def __eq__(self, other: object) -> bool:
            return type(other) is TypeSensitiveStr and str.__eq__(self, other)

        def __hash__(self) -> int:
            return hash((TypeSensitiveStr, str.__str__(self)))

    t7 = CountryTaxBenefitSystem()

    def f_ts(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        k = TypeSensitiveStr("b")
        b = r.get_branch(k)
        b.calculate("salary", period)
        object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
        del b
        gc.collect()
        return r.get_branch(k).calculate("salary", period).copy()

    t7.add_variable(_make_month_variable("f_ts", "FTSR", f_ts))
    s7 = Simulation(tax_benefit_system=t7, situation=SITUATION)
    s7.get_branch(TypeSensitiveStr("b")).set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s7.calculate("f_ts", p), exp5)

    t7b = CountryTaxBenefitSystem()

    def f_rep_np(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        object.__setattr__(r, "branches", weakref.WeakValueDictionary(r.branches))
        del r.branches["b"]
        b2 = r.get_branch(np.str_("b"))
        b2.set_input("salary", period, [5200, 2500])
        del b
        gc.collect()
        return r.get_branch(np.str_("b")).calculate("salary", period).copy()

    t7b.add_variable(_make_month_variable("f_rep_np", "FRNP", f_rep_np))
    s7b = Simulation(tax_benefit_system=t7b, situation=SITUATION)
    s7b.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s7b.calculate("f_rep_np", p), exp52)


def test_r37_forwarding_hash_locked_eq_str():
    """Verify forwarding __hash__ LockedEqStr does not reenter __eq__ during GC."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    eqlock = Lock()

    class ForwardingLockedEqStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            return str.__hash__(self)

        def __eq__(self, other: object) -> bool:
            if not eqlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return str.__eq__(self, other)
            finally:
                eqlock.release()

    t9 = CountryTaxBenefitSystem()
    st9 = {"calls": 0}
    rekey_call = 2

    def f_fwd_eq(person: Any, period: Any, _p: Any):
        st9["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st9["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif st9["calls"] == rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            del a.branches["b"]
            a.branches[ForwardingLockedEqStr("alias")] = b
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    t9.add_variable(_make_month_variable("f_fwd_eq", "FFE", f_fwd_eq))
    s9 = Simulation(tax_benefit_system=t9, situation=SITUATION)
    a9 = s9.get_branch("a")
    a9.set_input("salary", p, [5000, 2500])
    del a9
    with eqlock:
        np.testing.assert_array_equal(s9.calculate("f_fwd_eq", p), exp4)
    expected_calls = 3
    assert st9["calls"] == expected_calls


def test_r37_dictless_parent_getattr_no_reentrancy():
    """Verify dictless parents with guarded __getattr__ counters do not reenter."""
    p = _test_period()
    for attr in ("_input_epoch", "_inputs_set"):
        lk = Lock()

        def _make_ga(target: str, lock: Lock):
            def __getattr__(_self: Any, name: str) -> int:
                if name == target:
                    if not lock.acquire(blocking=False):
                        raise RuntimeError
                    try:
                        return 0
                    finally:
                        lock.release()
                raise AttributeError(name)

            return __getattr__

        cls10: Any = type(
            f"DictlessGA_{attr}",
            (),
            {
                "__slots__": (
                    "parent_branch",
                    "branches",
                    "_open_frames",
                    "_calculations_in_flight",
                ),
                "__getattr__": _make_ga(attr, lk),
            },
        )
        parent10 = cls10()
        parent10.parent_branch = None
        parent10.branches = {}
        parent10._open_frames = set()
        parent10._calculations_in_flight = 0
        ch10: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        ch10.parent_branch = parent10
        with lk:
            warmed = ch10.calculate("income_tax", p).copy()
            np.testing.assert_array_equal(ch10.calculate("income_tax", p), warmed)
