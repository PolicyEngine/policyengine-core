"""R28 regression tests for branch-clone zero retention, weak aliases, and GC safety."""

from __future__ import annotations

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
