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
        np.testing.assert_array_equal(other.calculate("f_foreign_fast", p), warmed)
        other.calculate("f_del_put", p)
