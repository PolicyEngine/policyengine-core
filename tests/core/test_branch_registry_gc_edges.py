"""Edge-case regression tests for branch registry GC and weak-value swaps."""

from __future__ import annotations

import contextvars
import copy
import gc
from threading import Lock
from typing import Any
import weakref

import numpy as np

from policyengine_core.simulations import Simulation
from tests.core.test_temporary_branch import (
    SITUATION,
    CountryTaxBenefitSystem,
    _make_month_variable,
    _test_period,
)


def test_r20_weak_swap_gc_alias_and_parent_retention():
    """GC on swap, alias clone, and branches observed only as parents stay live."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()

    def f_gc(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        w = weakref.WeakValueDictionary(r.branches)
        del b
        old = gc.get_threshold()
        try:
            gc.set_threshold(gc.get_count()[0], 1000, 1000)
            r.branches = w
        finally:
            gc.set_threshold(*old)
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def f_par(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.branches["b"]
        c = b.get_branch("c")
        del b.branches["c"]
        c.parent_branch = r
        del b
        r.branches = weakref.WeakValueDictionary(r.branches)
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("f_gc", "GC", f_gc))
    t1.add_variable(_make_month_variable("f_par", "Par", f_par))
    s1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    al = s1.clone()
    al.set_input("salary", p, [5000, 2500])
    s1.branches["b"] = al
    del al
    np.testing.assert_array_equal(s1.calculate("f_gc", p), exp5)
    for preexist in (False, True):
        s2 = Simulation(tax_benefit_system=t1, situation=SITUATION)
        b2 = s2.get_branch("b")
        b2.set_input("salary", p, [5000, 2500])
        if preexist:
            b2.get_branch("c")
        del b2
        np.testing.assert_array_equal(s2.calculate("f_par", p), exp5)


def test_r20_worker_lookup_without_read_and_abandoned_retry():
    """Worker lookup-only does not pin weak branches; abandoned attempts release."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    t2 = CountryTaxBenefitSystem()
    hold: dict[str, Any] = {}
    att = {"n": 0}

    def w_lk(person: Any, period: Any, _p: Any):
        person.simulation.parent_branch.get_branch("b")
        return person("salary", period)

    def o_lk(person: Any, period: Any, _p: Any):
        r = person.simulation
        sib = r.get_branch("sib")
        contextvars.Context().run(lambda: sib.calculate("w_lk", period))
        hold.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def f_ret(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        att["n"] += 1
        if att["n"] == 1:
            r.get_branch("b").calculate("salary", period)
            r.branches = weakref.WeakValueDictionary(r.branches)
            r.drop_computed_arrays()
            return person("salary", period)
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("w_lk", "WL", w_lk))
    t2.add_variable(_make_month_variable("o_lk", "OL", o_lk))
    t2.add_variable(_make_month_variable("f_ret", "RT", f_ret))
    s3: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
    s3.branches = weakref.WeakValueDictionary()
    b3 = s3.get_branch("b")
    b3.set_input("salary", p, [5000, 2500])
    hold["b"] = b3
    del b3
    np.testing.assert_array_equal(s3.calculate("o_lk", p), exp4)
    s4 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    s4.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s4.calculate("f_ret", p), exp4)
    expected_attempts = 2
    assert att["n"] == expected_attempts


def test_r20_slotted_parent_and_locking_parent_property():
    """Slotted parent finalization and locking parent/grandparent getters."""
    p = _test_period()

    class SlottedParentSim(Simulation):
        __slots__ = ("parent_branch",)

    t1 = CountryTaxBenefitSystem()
    att = {"n": 0}

    def f_slot(person: Any, period: Any, _p: Any):
        att["n"] += 1
        b = person.simulation.get_branch("b")
        bef = b.calculate("salary", period).copy()
        dup = copy.copy(b)
        del dup
        gc.collect()
        b.set_input("salary", period, [5000, 2500])
        return b.calculate("salary", period).copy() + bef * 0

    t1.add_variable(_make_month_variable("f_slot", "SL", f_slot))
    s1 = SlottedParentSim(tax_benefit_system=t1, situation=SITUATION)
    np.testing.assert_array_equal(
        s1.calculate("f_slot", p), np.array([5000.0, 2500.0], np.float32)
    )
    expected_attempts = 2
    assert att["n"] == expected_attempts

    plock = Lock()

    def _get_lp(self: Any) -> Any:
        if not plock.acquire(blocking=False):
            raise RuntimeError
        try:
            return self.__dict__.get("_lp")
        finally:
            plock.release()

    lp_cls: Any = type(
        "LockParentSim",
        (Simulation,),
        {
            "parent_branch": property(
                _get_lp, lambda self, v: self.__dict__.__setitem__("_lp", v)
            )
        },
    )
    t2 = CountryTaxBenefitSystem()
    other: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)

    def f_lp(person: Any, period: Any, _p: Any):
        with plock:
            person.simulation.get_branch("b")
        person.simulation.get_branch("b")
        with plock:
            other.branches = weakref.WeakValueDictionary(other.branches)
        return person("salary", period)

    t2.add_variable(_make_month_variable("f_lp", "LP", f_lp))
    s2: Any = lp_cls(tax_benefit_system=t2, situation=SITUATION)
    s2.get_branch("b")
    s2.calculate("f_lp", p)
    gp = lp_cls(tax_benefit_system=t2, situation=SITUATION)
    fp = Simulation(tax_benefit_system=t2, situation=SITUATION)
    fp.parent_branch = gp
    ch = s2.get_branch("ch")
    with plock:
        ch.parent_branch = fp
