"""R39 regression tests for pre-GC weak-registry traversal and nested clone release."""

from __future__ import annotations

import collections
import contextvars
import copy
import gc
import types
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


def test_r39_pre_gc_before_reparent_releases_ancestor():
    """Verify GC before reparenting does not permanently pin dropped ancestors."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    saved: dict[str, Any] = {}

    def o_drop_gc(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        c = saved["c"]
        c.drop_computed_arrays()
        gc.collect()
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_wrep_gc(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        c = saved["c"]
        contextvars.Context().run(lambda: c.calculate("salary", period))
        gc.collect()
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_drop_gc", "ODG", o_drop_gc))
    t1.add_variable(_make_month_variable("o_wrep_gc", "OWG", o_wrep_gc))
    for vn in ("o_drop_gc", "o_wrep_gc"):
        s: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
        s.branches = weakref.WeakValueDictionary()
        b = s.get_branch("b")
        b.set_input("salary", p, [5000, 2500])
        saved["c"] = b.get_branch("c")
        del b
        np.testing.assert_array_equal(s.calculate(vn, p), exp4)


def test_r39_shallow_copy_weak_alias_and_dead_proxy_cleanup():
    """Verify shallow-copied weak aliases survive and dead proxies do not block exit."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    t2 = CountryTaxBenefitSystem()
    other2: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
    other2.branches = weakref.WeakValueDictionary()

    def f_sh(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        dup = r.get_branch("b")
        dup.calculate("salary", period)
        other2.branches["alias"] = dup
        del r.branches["b"], dup
        return other2.get_branch("alias").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_sh", "FSH", f_sh))
    s2: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
    b2 = s2.get_branch("b")
    b2.set_input("salary", p, [5000, 2500])
    b2.calculate("salary", p)
    s2.branches["b"] = copy.copy(b2)
    del b2
    np.testing.assert_array_equal(s2.calculate("f_sh", p), exp5)

    dead: Any = weakref.WeakValueDictionary()
    other6: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
    ud6: Any = collections.UserDict()
    ud6.cache = weakref.proxy(dead)
    other6.branches = ud6
    del dead
    gc.collect()
    s6 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    with s6.temporary_branch("tmp") as tb6:
        tb6.calculate("salary", p)
    assert "tmp" not in s6.branches


def test_r39_property_raw_and_proxy_foreign_weak_registries():
    """Verify property, raw-setattr, weakref.proxy, and MappingProxyType registries."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    prop_sim: Any = type(
        "PropSim",
        (Simulation,),
        {
            "branches": property(
                lambda self: self._branches,
                lambda self, val: setattr(self, "_branches", val),
            )
        },
    )

    def _make_owner(kind: str, tbs: Any, bk: Any) -> Any:
        if kind == "prop":
            owner: Any = prop_sim(tax_benefit_system=tbs, situation=SITUATION)
            owner.branches = bk
            return owner
        owner = Simulation(tax_benefit_system=tbs, situation=SITUATION)
        if kind == "raw":
            object.__setattr__(owner, "branches", bk)
        elif kind == "proxy":
            owner.branches = weakref.proxy(bk)
        else:
            mp: Any = types.MappingProxyType(bk)
            owner.branches = collections.ChainMap({}, mp)
        return owner

    for kind in ("prop", "raw", "proxy", "mproxy"):
        t3 = CountryTaxBenefitSystem()
        bk: Any = weakref.WeakValueDictionary()
        o3 = _make_owner(kind, t3, bk)

        def f_k(person: Any, period: Any, _p: Any, o: Any = o3, bag: Any = bk):
            with person.simulation.temporary_branch("tmp") as par:
                ch = par.get_branch("child")
                ch.set_input("salary", period, [5200, 2500])
                ch.calculate("salary", period)
                bag["alias"] = ch
            del par, ch
            gc.collect()
            return o.branches["alias"].calculate("salary", period).copy()

        t3.add_variable(_make_month_variable("f_k", "FK", f_k))
        s3 = Simulation(tax_benefit_system=t3, situation=SITUATION)
        np.testing.assert_array_equal(s3.calculate("f_k", p), exp52)


def test_r39_guarded_chainmap_no_getattribute_reentrancy():
    """Verify pre-GC traversal does not reenter guarded ChainMap __getattribute__."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    hlock = Lock()

    class GuardedCM(collections.ChainMap):
        def __getattribute__(self, name: str) -> Any:
            if not hlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return super().__getattribute__(name)
            finally:
                hlock.release()

    t5 = CountryTaxBenefitSystem()

    def f_gcm(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        wvd = weakref.WeakValueDictionary(r.branches)
        object.__setattr__(r, "branches", GuardedCM(wvd))
        del b
        with hlock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t5.add_variable(_make_month_variable("f_gcm", "FGCM", f_gcm))
    s5 = Simulation(tax_benefit_system=t5, situation=SITUATION)
    s5.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s5.calculate("f_gcm", p), exp5)


def test_r39_locked_hash_forwarding_eq_no_rehash():
    """Verify LockedHashStr with forwarding __eq__ is not rehashed at GC."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    hl = Lock()

    class FwdEqLockedHash(str):
        __slots__ = ()

        def __hash__(self) -> int:
            if not hl.acquire(blocking=False):
                raise RuntimeError
            try:
                return str.__hash__(self)
            finally:
                hl.release()

        def __eq__(self, other: object) -> bool:
            return str.__eq__(self, other)

    t7 = CountryTaxBenefitSystem()
    st7 = {"calls": 0}
    rekey_call = 2

    def f_lhe(person: Any, period: Any, _p: Any):
        st7["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st7["calls"] == 1:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        elif st7["calls"] == rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            del a.branches["b"]
            a.branches[FwdEqLockedHash("alias")] = b
            del person.simulation.branches["a"]
            del a, b
            hl.acquire()
            gc.collect()
        return sal

    t7.add_variable(_make_month_variable("f_lhe", "FLHE", f_lhe))
    s7 = Simulation(tax_benefit_system=t7, situation=SITUATION)
    a7 = s7.get_branch("a")
    a7.set_input("salary", p, [5000, 2500])
    del a7
    try:
        np.testing.assert_array_equal(s7.calculate("f_lhe", p), exp4)
    finally:
        if hl.locked():
            hl.release()
    expected_calls = 3
    assert st7["calls"] == expected_calls


def test_r39_nested_child_derivative_clone_and_aux_userdict_zero_retention():
    """Verify nested child derivative/clone and auxiliary UserDict cache retain zero."""
    p = _test_period()

    for mode in ("derivative", "clone"):
        t8 = CountryTaxBenefitSystem()
        refs8: list[weakref.ref] = []

        def f_nd(person: Any, period: Any, _p: Any, md: str = mode, rs: list = refs8):
            r: Any = person.simulation
            for i in range(4):
                with r.temporary_branch(f"t{i}") as tb:
                    ch = tb.get_branch("child")
                    ch.set_input("salary", period, [5000 + i * 100, 2500])
                    ch.calculate("salary", period)
                    if md == "derivative":
                        ch.derivative("income_tax", "salary", period)
                    else:
                        ch.clone().calculate("income_tax", period)
                    rs.extend((weakref.ref(tb), weakref.ref(ch)))
                    del ch
                del tb
                gc.collect()
            return r.calculate("salary", period).copy()

        t8.add_variable(_make_month_variable("f_nd", "FND", f_nd))
        Simulation(tax_benefit_system=t8, situation=SITUATION).calculate("f_nd", p)
        assert sum(ref() is not None for ref in refs8) == 0

    t9 = CountryTaxBenefitSystem()
    cache9: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
    other9: Any = Simulation(tax_benefit_system=t9, situation=SITUATION)
    ud9: Any = collections.UserDict()
    ud9.history = cache9
    other9.branches = ud9
    refs9: list[weakref.ref] = []

    def f_aux(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(3):
            with r.temporary_branch(f"t{i}") as tb:
                cache9[f"t{i}"] = tb
                tb.calculate("salary", period)
                refs9.append(weakref.ref(tb))
            del tb
            gc.collect()
        return r.calculate("salary", period).copy()

    t9.add_variable(_make_month_variable("f_aux", "FAUX", f_aux))
    Simulation(tax_benefit_system=t9, situation=SITUATION).calculate("f_aux", p)
    assert sum(ref() is not None for ref in refs9) == 0
