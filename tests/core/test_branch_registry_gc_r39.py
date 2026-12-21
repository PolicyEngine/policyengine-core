"""R39 regression tests for pre-GC weak-registry traversal and nested clone release."""

from __future__ import annotations

import abc
import collections
import contextvars
import copy
import gc
import sys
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


def test_r42_cached_reads_zero_heap_scans():
    """Verify ordinary cached branch reads trigger zero gc.get_referrers calls."""
    p = _test_period()
    t1 = CountryTaxBenefitSystem()
    orig_ref = gc.get_referrers
    calls = {"n": 0}

    def counted_ref(*args: object, **kwargs: object) -> list[Any]:
        calls["n"] += 1
        return orig_ref(*args, **kwargs)

    def f_fast(person: Any, period: Any, _p: Any):
        b = person.simulation.get_branch("b")
        out = b.calculate("salary", period)
        for _ in range(50):
            out = b.calculate("salary", period)
        return out.copy()

    t1.add_variable(_make_month_variable("f_fast", "FFAST", f_fast))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    gc.get_referrers = counted_ref
    try:
        s1.calculate("f_fast", p)
    finally:
        gc.get_referrers = orig_ref
    assert calls["n"] == 0


def _make_r42_prop_ud(backing: Any) -> Any:
    cls: Any = type(
        "_R42PropUD",
        (collections.UserDict,),
        {
            "__init__": lambda self, d: setattr(self, "_data", d),
            "data": property(lambda self: self._data),
        },
    )
    return cls(backing)


def _configure_r42_owner(ok: Any, kind: str, wvd: Any) -> None:
    if kind == "cache_proxy":
        ok.cache = wvd
        ok.branches = weakref.proxy(ok.cache)
    elif kind == "cache_cm":
        ok.cache = wvd
        ok.branches = collections.ChainMap(ok.cache)
    elif kind == "many_attrs":
        for i in range(65):
            setattr(ok, f"extra_{i}", i)
        ok.branches = wvd
    elif kind == "many_maps":
        ok.branches = collections.ChainMap(*({} for _ in range(16)), wvd)
    else:
        ok.branches = _make_r42_prop_ud(wvd)


def test_r42_shared_cache_large_and_property_userdict_registries():
    """Verify shared cache proxy/ChainMap, 65-attr sim, 17-map ChainMap, and PropUD."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for kind in ("cache_proxy", "cache_cm", "many_attrs", "many_maps", "prop_ud"):
        tk = CountryTaxBenefitSystem()
        ok: Any = Simulation(tax_benefit_system=tk, situation=SITUATION)
        wvd: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
        _configure_r42_owner(ok, kind, wvd)

        def fk(person: Any, period: Any, _p: Any, o: Any = ok, bag: Any = wvd):
            with person.simulation.temporary_branch("tmp") as par:
                b = par.get_branch("child")
                b.set_input("salary", period, [5200, 2500])
                b.calculate("salary", period)
                bag["alias"] = b
            del par, b
            gc.collect()
            return o.get_branch("alias").calculate("salary", period).copy()

        tk.add_variable(_make_month_variable("fk", "FK2", fk))
        np.testing.assert_array_equal(
            Simulation(tax_benefit_system=tk, situation=SITUATION).calculate("fk", p),
            exp52,
        )


def test_r42_frozen_registry_and_proxy_value_in_plain_dict():
    """Verify gc.freeze() weak registries and weakref.proxy values in plain dict."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    tf = CountryTaxBenefitSystem()
    of: Any = Simulation(tax_benefit_system=tf, situation=SITUATION)
    of.branches = weakref.WeakValueDictionary()
    gc.freeze()
    try:

        def f_frz(person: Any, period: Any, _p: Any):
            r: Any = person.simulation
            b = r.get_branch("b")
            b.set_input("salary", period, [5200, 2500])
            b.calculate("salary", period)
            of.branches["alias"] = b
            del r.branches["b"], b
            gc.collect()
            return of.get_branch("alias").calculate("salary", period).copy()

        tf.add_variable(_make_month_variable("f_frz", "FFRZ", f_frz))
        np.testing.assert_array_equal(
            Simulation(tax_benefit_system=tf, situation=SITUATION).calculate(
                "f_frz", p
            ),
            exp52,
        )
    finally:
        gc.unfreeze()

    tp = CountryTaxBenefitSystem()
    op: Any = Simulation(tax_benefit_system=tp, situation=SITUATION)

    def f_pval(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.set_input("salary", period, [5200, 2500])
        b.calculate("salary", period)
        op.branches["alias"] = weakref.proxy(b)
        del r.branches["b"], b
        gc.collect()
        return op.branches["alias"].calculate("salary", period).copy()

    tp.add_variable(_make_month_variable("f_pval", "FPVAL", f_pval))
    np.testing.assert_array_equal(
        Simulation(tax_benefit_system=tp, situation=SITUATION).calculate("f_pval", p),
        exp52,
    )


def test_r42_shallow_clone_late_weak_alias():
    """Verify ShallowCloneSim retains late weak aliases before refcount death."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    class ShallowCloneSim(Simulation):
        def clone(self, *args: Any, **kwargs: Any) -> Simulation:
            cloned = copy.copy(self)
            cloned.branches = {}
            return cloned

    t6 = CountryTaxBenefitSystem()
    o6: Any = Simulation(tax_benefit_system=t6, situation=SITUATION)
    o6.branches = weakref.WeakValueDictionary()

    def f6(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        o6.branches["alias"] = b
        del r.branches["b"], b
        return o6.get_branch("alias").calculate("salary", period).copy()

    t6.add_variable(_make_month_variable("f6", "F6S", f6))
    s6 = ShallowCloneSim(tax_benefit_system=t6, situation=SITUATION)
    s6.set_input("salary", p, [5200, 2500])
    s6.calculate("salary", p)
    np.testing.assert_array_equal(s6.calculate("f6", p), exp52)


def test_r42_locked_valueerror_eq_no_reentry():
    """Verify finalizer avoids locked __eq__ reentry for non-RuntimeError guards."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    rekey_call = 2
    eqlock = Lock()

    class LockedEqValStr(str):
        __slots__ = ()
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            if not eqlock.acquire(blocking=False):
                raise ValueError
            try:
                return str.__eq__(self, other)
            finally:
                eqlock.release()

    t7 = CountryTaxBenefitSystem()
    st7 = {"calls": 0}

    def f7(person: Any, period: Any, _p: Any):
        st7["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st7["calls"] <= rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        if st7["calls"] == rekey_call:
            del a.branches["b"]
            a.branches[LockedEqValStr("b")] = b
            del person.simulation.branches["a"], a, b
            with eqlock:
                gc.collect()
        return sal

    t7.add_variable(_make_month_variable("f7", "F7V", f7))
    s7 = Simulation(tax_benefit_system=t7, situation=SITUATION)
    s7.get_branch("a").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s7.calculate("f7", p), exp5)


def test_r42_numpy_str_locked_hash_no_rehash():
    """Verify np.str_ branch names avoid rehashing locked alias keys."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    rekey_call = 2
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

    t8 = CountryTaxBenefitSystem()
    st8 = {"calls": 0}

    def f8(person: Any, period: Any, _p: Any):
        st8["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch(np.str_("b"))
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st8["calls"] <= rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        if st8["calls"] == rekey_call:
            del a.branches[np.str_("b")]
            a.branches[FwdEqLockedHash("alias")] = b
            del person.simulation.branches["a"], a, b
            hl.acquire()
            gc.collect()
        return sal

    t8.add_variable(_make_month_variable("f8", "F8NP", f8))
    s8 = Simulation(tax_benefit_system=t8, situation=SITUATION)
    s8.get_branch("a").set_input("salary", p, [5000, 2500])
    try:
        np.testing.assert_array_equal(s8.calculate("f8", p), exp4)
    finally:
        if hl.locked():
            hl.release()
    expected_calls = 3
    assert st8["calls"] == expected_calls


def test_r42_guarded_metaclass_and_unhashable_observer():
    """Verify metaclass __getattribute__ and unhashable slotted observers work."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    mlock = Lock()

    class GuardedCMMeta(abc.ABCMeta):
        def __getattribute__(cls, name: str) -> Any:
            if not mlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return super().__getattribute__(name)
            finally:
                mlock.release()

    class GuardedMetaCM(collections.ChainMap, metaclass=GuardedCMMeta):
        pass

    t9 = CountryTaxBenefitSystem()

    def f9(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        wvd = weakref.WeakValueDictionary(r.branches)
        object.__setattr__(r, "branches", GuardedMetaCM(wvd))
        del b
        with mlock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t9.add_variable(_make_month_variable("f9", "F9M", f9))
    s9 = Simulation(tax_benefit_system=t9, situation=SITUATION)
    s9.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s9.calculate("f9", p), exp5)

    unhashable_meta: Any = type("UnhashableMeta", (type,), {"__hash__": None})
    slotted_obs: Any = unhashable_meta(
        "SlottedObs",
        (),
        {
            "__slots__": ("ref",),
            "__init__": lambda self, r: setattr(self, "ref", r),
        },
    )

    s10 = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    obs_holder: list[Any] = []
    with s10.temporary_branch("tmp") as tb10:
        obs_holder.append(slotted_obs(weakref.ref(tb10)))
        tb10.calculate("salary", p)
    assert "tmp" not in s10.branches


def test_r42_separate_clone_subtrees_and_readonly_zero_retention():
    """Verify separate-clone temp subtrees and read-only clone release all branches."""
    p = _test_period()
    for mode in ("derivative", "clone"):
        t1 = CountryTaxBenefitSystem()
        refs: list[weakref.ref[Any]] = []

        def f1(person: Any, period: Any, _p: Any, md: str = mode, rs: list = refs):
            r: Any = person.simulation.clone()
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
            return person("salary", period)

        t1.add_variable(_make_month_variable("f1", "F1C", f1))
        Simulation(tax_benefit_system=t1, situation=SITUATION).calculate("f1", p)
        assert sum(ref() is not None for ref in refs) == 0

    t2 = CountryTaxBenefitSystem()
    refs2: list[weakref.ref[Any]] = []

    def f2(person: Any, period: Any, _p: Any):
        owner = person.simulation.clone()
        owner.make_read_only()
        for i in range(16):
            with owner.temporary_branch(f"t{i}") as tb:
                tb.calculate("salary", period)
                refs2.append(weakref.ref(tb))
            del tb
        gc.collect()
        return person("salary", period)

    t2.add_variable(_make_month_variable("f2", "F2RO", f2))
    Simulation(tax_benefit_system=t2, situation=SITUATION).calculate("f2", p)
    assert sum(ref() is not None for ref in refs2) == 0


def test_r42_ordered_dict_and_prop_sim_aux_caches_zero_retention():
    """Verify OrderedDict and property-backed sim auxiliary weak caches retain zero."""
    p = _test_period()
    prop_sim: Any = type(
        "PropSimAux",
        (Simulation,),
        {
            "branches": property(
                lambda self: self._branches,
                lambda self, val: setattr(self, "_branches", val),
            )
        },
    )
    for kind in ("od", "prop"):
        t3 = CountryTaxBenefitSystem()
        cache: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
        if kind == "od":
            other: Any = Simulation(tax_benefit_system=t3, situation=SITUATION)
            od: Any = collections.OrderedDict()
            od.history = cache
            other.branches = od
        else:
            other = prop_sim(tax_benefit_system=t3, situation=SITUATION)
            other.branches = {}
            other.history = cache
        refs3: list[weakref.ref[Any]] = []

        def f3(person: Any, period: Any, _p: Any, c: Any = cache, rs: list = refs3):
            r: Any = person.simulation
            for i in range(3):
                with r.temporary_branch(f"t{i}") as tb:
                    c[f"t{i}"] = tb
                    tb.calculate("salary", period)
                    rs.append(weakref.ref(tb))
                del tb
                gc.collect()
            return r.calculate("salary", period).copy()

        t3.add_variable(_make_month_variable("f3", "F3AUX", f3))
        Simulation(tax_benefit_system=t3, situation=SITUATION).calculate("f3", p)
        assert sum(ref() is not None for ref in refs3) == 0


def test_r45_unrelated_proxy_value_zero_scans_and_frozen_temp_release():
    """Verify unrelated dict-value weak proxies cause zero heap scans or temp pins."""
    p = _test_period()
    s_other = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_b = s_other.get_branch("other")
    s_other.branches["alias"] = weakref.proxy(other_b)

    s1 = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    b1 = s1.get_branch("b")
    observer = weakref.ref(b1)
    b1.calculate("salary", p)
    scans = 0
    orig_ref = gc.get_referrers

    def _counting_referrers(*args: Any, **kwargs: Any) -> list[Any]:
        nonlocal scans
        scans += 1
        return orig_ref(*args, **kwargs)

    gc.get_referrers = _counting_referrers
    try:
        for _ in range(25):
            b1.calculate("salary", p)
    finally:
        gc.get_referrers = orig_ref
    assert scans == 0
    assert observer() is b1

    gc.collect()
    gc.freeze()
    try:
        tf = CountryTaxBenefitSystem()
        refs: list[weakref.ref[Any]] = []

        def f_frz(person: Any, period: Any, _p: Any):
            r: Any = person.simulation
            for i in range(3):
                with r.temporary_branch(f"t{i}") as tb:
                    tb.calculate("salary", period)
                    refs.append(weakref.ref(tb))
                del tb
                gc.collect()
            return r.calculate("salary", period).copy()

        tf.add_variable(_make_month_variable("f_frz_p", "FFRZP", f_frz))
        Simulation(tax_benefit_system=tf, situation=SITUATION).calculate("f_frz_p", p)
        assert sum(ref() is not None for ref in refs) == 0
    finally:
        gc.unfreeze()


def test_r45_fast_cache_hit_avoids_exotic_classification():
    """Verify standard branch cache hits skip exotic registry classification."""
    from policyengine_core.simulations import simulation as sim_mod

    p = _test_period()
    s = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    b = s.get_branch("b")
    b.calculate("income_tax", p)
    calls = {"exotic": 0, "attr": 0}
    orig_exotic = sim_mod._is_exotic_branch
    orig_attr = sim_mod._static_class_attr

    def _count_exotic(*args: Any, **kwargs: Any) -> bool:
        calls["exotic"] += 1
        return orig_exotic(*args, **kwargs)

    def _count_attr(*args: Any, **kwargs: Any) -> Any:
        calls["attr"] += 1
        return orig_attr(*args, **kwargs)

    sim_mod._is_exotic_branch = _count_exotic
    sim_mod._static_class_attr = _count_attr
    try:
        for _ in range(50):
            b.calculate("income_tax", p)
    finally:
        sim_mod._is_exotic_branch = orig_exotic
        sim_mod._static_class_attr = orig_attr
    assert calls["exotic"] == 0
    assert calls["attr"] == 0


def test_r45_same_text_numpy_locked_hash_and_ci_locked_eq():
    """Verify same-text locked-hash np.str_ and case-insensitive locked-eq aliases."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    rekey_call = 2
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

    t1 = CountryTaxBenefitSystem()
    st1 = {"calls": 0}

    def f1(person: Any, period: Any, _p: Any):
        st1["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch(np.str_("b"))
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st1["calls"] <= rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        if st1["calls"] == rekey_call:
            del a.branches[np.str_("b")]
            a.branches[FwdEqLockedHash("b")] = b
            del person.simulation.branches["a"], a, b
            hl.acquire()
            gc.collect()
        return sal

    t1.add_variable(_make_month_variable("f1_r45", "F1R45", f1))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("a").set_input("salary", p, [5000, 2500])
    try:
        np.testing.assert_array_equal(s1.calculate("f1_r45", p), exp5)
        assert st1["calls"] == rekey_call
    finally:
        if hl.locked():
            hl.release()


def test_r45_case_insensitive_locked_eq():
    """Verify case-insensitive locked __eq__ avoids reentry during finalization."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    rekey_call = 2
    elock = Lock()

    class LockedEqCIStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            return hash(self.lower())

        def __eq__(self, other: object) -> bool:
            if not elock.acquire(blocking=False):
                raise ValueError
            try:
                return isinstance(other, str) and self.lower() == other.lower()
            finally:
                elock.release()

    t2 = CountryTaxBenefitSystem()
    st2 = {"calls": 0}
    unraisables: list[Any] = []
    orig_hook = sys.unraisablehook

    def f2(person: Any, period: Any, _p: Any):
        st2["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch("b")
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st2["calls"] <= rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        if st2["calls"] == rekey_call:
            del a.branches["b"]
            a.branches[LockedEqCIStr("B")] = b
            del person.simulation.branches["a"], a, b
            with elock:
                gc.collect()
        return sal

    t2.add_variable(_make_month_variable("f2_r45", "F2R45", f2))
    s2 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    s2.get_branch("a").set_input("salary", p, [5000, 2500])
    sys.unraisablehook = lambda args: unraisables.append(args.exc_value)
    try:
        np.testing.assert_array_equal(s2.calculate("f2_r45", p), exp5)
        assert st2["calls"] == rekey_call
    finally:
        sys.unraisablehook = orig_hook
    assert not unraisables


def test_r45_guarded_meta_eq():
    """Verify registry scanning avoids guarded metaclass __eq__."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    unraisables: list[Any] = []
    orig_hook = sys.unraisablehook
    mlock = Lock()

    class GuardedEqMeta(abc.ABCMeta):
        __hash__ = type.__hash__

        def __eq__(cls, other: object) -> bool:
            if not mlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return cls is other
            finally:
                mlock.release()

    class GuardedEqCM(collections.ChainMap, metaclass=GuardedEqMeta):
        pass

    t3 = CountryTaxBenefitSystem()

    def f3(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        wvd = weakref.WeakValueDictionary(r.branches)
        object.__setattr__(r, "branches", GuardedEqCM(wvd))
        del b
        with mlock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t3.add_variable(_make_month_variable("f3_r45", "F3R45", f3))
    s3 = Simulation(tax_benefit_system=t3, situation=SITUATION)
    s3.get_branch("b").set_input("salary", p, [5000, 2500])
    sys.unraisablehook = lambda args: unraisables.append(args.exc_value)
    try:
        np.testing.assert_array_equal(s3.calculate("f3_r45", p), exp5)
    finally:
        sys.unraisablehook = orig_hook
    assert not unraisables


def test_r45_preexisting_shallow_branch_and_second_weak_alias():
    """Verify pre-created shallow branch survives lookup-only and second weak alias."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    class ShallowCloneSim(Simulation):
        def clone(self, *args: Any, **kwargs: Any) -> Simulation:
            cloned = copy.copy(self)
            cloned.branches = {}
            return cloned

    t6 = CountryTaxBenefitSystem()
    o6: Any = Simulation(tax_benefit_system=t6, situation=SITUATION)
    o6.branches = weakref.WeakValueDictionary()

    def f6(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        o6.branches["alias"] = b
        del r.branches["b"], b
        rescued = o6.get_branch("alias")
        res = rescued.calculate("salary", period).copy()
        r.branches["b"] = rescued
        del o6.branches["alias"]
        return res

    t6.add_variable(_make_month_variable("f6a_r45", "F6AR45", f6))
    t6.add_variable(_make_month_variable("f6b_r45", "F6BR45", f6))
    s6 = ShallowCloneSim(tax_benefit_system=t6, situation=SITUATION)
    s6.set_input("salary", p, [5200, 2500])
    s6.calculate("salary", p)
    s6.get_branch("b")
    np.testing.assert_array_equal(s6.calculate("f6a_r45", p), exp52)
    np.testing.assert_array_equal(s6.calculate("f6b_r45", p), exp52)


def test_r45_deep_proxy_chainmap_sequences_class_ud_and_getattr_prop():
    """Verify deep ChainMap proxy, sequence maps, class UserDict, and getattr prop."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    class MyMapsList(list):
        pass

    for variant in ("cm5_proxy", "deque_maps", "list_sub_maps", "cls_ud"):
        t = CountryTaxBenefitSystem()

        def fn(person: Any, period: Any, _p: Any, v: str = variant, tbs: Any = t):
            r: Any = person.simulation
            b = r.get_branch("b")
            b.calculate("salary", period)
            wvd: Any = weakref.WeakValueDictionary({"b": b})
            other: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
            if v == "cm5_proxy":
                cm: Any = wvd
                for _ in range(5):
                    cm = collections.ChainMap(cm)
                other.branches = weakref.proxy(cm)
            elif v == "deque_maps":
                cm = collections.ChainMap(wvd)
                cm.maps = collections.deque(cm.maps)
                other.branches = cm
            elif v == "list_sub_maps":
                cm = collections.ChainMap(wvd)
                cm.maps = MyMapsList(cm.maps)
                other.branches = cm
            else:
                ud_cls: Any = type(
                    "ClsBackedUD",
                    (collections.UserDict,),
                    {
                        "_data": wvd,
                        "__init__": lambda self: None,
                        "data": property(lambda self: self._data),
                    },
                )
                other.branches = ud_cls()
            del r.branches["b"], b
            gc.collect()
            return other.get_branch("b").calculate("salary", period).copy()

        t.add_variable(_make_month_variable("fn_r45", "FNR45", fn))
        s = Simulation(tax_benefit_system=t, situation=SITUATION)
        s.get_branch("b").set_input("salary", p, [5200, 2500])
        np.testing.assert_array_equal(s.calculate("fn_r45", p), exp52)

    prop_dyn: Any = type(
        "PropDynSim",
        (Simulation,),
        {
            "branches": property(
                lambda self: getattr(self, "_branches", None),
                lambda self, val: setattr(self, "_branches", val),
            )
        },
    )
    td = CountryTaxBenefitSystem()
    cache: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
    other_d: Any = prop_dyn(tax_benefit_system=td, situation=SITUATION)
    other_d.branches = {}
    other_d.history = cache
    refs_d: list[weakref.ref[Any]] = []

    def fd(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(3):
            with r.temporary_branch(f"t{i}") as tb:
                cache[f"t{i}"] = tb
                tb.calculate("salary", period)
                refs_d.append(weakref.ref(tb))
            del tb
            gc.collect()
        return r.calculate("salary", period).copy()

    td.add_variable(_make_month_variable("fd_r45", "FDR45", fd))
    Simulation(tax_benefit_system=td, situation=SITUATION).calculate("fd_r45", p)
    assert sum(ref() is not None for ref in refs_d) == 0


def test_r47_unrelated_proxied_wvd_bounded_and_active_frame_fast_cache():
    """Verify unrelated proxied WVD stays bounded and cache hits skip attr scans."""
    from policyengine_core.simulations import simulation as sim_mod

    p = _test_period()
    other = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    wvd_unrel: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
    other.branches = weakref.proxy(wvd_unrel)

    t1 = CountryTaxBenefitSystem()
    scans = {"n": 0}
    max_scans = 10

    def f1(person: Any, period: Any, _p: Any):
        b = person.simulation.get_branch("b")
        obs = weakref.ref(b)
        b.calculate("income_tax", period)
        orig = gc.get_referrers

        def _count(*args: Any, **kwargs: Any) -> list[Any]:
            scans["n"] += 1
            return orig(*args, **kwargs)

        gc.get_referrers = _count
        try:
            res = b.calculate("income_tax", period).copy()
        finally:
            gc.get_referrers = orig
        assert obs() is b
        return res

    t1.add_variable(_make_month_variable("f1_r47", "F1R47", f1))
    Simulation(tax_benefit_system=t1, situation=SITUATION).calculate("f1_r47", p)
    assert scans["n"] <= max_scans

    t2 = CountryTaxBenefitSystem()
    counts = {"exotic": 0, "attr": 0}

    def f2(person: Any, period: Any, _p: Any):
        b = person.simulation.get_branch("b")
        b.calculate("income_tax", period)
        orig_ex = sim_mod._is_exotic_branch
        orig_attr = sim_mod._static_class_attr

        def _cex(*args: Any, **kwargs: Any) -> bool:
            counts["exotic"] += 1
            return orig_ex(*args, **kwargs)

        def _cattr(*args: Any, **kwargs: Any) -> Any:
            counts["attr"] += 1
            return orig_attr(*args, **kwargs)

        sim_mod._is_exotic_branch = _cex
        sim_mod._static_class_attr = _cattr
        try:
            for _ in range(50):
                b.calculate("income_tax", period)
        finally:
            sim_mod._is_exotic_branch = orig_ex
            sim_mod._static_class_attr = orig_attr
        return b.calculate("income_tax", period).copy()

    t2.add_variable(_make_month_variable("f2_r47", "F2R47", f2))
    Simulation(tax_benefit_system=t2, situation=SITUATION).calculate("f2_r47", p)
    assert counts["exotic"] == 0
    assert counts["attr"] == 0


def test_r47_locked_hash_zero_calls():
    """Verify same-text np.str_ locked-hash aliases invoke zero locked hashes."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    rekey_call = 2
    hl = Lock()
    locked_hash_calls = {"n": 0}

    class FwdEqTimeoutHash(str):
        __slots__ = ()

        def __hash__(self) -> int:
            if not hl.acquire(blocking=False):
                locked_hash_calls["n"] += 1
                raise TimeoutError
            try:
                return str.__hash__(self)
            finally:
                hl.release()

        def __eq__(self, other: object) -> bool:
            return str.__eq__(self, other)

    t1 = CountryTaxBenefitSystem()
    st1 = {"calls": 0}

    def f1(person: Any, period: Any, _p: Any):
        st1["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch(np.str_("b"))
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        if st1["calls"] <= rekey_call:
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
        if st1["calls"] == rekey_call:
            del a.branches[np.str_("b")]
            a.branches[FwdEqTimeoutHash("b")] = b
            del person.simulation.branches["a"], a, b
            hl.acquire()
            gc.collect()
        return sal

    t1.add_variable(_make_month_variable("f_lh_r47", "FLHR47", f1))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("a").set_input("salary", p, [5000, 2500])
    try:
        np.testing.assert_array_equal(s1.calculate("f_lh_r47", p), exp5)
        assert locked_hash_calls["n"] == 0
    finally:
        if hl.locked():
            hl.release()


def test_r47_foreign_locking_dict_cache_hit():
    """Verify foreign LockingDictSim cache hits do not touch guarded __dict__."""
    p = _test_period()
    dlock = Lock()
    sim_dict_desc: Any = Simulation.__dict__["__dict__"]

    def _dict_getter(self: Any) -> dict[str, Any]:
        if not dlock.acquire(blocking=False):
            raise RuntimeError
        try:
            return sim_dict_desc.__get__(self, Simulation)
        finally:
            dlock.release()

    locking_sim: Any = type(
        "LockingDictSimR47", (Simulation,), {"__dict__": property(_dict_getter)}
    )
    t2 = CountryTaxBenefitSystem()

    def f2(person: Any, period: Any, _p: Any):
        b = person.simulation.get_branch("b")
        b.calculate("income_tax", period)
        with dlock:
            return b.calculate("income_tax", period).copy()

    t2.add_variable(_make_month_variable("f_ld_r47", "FLDR47", f2))
    res2 = locking_sim(tax_benefit_system=t2, situation=SITUATION).calculate(
        "f_ld_r47", p
    )
    np.testing.assert_array_equal(res2, np.array([600.0, 375.0], np.float32))


def test_r47_ud_getters_dict_proxy_guarded_descriptors_and_dict_get_prop():
    """Verify UserDict getters, dict proxies, descriptors, and __dict__.get."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for variant in ("cls_attr", "default_arg", "cfg_proxy"):
        t = CountryTaxBenefitSystem()

        def fn(person: Any, period: Any, _p: Any, v: str = variant, tbs: Any = t):
            r: Any = person.simulation
            b = r.get_branch("b")
            b.calculate("salary", period)
            wvd: Any = weakref.WeakValueDictionary({"b": b})
            other: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
            if v == "cls_attr":
                ud_cls: Any = type(
                    "ClsAttrUD",
                    (collections.UserDict,),
                    {
                        "_data": wvd,
                        "__init__": lambda self: None,
                        "data": property(lambda self: self.__class__._data),
                    },
                )
                other.branches = ud_cls()
            elif v == "default_arg":
                ud_cls = type(
                    "DefArgUD",
                    (collections.UserDict,),
                    {
                        "__init__": lambda self: None,
                        "data": property(lambda self, data=wvd: data),
                    },
                )
                other.branches = ud_cls()
            else:
                ud_cls = type(
                    "CfgPrxUD",
                    (collections.UserDict,),
                    {
                        "__init__": lambda self, cfg: object.__setattr__(
                            self, "_config", cfg
                        ),
                        "data": property(lambda self: self._config["data"]),
                    },
                )
                other.branches = ud_cls({"data": weakref.proxy(wvd)})
            del r.branches["b"], b
            gc.collect()
            return other.get_branch("b").calculate("salary", period).copy()

        t.add_variable(_make_month_variable("fn_r47", "FNR47", fn))
        s = Simulation(tax_benefit_system=t, situation=SITUATION)
        s.get_branch("b").set_input("salary", p, [5200, 2500])
        np.testing.assert_array_equal(s.calculate("fn_r47", p), exp52)

    prop_dget: Any = type(
        "PropDictGetSim",
        (Simulation,),
        {
            "branches": property(
                lambda self: self.__dict__.get("_branches"),
                lambda self, val: setattr(self, "_branches", val),
            )
        },
    )
    td = CountryTaxBenefitSystem()
    cache: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
    other_d: Any = prop_dget(tax_benefit_system=td, situation=SITUATION)
    other_d.branches = {}
    other_d.history = cache
    refs_d: list[weakref.ref[Any]] = []

    def fd(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(3):
            with r.temporary_branch(f"t{i}") as tb:
                cache[f"t{i}"] = tb
                tb.calculate("salary", period)
                refs_d.append(weakref.ref(tb))
            del tb
            gc.collect()
        return r.calculate("salary", period).copy()

    td.add_variable(_make_month_variable("fd_r47", "FDR47", fd))
    Simulation(tax_benefit_system=td, situation=SITUATION).calculate("fd_r47", p)
    assert sum(ref() is not None for ref in refs_d) == 0


def test_r47_guarded_cm_class_descriptor():
    """Verify class-backed GuardedCM avoids invoking guarded __class__ during GC."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    orig_hook = sys.unraisablehook
    unraisables: list[Any] = []
    glock = Lock()

    def _guarded_cls(self: Any) -> type:
        if not glock.acquire(blocking=False):
            raise RuntimeError
        try:
            return type(self)
        finally:
            glock.release()

    guarded_cm_cls: Any = type(
        "GuardedCMR47", (collections.ChainMap,), {"__class__": property(_guarded_cls)}
    )

    t1 = CountryTaxBenefitSystem()

    def f1(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        wvd = weakref.WeakValueDictionary({"b": b})
        gcm = guarded_cm_cls(wvd)
        ud_cls: Any = type(
            "GcmUDR47",
            (collections.UserDict,),
            {
                "_data": gcm,
                "__init__": lambda self: None,
                "data": property(lambda self: self._data),
            },
        )
        object.__setattr__(r, "branches", ud_cls())
        del b
        with glock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("f_gcm_r47", "FGCMR47", f1))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("b").set_input("salary", p, [5000, 2500])
    sys.unraisablehook = lambda args: unraisables.append(args.exc_value)
    try:
        np.testing.assert_array_equal(s1.calculate("f_gcm_r47", p), exp5)
    finally:
        sys.unraisablehook = orig_hook
    assert not unraisables


def test_r47_guarded_meta_descriptors():
    """Verify guarded metaclass __mro__/__dict__ properties avoid GC reentry."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    orig_hook = sys.unraisablehook
    unraisables: list[Any] = []
    mlock = Lock()

    def _guarded_mro(cls: Any) -> tuple[type, ...]:
        if not mlock.acquire(blocking=False):
            raise RuntimeError
        try:
            return type.__dict__["__mro__"].__get__(cls, type)
        finally:
            mlock.release()

    def _guarded_dict(cls: Any) -> Any:
        if not mlock.acquire(blocking=False):
            raise RuntimeError
        try:
            return type.__dict__["__dict__"].__get__(cls, type)
        finally:
            mlock.release()

    guarded_meta: Any = type(
        "GuardedDescMeta",
        (abc.ABCMeta,),
        {
            "__hash__": type.__hash__,
            "__mro__": property(_guarded_mro),
            "__dict__": property(_guarded_dict),
        },
    )
    guarded_desc_cm: Any = guarded_meta("GuardedDescCM", (collections.ChainMap,), {})

    t2 = CountryTaxBenefitSystem()

    def f2(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        wvd = weakref.WeakValueDictionary(r.branches)
        object.__setattr__(r, "branches", guarded_desc_cm(wvd))
        del b
        with mlock:
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_md_r47", "FMDR47", f2))
    s2 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    s2.get_branch("b").set_input("salary", p, [5000, 2500])
    sys.unraisablehook = lambda args: unraisables.append(args.exc_value)
    try:
        np.testing.assert_array_equal(s2.calculate("f_md_r47", p), exp5)
    finally:
        sys.unraisablehook = orig_hook
    assert not unraisables
