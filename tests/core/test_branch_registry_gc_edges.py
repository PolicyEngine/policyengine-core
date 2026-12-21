"""Edge-case regression tests for branch registry GC and weak-value swaps."""

from __future__ import annotations

import contextvars
import copy
import enum
import gc
import weakref
from threading import Lock
from typing import Any

import numpy as np

from policyengine_core.periods import MONTH
from policyengine_core.simulations import Simulation
from policyengine_core.variables import Variable
from tests.core.test_temporary_branch import (
    SITUATION,
    CountryTaxBenefitSystem,
    Person,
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
        s2.clone()
        s2.get_branch("new_b")


def test_r21_nested_retry_preserves_outer_weak_mutation():
    """Nested retry preserves weak mutation owned by outer frame."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    att1, hold1 = {"n": 0}, {}

    def inner1(person: Any, period: Any, _p: Any):
        att1["n"] += 1
        root = person.simulation.parent_branch
        if att1["n"] == 1:
            root.get_branch("b").set_input("salary", period, [5200, 2500])
            hold1.clear()
            person.simulation.drop_computed_arrays()
            return person("salary", period)
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    def outer1(person: Any, period: Any, _p: Any):
        return person.simulation.get_branch("sib").calculate("inner1", period)

    t1.add_variable(_make_month_variable("inner1", "I1", inner1))
    t1.add_variable(_make_month_variable("outer1", "O1", outer1))
    s1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.branches = weakref.WeakValueDictionary()
    b1 = s1.get_branch("b")
    b1.set_input("salary", p, [5000, 2500])
    hold1["b"] = b1
    del b1
    np.testing.assert_array_equal(s1.calculate("outer1", p), exp52)


def test_r21_alias_worker_read_vs_bare_lookup_and_worker_drop():
    """Worker read of weak alias clone preserves inputs; lookup-only & drop release."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp4 = np.array([4000.0, 2500.0], np.float32)
    t2 = CountryTaxBenefitSystem()
    hold2: dict[str, Any] = {}

    def w_rd(person: Any, period: Any, _p: Any):
        return person.simulation.parent_branch.get_branch("b").calculate(
            "salary", period
        )

    def w_dr(person: Any, period: Any, _p: Any):
        person.simulation.parent_branch.get_branch("b").drop_computed_arrays()
        return person("salary", period)

    def o_rd(person: Any, period: Any, _p: Any):
        r = person.simulation
        sib = r.get_branch("sib")
        contextvars.Context().run(lambda: sib.calculate("w_rd", period))
        hold2.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_bare(person: Any, period: Any, _p: Any):
        r = person.simulation
        contextvars.Context().run(lambda: r.get_branch("b"))
        hold2.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_dr(person: Any, period: Any, _p: Any):
        r = person.simulation
        sib = r.get_branch("sib")
        contextvars.Context().run(lambda: sib.calculate("w_dr", period))
        hold2.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("w_rd", "WR", w_rd))
    t2.add_variable(_make_month_variable("w_dr", "WD", w_dr))
    t2.add_variable(_make_month_variable("o_rd", "OR", o_rd))
    t2.add_variable(_make_month_variable("o_bare", "OB", o_bare))
    t2.add_variable(_make_month_variable("o_dr", "OD", o_dr))
    s2: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
    s2.branches = weakref.WeakValueDictionary()
    al = s2.clone()
    al.set_input("salary", p, [5000, 2500])
    s2.branches["b"] = al
    hold2["b"] = al
    del al
    np.testing.assert_array_equal(s2.calculate("o_rd", p), exp5)
    for var_name in ("o_bare", "o_dr"):
        s_rel: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
        s_rel.branches = weakref.WeakValueDictionary()
        b_rel = s_rel.get_branch("b")
        b_rel.set_input("salary", p, [5000, 2500])
        hold2["b"] = b_rel
        del b_rel
        np.testing.assert_array_equal(s_rel.calculate(var_name, p), exp4)


def test_r21_drop_reparent_clearing_del_hidden_weak_and_custom_str_hash():
    """Verify drop+reparent release, parentless __del__, hidden weak, and lock str."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp4 = np.array([4000.0, 2500.0], np.float32)

    t1 = CountryTaxBenefitSystem()
    saved: dict[str, Any] = {}

    def o_drop_rp(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        c = saved["c"]
        c.drop_computed_arrays()
        r.branches = weakref.WeakValueDictionary(r.branches)
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_drop_rp", "DR", o_drop_rp))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    b1 = s1.get_branch("b")
    b1.set_input("salary", p, [5000, 2500])
    saved["c"] = b1.get_branch("c")
    del b1
    np.testing.assert_array_equal(s1.calculate("o_drop_rp", p), exp4)

    class ClearingDelSim(Simulation):
        def __del__(self):
            self.branches.clear()
            super().__del__()

    t2 = CountryTaxBenefitSystem()

    def f_copy(person: Any, period: Any, _p: Any):
        r = person.simulation
        dup = copy.copy(r)
        dup.calculate("salary", period)
        del dup
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_copy", "FC", f_copy))
    s2 = ClearingDelSim(tax_benefit_system=t2, situation=SITUATION)
    s2.get_branch("b").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s2.calculate("f_copy", p), exp5)

    hlock = Lock()

    class LockStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            if not hlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return super().__hash__()
            finally:
                hlock.release()

    s3 = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    ch3 = s3.get_branch("ch3")
    with hlock:
        ch3.branch_name = LockStr("bad")
        s3.branches.clear()
        del ch3
        gc.collect()


def test_r22_strenum_and_property_input_epoch():
    """Verify StrEnum branch names and property-backed _input_epoch."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    class BName(enum.StrEnum):
        B = "b"

    t1 = CountryTaxBenefitSystem()
    st1 = {"calls": 0}

    def f_enum(person: Any, period: Any, _p: Any):
        st1["calls"] += 1
        a = person.simulation.get_branch("a")
        b = a.get_branch(BName.B)
        sal = b.calculate("salary", period).copy()
        _ = b.calculate("age", period)
        b.set_input("age", period, [32, 42])
        b.set_input("age", period, [31, 41])
        if st1["calls"] == 2:
            del person.simulation.branches["a"]
            del a, b
            gc.collect()
        return sal

    t1.add_variable(_make_month_variable("f_enum", "FE", f_enum))
    s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.get_branch("a").set_input("salary", p, [5000, 2500])
    np.testing.assert_array_equal(s1.calculate("f_enum", p), exp5)
    assert st1["calls"] == 2

    class PropEpochSim(Simulation):
        __setattr__ = object.__setattr__

        @property
        def _input_epoch(self):
            return self.__dict__.get("_epoch", 0)

        @_input_epoch.setter
        def _input_epoch(self, val: int) -> None:
            self.__dict__["_epoch"] = val

    t2 = CountryTaxBenefitSystem()
    r2 = [0]

    def f_ep(person: Any, period: Any, _p: Any):
        r2[0] += 1
        with person.simulation.temporary_branch("tmp") as br:
            if r2[0] == 1:
                val = br.calculate("salary", period).copy()
                br.set_input("salary", period, [5000, 2500])
                del br
                gc.collect()
                return val
            br.set_input("salary", period, [5000, 2500])
            return br.calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_ep", "EP", f_ep))
    s2 = PropEpochSim(tax_benefit_system=t2, situation=SITUATION)
    np.testing.assert_array_equal(s2.calculate("f_ep", p), exp5)


def test_r22_property_open_frames():
    """Verify property-backed _open_frames is tainted by worker writes."""
    p = _test_period()
    exp6 = np.array([6000.0, 2500.0], np.float32)

    class PropFramesSim(Simulation):
        @property
        def _open_frames(self):
            return self.__dict__.setdefault("_active", set())

        @_open_frames.setter
        def _open_frames(self, val: Any) -> None:
            self.__dict__["_active"] = set() if val is None else val

    t3 = CountryTaxBenefitSystem()

    def f_fr(person: Any, period: Any, _p: Any):
        br = person.simulation.get_branch("b")

        def worker() -> None:
            nxt = min(int(br.calculate("age", period)[0]) + 1, 43)
            br.set_input("age", period, [nxt, 38])
            br.set_input("salary", period, [6000, 2500] if nxt >= 43 else [5000, 2500])

        contextvars.Context().run(worker)
        val = br.calculate("salary", period).copy()
        if val[0] < 6000:
            br.set_input("salary", period, [4000, 2500])
        return val

    t3.add_variable(_make_month_variable("f_fr", "FR", f_fr))
    s3 = PropFramesSim(tax_benefit_system=t3, situation=SITUATION)
    np.testing.assert_array_equal(s3.calculate("f_fr", p), exp6)


def test_r22_parented_and_descendant_weak_aliases():
    """Verify parented aliases and deepcopied weak registries keep inputs live."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    hold: dict[str, Any] = {}

    def w_rd(person: Any, period: Any, _p: Any):
        return (
            person.simulation.parent_branch.get_branch("b")
            .calculate("salary", period)
            .copy()
        )

    def o_rd(person: Any, period: Any, _p: Any):
        r = person.simulation
        sib = r.get_branch("sib")
        contextvars.Context().run(lambda: sib.calculate("w_rd", period))
        hold.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_ch(person: Any, period: Any, _p: Any):
        r = person.simulation
        al = r.get_branch("b")
        al.get_branch("c").calculate("salary", period)
        del al
        hold.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    for nm, fn in [("w_rd", w_rd), ("o_rd", o_rd), ("o_ch", o_ch)]:
        t1.add_variable(_make_month_variable(nm, nm.upper(), fn))

    other = Simulation(tax_benefit_system=t1, situation=SITUATION)
    src = other.get_branch("src")
    src.set_input("salary", p, [5000, 2500])
    s1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.branches = weakref.WeakValueDictionary()
    al1 = src.clone()
    s1.branches["b"] = al1
    hold["b"] = al1
    del al1, src
    np.testing.assert_array_equal(s1.calculate("o_rd", p), exp5)

    orig: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    orig.branches = weakref.WeakValueDictionary()
    dup: Any = copy.deepcopy(orig)
    del orig
    gc.collect()
    al2 = dup.clone()
    al2.set_input("salary", p, [5000, 2500])
    dup.branches["b"] = al2
    hold["b"] = al2
    del al2
    np.testing.assert_array_equal(dup.calculate("o_ch", p), exp5)


def test_r22_custom_weak_map_and_cleared_alias_conversion():
    """Verify custom weakref.ref map and cleared alias registry conversion."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    class CustomWeakMap:
        def __init__(self) -> None:
            self._d: dict[str, weakref.ref] = {}

        def __setitem__(self, k: str, v: Any) -> None:
            self._d[k] = weakref.ref(v)

        def __getitem__(self, k: str) -> Any:
            val = self._d[k]()
            if val is None:
                raise KeyError(k)
            return val

        def get(self, k: str, default: Any = None) -> Any:
            ref = self._d.get(k)
            val = ref() if ref is not None else None
            return default if val is None else val

        def __contains__(self, k: str) -> bool:
            return self.get(k) is not None

        def __delitem__(self, k: str) -> None:
            del self._d[k]

    t1 = CountryTaxBenefitSystem()
    hold: dict[str, Any] = {}

    def o_dir(person: Any, period: Any, _p: Any):
        r = person.simulation
        r.get_branch("b").calculate("salary", period)
        hold.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_conv(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        al = r.get_branch("b")
        al.calculate("salary", period)
        r.branches.clear()
        r.branches = weakref.WeakValueDictionary()
        r.branches["b"] = al
        del al
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_dir", "OD", o_dir))
    t1.add_variable(_make_month_variable("o_conv", "OC", o_conv))

    s1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    s1.branches = CustomWeakMap()
    al1 = s1.clone()
    al1.set_input("salary", p, [5000, 2500])
    s1.branches["b"] = al1
    hold["b"] = al1
    del al1
    np.testing.assert_array_equal(s1.calculate("o_dir", p), exp5)

    s2: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    al2 = s2.clone()
    al2.set_input("salary", p, [5000, 2500])
    s2.branches["b"] = al2
    del al2
    np.testing.assert_array_equal(s2.calculate("o_conv", p), exp5)


def test_r22_pre_weak_reparent_and_worker_reparent_release():
    """Verify pre-established weak reparent release for drops and worker reads."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    saved: dict[str, Any] = {}

    def o_drop(person: Any, period: Any, _p: Any):
        r = person.simulation
        c = saved["c"]
        c.drop_computed_arrays()
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_wrep(person: Any, period: Any, _p: Any):
        r = person.simulation
        c = saved["c"]
        contextvars.Context().run(lambda: c.calculate("salary", period))
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_drop", "OD", o_drop))
    t1.add_variable(_make_month_variable("o_wrep", "OW", o_wrep))
    for var_name in ("o_drop", "o_wrep"):
        s: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
        s.branches = weakref.WeakValueDictionary()
        b = s.get_branch("b")
        b.set_input("salary", p, [5000, 2500])
        saved["c"] = b.get_branch("c")
        del b
        np.testing.assert_array_equal(s.calculate(var_name, p), exp4)


def test_r22_unsupported_str_write_and_nested_temp_creation():
    """Verify unsupported string writes don't retain and nested temp creations do."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)
    exp5 = np.array([5000.0, 2500.0], np.float32)

    class StrVar(Variable):
        value_type = str
        entity = Person
        definition_period = MONTH
        label = "str var"
        default_value = ""

    t2 = CountryTaxBenefitSystem()
    t2.add_variable(StrVar)
    hold2: dict[str, Any] = {}

    def o_str(person: Any, period: Any, _p: Any):
        r = person.simulation
        b = hold2.pop("b")
        b.set_input("StrVar", period, ["x", "y"])
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("o_str", "OS", o_str))
    s2: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
    s2.branches = weakref.WeakValueDictionary()
    b2 = s2.get_branch("b")
    b2.set_input("salary", p, [5000, 2500])
    hold2["b"] = b2
    del b2
    np.testing.assert_array_equal(s2.calculate("o_str", p), exp4)

    t3 = CountryTaxBenefitSystem()
    hold3: dict[str, Any] = {}
    r3 = [0]

    def in3(person: Any, period: Any, _p: Any):
        if r3[0] == 1:
            with hold3.pop("b").temporary_branch("c"):
                pass
        return person.simulation.calculate("salary", period).copy()

    def out3(person: Any, period: Any, _p: Any):
        r3[0] += 1
        r = person.simulation
        if r3[0] == 1:
            r.calculate("in3", period)
            r.set_input("salary", period, [4100, 2500])
            gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t3.add_variable(_make_month_variable("in3", "I3", in3))
    t3.add_variable(_make_month_variable("out3", "O3", out3))
    s3: Any = Simulation(tax_benefit_system=t3, situation=SITUATION)
    s3.branches = weakref.WeakValueDictionary()
    b3 = s3.get_branch("b")
    b3.set_input("salary", p, [5000, 2500])
    hold3["b"] = b3
    del b3
    np.testing.assert_array_equal(s3.calculate("out3", p), exp5)


def test_r22_locking_parent_unhashable_and_hidden_weak():
    """Verify locking parent temp branch, unhashable weak owner, and hidden weak."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    plock = Lock()

    class LockParentSim(Simulation):
        @property
        def parent_branch(self):
            if not plock.acquire(blocking=False):
                raise RuntimeError
            try:
                return self.__dict__.get("_pbranch")
            finally:
                plock.release()

        @parent_branch.setter
        def parent_branch(self, val: Any) -> None:
            self.__dict__["_pbranch"] = val

    s1 = LockParentSim(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    with plock, s1.temporary_branch("tmp"):
        pass
    assert "tmp" not in s1.branches

    unhashable_cls: Any = type("UnhashableSim", (Simulation,), {"__hash__": None})
    s2: Any = unhashable_cls(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    s2.branches = weakref.WeakValueDictionary()

    class HiddenWeakSim(Simulation):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._hidden: Any = weakref.WeakValueDictionary()
            super().__init__(*args, **kwargs)

        @property
        def branches(self):
            return self._hidden

        @branches.setter
        def branches(self, val: Any) -> None:
            self._hidden = val if not isinstance(val, dict) else self._hidden

    t3 = CountryTaxBenefitSystem()
    hold3: dict[str, Any] = {}

    def o_hid(person: Any, period: Any, _p: Any):
        r = person.simulation
        r.get_branch("b").calculate("salary", period)
        hold3.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t3.add_variable(_make_month_variable("o_hid", "OH", o_hid))
    s3 = HiddenWeakSim(tax_benefit_system=t3, situation=SITUATION)
    b3 = s3.get_branch("b")
    b3.set_input("salary", p, [5000, 2500])
    hold3["b"] = b3
    del b3
    np.testing.assert_array_equal(s3.calculate("o_hid", p), exp5)


def test_r22_slotted_name_locked_eq_str_and_locked_weakref():
    """Verify slotted branch_name, locked __eq__ key, and locked weakref __class__."""
    p = _test_period()

    class SlottedNameSim(Simulation):
        __slots__ = ("branch_name",)

    s4 = SlottedNameSim(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ch4 = s4.get_branch("slotted")
    del ch4
    gc.collect()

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

    s5 = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    b5 = s5.get_branch(LockedEqStr("b"))
    with eqlock:
        b5.branch_name = "b"
        s5.branches.clear()
        del b5
        gc.collect()

    rlock = Lock()

    def _get_locked_cls(_self: object) -> type:
        if not rlock.acquire(blocking=False):
            raise RuntimeError
        try:
            return locked_ref_cls
        finally:
            rlock.release()

    locked_ref_cls: Any = type(
        "LockedWeakRef", (weakref.ref,), {"__class__": property(_get_locked_cls)}
    )
    s6: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    s6.branches = weakref.WeakValueDictionary()
    b6 = s6.get_branch("b")
    _ref6 = locked_ref_cls(b6)
    with rlock:
        b6.calculate("salary", p)
