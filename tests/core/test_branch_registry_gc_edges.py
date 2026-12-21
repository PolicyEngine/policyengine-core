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


def test_r22_strenum_numpy_str_and_property_input_epoch():
    """Verify StrEnum, np.str_, and property-backed _input_epoch after exit GC."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)

    class BName(enum.StrEnum):
        B = "b"

    class FwdStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            return super().__hash__()

        def __eq__(self, other: object) -> bool:
            return super().__eq__(other)

    detach_call = 2
    for b_key in (BName.B, np.str_("b"), FwdStr("b")):
        t1 = CountryTaxBenefitSystem()
        st1 = {"calls": 0}

        def f_enum(person: Any, period: Any, _p: Any, key: Any = b_key, st: Any = st1):
            st["calls"] += 1
            a = person.simulation.get_branch("a")
            b = a.get_branch(key)
            sal = b.calculate("salary", period).copy()
            _ = b.calculate("age", period)
            b.set_input("age", period, [32, 42])
            b.set_input("age", period, [31, 41])
            if st["calls"] == detach_call:
                del person.simulation.branches["a"]
                del a, b
                gc.collect()
            return sal

        t1.add_variable(_make_month_variable("f_enum", "FE", f_enum))
        s1 = Simulation(tax_benefit_system=t1, situation=SITUATION)
        s1.get_branch("a").set_input("salary", p, [5000, 2500])
        np.testing.assert_array_equal(s1.calculate("f_enum", p), exp5)
        expected_calls = 2
        assert st1["calls"] == expected_calls

    prop_epoch_cls: Any = type(
        "PropEpochSim",
        (Simulation,),
        {
            "__setattr__": object.__setattr__,
            "_input_epoch": property(
                lambda self: self.__dict__.get("_epoch", 0),
                lambda self, val: self.__dict__.__setitem__("_epoch", val),
            ),
        },
    )
    t2 = CountryTaxBenefitSystem()
    r2 = [0]

    def f_ep(person: Any, period: Any, _p: Any):
        r2[0] += 1
        with person.simulation.temporary_branch("tmp") as br:
            br_ref = weakref.ref(br)
            if r2[0] == 1:
                val = br.calculate("salary", period).copy()
                br.set_input("salary", period, [5000, 2500])
            else:
                br.set_input("salary", period, [5000, 2500])
                val = br.calculate("salary", period).copy()
        del br
        if r2[0] == 1:
            gc.collect()
            assert br_ref() is None
        return val

    t2.add_variable(_make_month_variable("f_ep", "EP", f_ep))
    s2 = prop_epoch_cls(tax_benefit_system=t2, situation=SITUATION)
    np.testing.assert_array_equal(s2.calculate("f_ep", p), exp5)
    expected_runs = 2
    assert r2[0] == expected_runs


class _SeqFrames:
    def __init__(self) -> None:
        self._items: list[Any] = []

    def add(self, item: Any) -> None:
        if item not in self._items:
            self._items.append(item)

    def discard(self, item: Any) -> None:
        if item in self._items:
            self._items.remove(item)

    def __getitem__(self, idx: int) -> Any:
        return self._items[idx]


def test_r22_property_and_sequence_open_frames():
    """Verify set-backed and sequence-backed _open_frames taint via get_array."""
    p = _test_period()
    exp6 = np.array([6000.0, 2500.0], np.float32)

    for factory in (set, _SeqFrames):
        cls: Any = type(
            f"PropFramesSim_{factory.__name__}",
            (Simulation,),
            {
                "_open_frames": property(
                    lambda self, mk=factory: self.__dict__.setdefault("_active", mk()),
                    lambda self, val, mk=factory: self.__dict__.__setitem__(
                        "_active", mk() if val is None else val
                    ),
                )
            },
        )
        t3 = CountryTaxBenefitSystem()

        def f_fr(person: Any, period: Any, _p: Any):
            br = person.simulation.get_branch("b")
            high_age = 43
            target_salary = 6000

            def worker() -> None:
                arr = br.get_array("age", period)
                nxt = min(int(arr[0]) + 1, high_age)
                br.set_input("age", period, [nxt, 38])
                br.set_input(
                    "salary",
                    period,
                    [target_salary, 2500] if nxt >= high_age else [5000, 2500],
                )

            contextvars.Context().run(worker)
            val = br.calculate("salary", period).copy()
            if val[0] < target_salary:
                br.set_input("salary", period, [4000, 2500])
            return val

        t3.add_variable(_make_month_variable("f_fr", "FR", f_fr))
        s3 = cls(tax_benefit_system=t3, situation=SITUATION)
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


class _SlottedWeakMap:
    __slots__ = ("_d",)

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


class _DictWeakMap(dict):
    def __setitem__(self, k: str, v: Any) -> None:
        super().__setitem__(k, weakref.ref(v))

    def __getitem__(self, k: str) -> Any:
        val = super().__getitem__(k)()
        if val is None:
            raise KeyError(k)
        return val

    def __contains__(self, k: object) -> bool:
        ref = super().get(k)
        return ref is not None and ref() is not None


def test_r22_custom_weak_maps_direct_read():
    """Verify slotted and dict-backed custom weak maps keep directly read aliases."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    hold: dict[str, Any] = {}

    def o_dir(person: Any, period: Any, _p: Any):
        hold["b"].calculate("salary", period)
        hold.clear()
        gc.collect()
        return person.simulation.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_dir", "OD", o_dir))
    for map_cls in (_SlottedWeakMap, _DictWeakMap):
        s1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
        s1.branches = map_cls()
        al1 = s1.clone()
        al1.set_input("salary", p, [5000, 2500])
        s1.branches["b"] = al1
        hold["b"] = al1
        del al1
        np.testing.assert_array_equal(s1.calculate("o_dir", p), exp5)


def test_r23_late_alias_insert_and_mutate_drop_conversions():
    """Verify weak aliases inserted after read and mutated/dropped before conversion."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    hold: dict[str, Any] = {}

    def o_late_insert(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        al = hold.pop("b")
        al.calculate("salary", period)
        r.branches["b"] = al
        del al
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_conv_mut(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        al = hold.pop("b")
        al.set_input("salary", period, [5200, 2500])
        r.branches.clear()
        r.branches = weakref.WeakValueDictionary()
        r.branches["b"] = al
        del al
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def o_conv_drop(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        al = hold.pop("b")
        al.drop_computed_arrays()
        r.branches.clear()
        r.branches = weakref.WeakValueDictionary()
        r.branches["b"] = al
        del al
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    for nm, fn in [
        ("o_late_insert", o_late_insert),
        ("o_conv_mut", o_conv_mut),
        ("o_conv_drop", o_conv_drop),
    ]:
        t1.add_variable(_make_month_variable(nm, nm.upper(), fn))

    for var_name, weak_start, exp in [
        ("o_late_insert", True, exp5),
        ("o_conv_mut", False, exp52),
        ("o_conv_drop", False, exp5),
    ]:
        s2: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
        if weak_start:
            s2.branches = weakref.WeakValueDictionary()
        al2 = s2.clone()
        al2.set_input("salary", p, [5000, 2500])
        if not weak_start:
            s2.branches["b"] = al2
        hold["b"] = al2
        del al2
        np.testing.assert_array_equal(s2.calculate(var_name, p), exp)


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
        r3[0] += 1
        root = person.simulation.parent_branch
        if r3[0] == 1:
            with hold3.pop("b").temporary_branch("c"):
                pass
            person.simulation.drop_computed_arrays()
            return person("salary", period)
        gc.collect()
        return root.get_branch("b").calculate("salary", period).copy()

    def out3(person: Any, period: Any, _p: Any):
        return person.simulation.get_branch("sib").calculate("in3", period)

    t3.add_variable(_make_month_variable("in3", "I3", in3))
    t3.add_variable(_make_month_variable("out3", "O3", out3))
    s3: Any = Simulation(tax_benefit_system=t3, situation=SITUATION)
    s3.branches = weakref.WeakValueDictionary()
    b3 = s3.get_branch("b")
    b3.set_input("salary", p, [5000, 2500])
    hold3["b"] = b3
    del b3
    np.testing.assert_array_equal(s3.calculate("out3", p), exp5)
    expected_inner_runs = 2
    assert r3[0] == expected_inner_runs


def test_r22_locking_parent_unhashable_and_hidden_weak():
    """Verify locking parent temp branch, unhashable weak owner, and hidden weak."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    plock = Lock()

    def _get_pbranch(self: Any) -> Any:
        if not plock.acquire(blocking=False):
            raise RuntimeError
        try:
            return self.__dict__.get("_pbranch")
        finally:
            plock.release()

    lock_parent_cls: Any = type(
        "LockParentSim",
        (Simulation,),
        {
            "parent_branch": property(
                _get_pbranch,
                lambda self, val: self.__dict__.__setitem__("_pbranch", val),
            )
        },
    )
    s1 = lock_parent_cls(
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

    def _init_hidden(self: Any, *args: Any, **kwargs: Any) -> None:
        self._hidden = weakref.WeakValueDictionary()
        Simulation.__init__(self, *args, **kwargs)

    hidden_weak_cls: Any = type(
        "HiddenWeakSim",
        (Simulation,),
        {
            "__init__": _init_hidden,
            "branches": property(
                lambda self: self._hidden,
                lambda self, val: setattr(
                    self, "_hidden", val if not isinstance(val, dict) else self._hidden
                ),
            ),
        },
    )

    t3 = CountryTaxBenefitSystem()
    hold3: dict[str, Any] = {}

    def o_hid(person: Any, period: Any, _p: Any):
        r = person.simulation
        r.get_branch("b").calculate("salary", period)
        hold3.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t3.add_variable(_make_month_variable("o_hid", "OH", o_hid))
    s3 = hidden_weak_cls(tax_benefit_system=t3, situation=SITUATION)
    b3 = s3.get_branch("b")
    b3.set_input("salary", p, [5000, 2500])
    hold3["b"] = b3
    del b3
    np.testing.assert_array_equal(s3.calculate("o_hid", p), exp5)


def test_r22_slotted_name_renamed_ancestor_fixed_point():
    """Verify slotted branch_name exercises renamed-ancestor fixed-point GC."""
    p = _test_period()

    slotted_cls: Any = type(
        "SlottedNameSim",
        (Simulation,),
        {"__slots__": ("branch_name",), "__setattr__": object.__setattr__},
    )

    t4 = CountryTaxBenefitSystem()
    t4.add_variable(
        _make_month_variable(
            "fp_val", "FP", lambda person, _period, _p: np.zeros(person.count)
        )
    )
    seq4 = ["a", "b", "c", "c", "c"]
    st4 = {"idx": 0}

    def f_slotted_anc(person: Any, period: Any, _p: Any):
        nm = seq4[min(st4["idx"], len(seq4) - 1)]
        st4["idx"] += 1
        pb = person.simulation.get_branch("worker")
        pb.branch_name = nm
        cb = pb.get_branch("leaf")
        val = cb.calculate("fp_val", period)
        cb.get_holder("fp_val").set_input(
            period, np.array([99.0, 99.0]), branch_name="default"
        )
        del pb.branches["leaf"]
        del person.simulation.branches["worker"]
        del cb, pb
        gc.collect()
        return np.minimum(val, 1.0)

    t4.add_variable(_make_month_variable("f_slotted_anc", "FSA", f_slotted_anc))
    s4 = slotted_cls(tax_benefit_system=t4, situation=SITUATION)
    fp4 = s4.get_holder("fp_val")
    fp4.set_input(p, np.array([1.0, 1.0]), branch_name="a")
    fp4.set_input(p, np.array([2.0, 2.0]), branch_name="b")
    fp4.set_input(p, np.array([0.0, 0.0]), branch_name="c")
    np.testing.assert_array_equal(
        s4.calculate("f_slotted_anc", p), np.array([0.0, 0.0], np.float32)
    )
    expected_idx = 4
    assert st4["idx"] == expected_idx
    ch4 = s4.get_branch("slotted")
    ch4_ref = weakref.ref(ch4)
    del s4.branches["slotted"]
    del ch4
    gc.collect()
    assert ch4_ref() is None


def test_r22_locked_eq_str_and_locked_weakref():
    """Verify locked __eq__ key and parentless weak-registry locked weakref."""
    p = _test_period()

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
    _ref6 = locked_ref_cls(s6)
    with rlock:
        s6.calculate("salary", p)


def test_r23_foreign_deepcopy_weak_read():
    """Verify foreign read of deepcopied weak registry after collecting original."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    t1 = CountryTaxBenefitSystem()
    hold: dict[str, Any] = {}
    dup_ref: dict[str, Any] = {}

    def o_foreign(person: Any, period: Any, _p: Any):
        hold["b"].calculate("salary", period)
        hold.clear()
        gc.collect()
        return dup_ref["dup"].get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_foreign", "OF", o_foreign))
    orig: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
    orig.branches = weakref.WeakValueDictionary()
    dup: Any = copy.deepcopy(orig)
    foreign = Simulation(tax_benefit_system=t1, situation=SITUATION)
    orig_ref = weakref.ref(orig)
    del orig
    gc.collect()
    assert orig_ref() is None
    al = dup.clone()
    al.set_input("salary", p, [5000, 2500])
    dup.branches["b"] = al
    hold["b"] = al
    dup_ref["dup"] = dup
    del al
    np.testing.assert_array_equal(foreign.calculate("o_foreign", p), exp5)


def test_r23_aliased_weak_parent_reparent():
    """Verify same-context read preserves aliased weak parent while worker releases."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp4 = np.array([4000.0, 2500.0], np.float32)
    t2 = CountryTaxBenefitSystem()
    saved: dict[str, Any] = {}

    def f_same(person: Any, period: Any, _p: Any):
        r = person.simulation
        c = saved["c"]
        c.calculate("salary", period)
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    def f_wk(person: Any, period: Any, _p: Any):
        r = person.simulation
        c = saved["c"]
        contextvars.Context().run(lambda: c.calculate("salary", period))
        b = c.parent_branch
        del b.branches["c"]
        c.parent_branch = r
        del b
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_same", "FS", f_same))
    t2.add_variable(_make_month_variable("f_wk", "FW", f_wk))
    for nm, exp in (("f_same", exp5), ("f_wk", exp4)):
        s_rep: Any = Simulation(tax_benefit_system=t2, situation=SITUATION)
        s_rep.branches = weakref.WeakValueDictionary()
        b_rep = s_rep.get_branch("seed")
        b_rep.set_input("salary", p, [5000, 2500])
        s_rep.branches["b"] = b_rep
        del s_rep.branches["seed"]
        saved["c"] = b_rep.get_branch("c")
        del b_rep
        np.testing.assert_array_equal(s_rep.calculate(nm, p), exp)


def test_r23_unrelated_locking_values_and_guarded_counters():
    """Verify unrelated locking values and lock-guarded counter properties."""
    p = _test_period()
    vlock = Lock()

    class LockValuesMap:
        __slots__ = ("_d",)

        def __init__(self) -> None:
            self._d: dict[str, Any] = {}

        @property
        def values(self) -> Any:
            if not vlock.acquire(blocking=False):
                raise RuntimeError
            try:
                return self._d.values
            finally:
                vlock.release()

    t = CountryTaxBenefitSystem()
    sa: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
    sa.branches = LockValuesMap()
    sb = Simulation(tax_benefit_system=t, situation=SITUATION)
    with vlock:
        sb.calculate("salary", p)

    for attr in ("_input_epoch", "_inputs_set"):
        lk = Lock()
        calls = {"n": 0}

        def _make_getter(a: str, lock: Lock, cnt: dict[str, int]):
            def _get(self: Any) -> int:
                cnt["n"] += 1
                if not lock.acquire(blocking=False):
                    raise RuntimeError
                try:
                    return self.__dict__.get(f"_raw_{a}", 0)
                finally:
                    lock.release()

            return _get

        cls: Any = type(
            f"Lock_{attr}",
            (Simulation,),
            {
                attr: property(
                    _make_getter(attr, lk, calls),
                    lambda self, val, a=attr: self.__dict__.__setitem__(
                        f"_raw_{a}", val
                    ),
                )
            },
        )
        t_lk = CountryTaxBenefitSystem()

        def f_lk(person: Any, period: Any, _p: Any, lock: Lock = lk):
            with lock, person.simulation.temporary_branch("tmp"):
                pass
            return person("salary", period)

        t_lk.add_variable(_make_month_variable("f_lk", "FL", f_lk))
        s_lk = cls(tax_benefit_system=t_lk, situation=SITUATION)
        s_lk.calculate("f_lk", p)
        b_lk = s_lk.get_branch("gc_only")
        s_lk.branches.clear()
        before = calls["n"]
        with lk:
            del b_lk
            gc.collect()
        assert calls["n"] == before


def test_r23_unrelated_weak_swap_and_external_cache_zero_retention():
    """Verify unrelated weak swaps and external caches never pin plain branches."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    unrel: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
    unrel.branches = weakref.WeakValueDictionary()
    ext_cache: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
    refs: list[weakref.ref] = []
    peak = [0, 0]

    def f_iso(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        cur_f = next(iter(r._open_frames))
        for i in range(24):
            b = r.get_branch(f"b{i}")
            ext_cache[f"b{i}"] = b
            b.calculate("salary", period)
            refs.append(weakref.ref(b))
            del r.branches[f"b{i}"]
            del b
        unrel.branches = weakref.WeakValueDictionary(unrel.branches)
        peak[0] = max(peak[0], len(cur_f.retained_branches))
        peak[1] = max(peak[1], len(cur_f.export_retained))
        gc.collect()
        return r.calculate("salary", period).copy()

    t.add_variable(_make_month_variable("f_iso", "FI", f_iso))
    s_iso = Simulation(tax_benefit_system=t, situation=SITUATION)
    s_iso.calculate("f_iso", p)
    assert sum(ref() is not None for ref in refs) == 0
    assert peak == [0, 0]


def test_r25_clone_and_derivative_zero_branch_retention():
    """Verify plain-dict branches on clones and derivative() are zero-retained."""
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

    t.add_variable(_make_month_variable("f_many", "FM", f_many))
    cloned = Simulation(tax_benefit_system=t, situation=SITUATION).clone()
    cloned.calculate("f_many", p)
    assert sum(ref() is not None for ref in refs) == 0
    assert peak == [0, 0]

    refs.clear()
    peak[:] = [0, 0]
    base = Simulation(tax_benefit_system=t, situation=SITUATION)
    base.derivative("f_many", "salary", p)
    assert sum(ref() is not None for ref in refs) == 0
    assert peak == [0, 0]


def test_r25_foreign_weak_aliases_deepcopy_fresh_and_detached():
    """Verify deepcopy, fresh, and detached foreign aliases under weak registries."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp52 = np.array([5200.0, 2500.0], np.float32)

    def _make_alias(mode: str, dup: Any, tbs: Any) -> Any:
        if mode == "deepcopy":
            al: Any = copy.deepcopy(dup)
        elif mode == "fresh":
            al = Simulation(tax_benefit_system=tbs, situation=SITUATION)
        else:
            src = Simulation(tax_benefit_system=tbs, situation=SITUATION)
            al = src.get_branch("x")
            del src.branches["x"]
            al.parent_branch = None
        al.set_input("salary", p, [5000, 2500])
        return al

    for mode in ("deepcopy", "fresh", "detached"):
        for op in ("read", "mutate", "drop"):
            t = CountryTaxBenefitSystem()
            hold: dict[str, Any] = {}
            dup_box: dict[str, Any] = {}

            def fn(
                person: Any,
                period: Any,
                _p: Any,
                action: str = op,
                h: dict[str, Any] = hold,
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

            t.add_variable(_make_month_variable("fn", "FN", fn))
            orig: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
            orig.branches = weakref.WeakValueDictionary()
            dup: Any = copy.deepcopy(orig)
            foreign = Simulation(tax_benefit_system=t, situation=SITUATION)
            del orig
            gc.collect()
            al = _make_alias(mode, dup, t)
            t.simulation = foreign
            dup.branches["b"] = al
            hold["b"] = al
            dup_box["dup"] = dup
            del al
            want = exp52 if op == "mutate" else exp5
            np.testing.assert_array_equal(foreign.calculate("fn", p), want)


def test_r25_raw_setattr_conversion_and_custom_str_eq_fixed_point():
    """Verify object.__setattr__ conversion and custom str __eq__ fixed points."""
    p = _test_period()
    exp5 = np.array([5000.0, 2500.0], np.float32)
    exp4 = np.array([4000.0, 2500.0], np.float32)

    raw_setattr_cls: Any = type(
        "RawSetattrSim", (Simulation,), {"__setattr__": object.__setattr__}
    )

    t1 = CountryTaxBenefitSystem()
    hold1: dict[str, Any] = {}

    def o_raw(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.calculate("salary", period)
        r.branches = weakref.WeakValueDictionary(r.branches)
        del b
        hold1.clear()
        gc.collect()
        return r.get_branch("b").calculate("salary", period).copy()

    t1.add_variable(_make_month_variable("o_raw", "OR", o_raw))
    s1 = raw_setattr_cls(tax_benefit_system=t1, situation=SITUATION)
    b1 = s1.get_branch("b")
    b1.set_input("salary", p, [5000, 2500])
    hold1["b"] = b1
    del b1
    np.testing.assert_array_equal(s1.calculate("o_raw", p), exp5)

    class CaseInsensitiveStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            return hash(self.lower())

        def __eq__(self, other: object) -> bool:
            return isinstance(other, str) and self.lower() == other.lower()

    class TypeSensitiveStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            return str.__hash__(self)

        def __eq__(self, other: object) -> bool:
            return type(other) is type(self) and str.__eq__(self, other)

    rekey_call = 2
    for key_cls, key_val, want_calls, want_arr in (
        (CaseInsensitiveStr, "B", 2, exp5),
        (TypeSensitiveStr, "b", 3, exp4),
    ):
        t2 = CountryTaxBenefitSystem()
        st2 = {"calls": 0}

        def f_rekey(
            person: Any,
            period: Any,
            _p: Any,
            kc: type = key_cls,
            kv: str = key_val,
            st: dict[str, int] = st2,
        ):
            st["calls"] += 1
            a = person.simulation.get_branch("a")
            b = a.get_branch("b")
            sal = b.calculate("salary", period).copy()
            _ = b.calculate("age", period)
            if st["calls"] == 1:
                b.set_input("age", period, [32, 42])
                b.set_input("age", period, [31, 41])
            elif st["calls"] == rekey_call:
                b.set_input("age", period, [32, 42])
                b.set_input("age", period, [31, 41])
                del a.branches["b"]
                a.branches[kc(kv)] = b
                del person.simulation.branches["a"]
                del a, b
                gc.collect()
            return sal

        t2.add_variable(_make_month_variable("f_rekey", "FR", f_rekey))
        s2 = Simulation(tax_benefit_system=t2, situation=SITUATION)
        s2.get_branch("a").set_input("salary", p, [5000, 2500])
        np.testing.assert_array_equal(s2.calculate("f_rekey", p), want_arr)
        assert st2["calls"] == want_calls


def test_r25_guarded_counters_handoff_child_and_external_drop():
    """Verify frame handoff, child calc, and external drop avoid counter reentry."""
    p = _test_period()
    exp4 = np.array([4000.0, 2500.0], np.float32)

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
            f"HandoffLock_{attr}",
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
        t = CountryTaxBenefitSystem()
        other = Simulation(tax_benefit_system=t, situation=SITUATION)

        def f_other(person: Any, period: Any, _p: Any, lock: Lock = lk, o: Any = other):
            with lock:
                return o.calculate("salary", period).copy()

        def f_child(person: Any, period: Any, _p: Any, lock: Lock = lk, tbs: Any = t):
            ch: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
            ch.parent_branch = person.simulation
            with lock:
                res: Any = contextvars.Context().run(ch.calculate, "salary", period)
                return res.copy()

        t.add_variable(_make_month_variable("f_other", "FO", f_other))
        t.add_variable(_make_month_variable("f_child", "FC", f_child))
        sim = cls(tax_benefit_system=t, situation=SITUATION)
        np.testing.assert_array_equal(sim.calculate("f_other", p), exp4)
        np.testing.assert_array_equal(sim.calculate("f_child", p), exp4)
        if attr == "_inputs_set":
            with lk:
                sim.drop_computed_arrays()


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
        t2 = CountryTaxBenefitSystem()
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
