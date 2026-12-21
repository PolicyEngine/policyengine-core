"""R49 tests for subclass fast-path, guarded ChainMap/property, and proxy GC."""

from __future__ import annotations

import collections
import gc
import sys
import weakref
from threading import Lock
from typing import Any

import numpy as np
import policyengine_core.simulations.simulation as sim_mod
from policyengine_core.simulations import Simulation

from tests.core.test_temporary_branch import (
    SITUATION,
    CountryTaxBenefitSystem,
    _make_month_variable,
    _test_period,
)

_MOD_WEAK_REG: Any = None


def test_r49_subclass_active_frame_cache_hit_skips_exotic_and_static_lookups():
    """Verify plain Simulation subclasses use the active-frame fast cache path."""
    p = _test_period()
    ctbs = CountryTaxBenefitSystem()
    sub_cls: Any = type("PlainSubSimR49", (Simulation,), {})
    root = sub_cls(tax_benefit_system=ctbs, situation=SITUATION)
    child = root.get_branch("c")
    child.calculate("income_tax", p)

    exotic_calls = 0
    static_calls = 0
    orig_exotic = sim_mod._is_exotic_branch
    orig_static = sim_mod._static_class_attr

    def _count_exotic(*args: Any, **kwargs: Any) -> Any:
        nonlocal exotic_calls
        exotic_calls += 1
        return orig_exotic(*args, **kwargs)

    def _count_static(*args: Any, **kwargs: Any) -> Any:
        nonlocal static_calls
        static_calls += 1
        return orig_static(*args, **kwargs)

    with sim_mod._Frame(root):
        sim_mod._is_exotic_branch = _count_exotic
        sim_mod._static_class_attr = _count_static
        try:
            for _ in range(50):
                child.calculate("income_tax", p)
        finally:
            sim_mod._is_exotic_branch = orig_exotic
            sim_mod._static_class_attr = orig_static

    assert exotic_calls == 0
    assert static_calls == 0


def test_r49_guarded_chainmap_dict_contains_never_breaks_cleanup_or_gc():
    """Verify guarded ChainMap.__dict__.__contains__ never fires on exit or GC."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)
    lock = Lock()

    def _guarded_contains(self: Any, key: object) -> bool:
        if lock.locked():
            msg = "locked __contains__"
            raise RuntimeError(msg)
        return dict.__contains__(self, key)

    guarded_dict_cls: Any = type(
        "GuardedContainsDictR49", (dict,), {"__contains__": _guarded_contains}
    )
    ctbs = CountryTaxBenefitSystem()
    cm = collections.ChainMap({})
    cm.__dict__ = guarded_dict_cls({"maps": cm.maps})
    other: Any = Simulation(tax_benefit_system=ctbs, situation=SITUATION)
    other.branches = cm

    root = Simulation(tax_benefit_system=ctbs, situation=SITUATION)
    with lock:
        with root.temporary_branch("b") as br:
            _obs = weakref.ref(br)
            br.calculate("salary", p)
        assert "b" not in root.branches

    unraisables: list[Any] = []
    orig_hook = sys.unraisablehook
    t2 = CountryTaxBenefitSystem()

    def fn2(person: Any, period: Any, _p: Any, tbs: Any = t2):
        r: Any = person.simulation
        b = r.get_branch("b")
        b.set_input("salary", period, [5200, 2500])
        b.calculate("salary", period)
        wvd: Any = weakref.WeakValueDictionary({"b": b})
        holder_sim: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
        holder_sim.branches = wvd
        del r.branches["b"]
        del b
        with lock:
            gc.collect()
        return wvd["b"].calculate("salary", period).copy()

    t2.add_variable(_make_month_variable("f_gd_r49", "FGDR49", fn2))
    s2 = Simulation(tax_benefit_system=t2, situation=SITUATION)
    sys.unraisablehook = lambda args: unraisables.append(args.exc_value)
    try:
        np.testing.assert_array_equal(s2.calculate("f_gd_r49", p), exp52)
    finally:
        sys.unraisablehook = orig_hook
    assert not unraisables


def test_r49_forwarding_chainmap_dict_property_preserves_weak_registrations():
    """Verify ChainMap subclass with forwarding __dict__ property retains weak refs."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for mode in ("manual", "temp"):
        calls = 0

        def _get_dict(self: Any) -> Any:
            nonlocal calls
            calls += 1
            return collections.ChainMap.__dict__["__dict__"].__get__(
                self, collections.ChainMap
            )

        fwd_cm: Any = type(
            "FwdDictCMR49", (collections.ChainMap,), {"__dict__": property(_get_dict)}
        )
        t = CountryTaxBenefitSystem()

        def fn(
            person: Any,
            period: Any,
            _p: Any,
            m: str = mode,
            tbs: Any = t,
            c: Any = fwd_cm,
        ):
            r: Any = person.simulation
            other: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
            if m == "manual":
                b = r.get_branch("b")
                b.set_input("salary", period, [5200, 2500])
                b.calculate("salary", period)
                wvd: Any = weakref.WeakValueDictionary({"b": b})
                other.branches = c(wvd)
                del r.branches["b"]
                del b
                gc.collect()
                return wvd["b"].calculate("salary", period).copy()
            with r.temporary_branch("b") as b:
                b.set_input("salary", period, [5200, 2500])
                b.calculate("salary", period)
                wvd = weakref.WeakValueDictionary({"b": b})
                other.branches = c(wvd)
            del b
            gc.collect()
            return wvd["b"].calculate("salary", period).copy()

        t.add_variable(_make_month_variable("f_fcm_r49", "FFCMR49", fn))
        s = Simulation(tax_benefit_system=t, situation=SITUATION)
        np.testing.assert_array_equal(s.calculate("f_fcm_r49", p), exp52)
        assert calls == 0


def _build_ud_variant(variant: str, wvd: Any, guarded_prop: Any) -> tuple[Any, Any]:
    if variant == "getattr_cls":
        attr_name = "_data"
        cls: Any = type(
            "U1R49",
            (collections.UserDict,),
            {
                "_data": wvd,
                "__init__": lambda _self: None,
                "data": property(lambda self: getattr(self.__class__, attr_name)),
            },
        )
        return cls(), None
    if variant == "cls_config_get":
        cls = type(
            "U2R49",
            (collections.UserDict,),
            {
                "_config": {"data": wvd},
                "__init__": lambda _self: None,
                "data": property(lambda self: self._config.get("data")),
            },
        )
        return cls(), None
    if variant == "module_global":
        globals()["_MOD_WEAK_REG"] = wvd
        cls = type(
            "U3R49",
            (collections.UserDict,),
            {
                "__init__": lambda _self: None,
                "data": property(lambda _self: _MOD_WEAK_REG),
            },
        )
        return cls(), None
    if variant == "guarded_prop":
        cls = type(
            "U4R49",
            (collections.UserDict,),
            {
                "_data": wvd,
                "__init__": lambda _self: None,
                "data": guarded_prop(lambda self: self._data),
            },
        )
        return cls(), None
    cls = type(
        "U5R49",
        (collections.UserDict,),
        {
            "_data": wvd,
            "__init__": lambda _self: None,
            "data": property(lambda self: self.__class__._data),
        },
    )
    kept = cls()
    return weakref.proxy(kept), kept


def test_r49_userdict_getters_guarded_property_and_proxied_class_backed_ud():
    """Verify UserDict getter variants, guarded property subclass, and proxied UD."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    def _raise_fget(_self: Any) -> Any:
        msg = "guarded fget"
        raise RuntimeError(msg)

    guarded_prop: Any = type(
        "GuardedPropR49", (property,), {"fget": property(_raise_fget)}
    )

    try:
        for variant in (
            "getattr_cls",
            "cls_config_get",
            "module_global",
            "guarded_prop",
            "proxied_cls_ud",
        ):
            for mode in ("manual", "temp"):
                t = CountryTaxBenefitSystem()

                def fn(
                    person: Any,
                    period: Any,
                    _p: Any,
                    v: str = variant,
                    m: str = mode,
                    tbs: Any = t,
                ):
                    r: Any = person.simulation
                    other: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
                    if m == "manual":
                        b = r.get_branch("b")
                        b.set_input("salary", period, [5200, 2500])
                        b.calculate("salary", period)
                        wvd: Any = weakref.WeakValueDictionary({"b": b})
                        other.branches, kept = _build_ud_variant(v, wvd, guarded_prop)
                        del r.branches["b"]
                        del b
                        gc.collect()
                        _ = kept
                        return wvd["b"].calculate("salary", period).copy()
                    with r.temporary_branch("b") as b:
                        b.set_input("salary", period, [5200, 2500])
                        b.calculate("salary", period)
                        wvd = weakref.WeakValueDictionary({"b": b})
                        other.branches, kept = _build_ud_variant(v, wvd, guarded_prop)
                    del b
                    gc.collect()
                    _ = kept
                    return wvd["b"].calculate("salary", period).copy()

                t.add_variable(_make_month_variable("f_ud_r49", "FUDR49", fn))
                s = Simulation(tax_benefit_system=t, situation=SITUATION)
                np.testing.assert_array_equal(s.calculate("f_ud_r49", p), exp52)
    finally:
        globals()["_MOD_WEAK_REG"] = None


def test_r49_np_str_child_releases_temporary_subtrees():
    """Verify np.str_ child names do not pin discarded temporary subtrees."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    tracked: list[weakref.ref[Any]] = []

    def fn(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(6):
            with (
                r.temporary_branch(f"p{i}") as pb,
                pb.temporary_branch(np.str_("child")) as cb,
            ):
                cb.calculate("salary", period)
                tracked.append(weakref.ref(pb))
                tracked.append(weakref.ref(cb))
            del pb, cb
            gc.collect()
        return person("salary", period)

    t.add_variable(_make_month_variable("f_np_r49", "FNPR49", fn))
    Simulation(tax_benefit_system=t, situation=SITUATION).calculate("f_np_r49", p)
    assert sum(1 for ref in tracked if ref() is not None) == 0


def test_r49_frozen_unrelated_proxied_wvd_releases_temporary_branches():
    """Verify frozen unrelated proxied WVD does not retain temporary branches."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    wvd: Any = weakref.WeakValueDictionary()
    other: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
    other.branches = weakref.proxy(wvd)
    gc.collect()
    gc.freeze()
    try:
        tracked: list[weakref.ref[Any]] = []

        def fn(person: Any, period: Any, _p: Any):
            r: Any = person.simulation
            for i in range(3):
                with r.temporary_branch(f"t{i}") as tb:
                    arr = tb.calculate("salary", period)
                    tracked.append(weakref.ref(tb))
                    tracked.append(weakref.ref(arr))
                del tb, arr
                gc.collect()
            return person("salary", period)

        t.add_variable(_make_month_variable("f_frz_r49", "FFRZR49", fn))
        Simulation(tax_benefit_system=t, situation=SITUATION).calculate("f_frz_r49", p)
        assert sum(1 for ref in tracked if ref() is not None) == 0
    finally:
        gc.unfreeze()


def test_r49_setdefault_dynamic_getter_retains_zero_history():
    """Verify dynamic branches getter using setdefault does not retain history."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    sd_cls: Any = type(
        "SetDefaultSimR49",
        (Simulation,),
        {
            "branches": property(
                lambda self: self.__dict__.setdefault("_branches", {}),
                lambda self, val: self.__dict__.__setitem__("_branches", val),
            )
        },
    )
    other: Any = sd_cls(tax_benefit_system=t, situation=SITUATION)
    tracked: list[weakref.ref[Any]] = []

    def fn(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        other.history = []
        for i in range(3):
            with r.temporary_branch(f"s{i}") as tb:
                tb.calculate("salary", period)
                tracked.append(weakref.ref(tb))
                other.history.append(weakref.ref(tb))
            del tb
            gc.collect()
        return person("salary", period)

    t.add_variable(_make_month_variable("f_sd_r49", "FSDR49", fn))
    Simulation(tax_benefit_system=t, situation=SITUATION).calculate("f_sd_r49", p)
    assert sum(1 for ref in tracked if ref() is not None) == 0


def test_r49_non_weakrefable_slotted_standin_deduplicates_registrations():
    """Verify repeated reads of a slotted stand-in deduplicate frame registrations."""
    p = _test_period()

    class SlottedStandIn:
        __slots__ = (
            "_calculation_counts",
            "_fast_cache",
            "_input_epoch",
            "branch_name",
            "branches",
            "default_calculation_period",
            "parent_branch",
            "populations",
            "read_only",
            "trace",
        )

        def __init__(self, parent: Any) -> None:
            self.parent_branch = parent
            self.branch_name = "slotted"
            self.branches: dict[str, Any] = {}
            self._input_epoch = 0
            self.read_only = False
            self._fast_cache = {("salary", p): np.array([1.0])}
            self._calculation_counts = None
            self.trace = False
            self.default_calculation_period = None
            self.populations: dict[str, Any] = {}

        def _share_store_history_with_caller(self) -> None:
            pass

    ctbs = CountryTaxBenefitSystem()
    root: Any = Simulation(tax_benefit_system=ctbs, situation=SITUATION)
    standin: Any = SlottedStandIn(root)
    root.branches["slotted"] = standin
    with sim_mod._Frame(root) as frame:
        for _ in range(500):
            Simulation.calculate(standin, "salary", p)
        assert len(frame.registrations) == 1
        assert len(frame.reads) == 1
