"""R49 tests for subclass fast-path, guarded ChainMap/property, and proxy GC."""

from __future__ import annotations

import abc
import collections
import collections.abc
import enum
import gc
import operator
import sys
import types
import weakref
from threading import Lock
from typing import Any

import numpy as np

import policyengine_core.simulations.simulation as sim_mod
from policyengine_core.simulations import Simulation
from tests.core.test_branch_registry_gc_edges import _DictWeakMap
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


def test_r51_frozen_proxied_weak_registries():
    """Verify frozen proxied weak registries retain aliases across manual and temp."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for kind in (
        "dict_weak_manual",
        "dict_weak_temp",
        "ud_proxy_manual",
        "ud_proxy_temp",
    ):
        t = CountryTaxBenefitSystem()
        other: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
        backing: Any = (
            _DictWeakMap() if kind.startswith("dict_weak") else collections.UserDict()
        )
        other.branches = weakref.proxy(backing)
        gc.collect()
        gc.freeze()
        try:

            def fn(
                person: Any,
                period: Any,
                _p: Any,
                k: str = kind,
                bk: Any = backing,
                oth: Any = other,
            ):
                r: Any = person.simulation
                if k.endswith("manual"):
                    b = r.get_branch("b")
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    bk["alias"] = b if k.startswith("dict_weak") else weakref.proxy(b)
                    del r.branches["b"], b
                    gc.collect()
                    return oth.get_branch("alias").calculate("salary", period).copy()
                with r.temporary_branch("b") as b:
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    bk["alias"] = b if k.startswith("dict_weak") else weakref.proxy(b)
                del b
                gc.collect()
                return oth.get_branch("alias").calculate("salary", period).copy()

            t.add_variable(_make_month_variable("f_frz_r51", "FFRZR51", fn))
            res = Simulation(tax_benefit_system=t, situation=SITUATION).calculate(
                "f_frz_r51", p
            )
            np.testing.assert_array_equal(res, exp52)
        finally:
            gc.unfreeze()


def test_r51_frozen_unrelated_proxy_with_finalize_releases():
    """Verify frozen unrelated proxy does not retain weakref.finalize temp branches."""
    p = _test_period()
    t_fin = CountryTaxBenefitSystem()
    unrel_wvd: Any = weakref.WeakValueDictionary()
    other_frz: Any = Simulation(tax_benefit_system=t_fin, situation=SITUATION)
    other_frz.branches = weakref.proxy(unrel_wvd)
    gc.collect()
    gc.freeze()
    try:
        tracked: list[weakref.ref[Any]] = []
        finalized: list[int] = []

        def fn_fin(person: Any, period: Any, _p: Any):
            r: Any = person.simulation
            for i in range(3):
                with r.temporary_branch(f"t{i}") as tb:
                    arr = tb.calculate("salary", period)
                    weakref.finalize(tb, finalized.append, i)
                    tracked.extend([weakref.ref(tb), weakref.ref(arr)])
                del tb, arr
                gc.collect()
            return person("salary", period)

        t_fin.add_variable(_make_month_variable("f_fin_r51", "FFINR51", fn_fin))
        Simulation(tax_benefit_system=t_fin, situation=SITUATION).calculate(
            "f_fin_r51", p
        )
        assert sum(1 for ref in tracked if ref() is not None) == 0
        assert finalized == [0, 1, 2]
    finally:
        gc.unfreeze()


def _attach_r51_ud_variant(other: Any, wvd: Any, variant: str) -> Any:
    if variant == "cm6_vars":
        cm: Any = wvd
        for _ in range(6):
            cm = collections.ChainMap(cm)
            _ = vars(cm)
        other.branches = weakref.proxy(cm)
        return cm
    if variant == "type_getattr":
        attr_name = "_data"
        ud_cls: Any = type(
            "TypeGetAttrUDR51",
            (collections.UserDict,),
            {
                "_data": wvd,
                "__init__": lambda self: None,
                "data": property(lambda self: getattr(type(self), attr_name)),
            },
        )
        other.branches = ud_cls()
        return None
    if variant == "attrgetter":
        ud_cls = type(
            "AttrGetterUDR51",
            (collections.UserDict,),
            {
                "_data": wvd,
                "__init__": lambda self: None,
                "data": property(operator.attrgetter("_data")),
            },
        )
        other.branches = ud_cls()
        return None
    if variant == "proxied_default":
        prop = property(lambda self, data=wvd: data)
    elif variant == "proxied_closure":
        prop = property(lambda self: wvd)
    else:
        globals()["_MOD_WEAK_REG"] = wvd
        prop = property(lambda self: _MOD_WEAK_REG)
    ud_cls = type(
        "ProxiedUDR51",
        (collections.UserDict,),
        {"__init__": lambda self: None, "data": prop},
    )
    ud = ud_cls()
    other.branches = weakref.proxy(ud)
    return ud


def test_r51_deep_chainmap_ud_getters_and_proxied_ud_variants():
    """Verify deep ChainMaps, attrgetter/type(self) getters, and proxied UD getters."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for variant in (
        "cm6_vars",
        "type_getattr",
        "attrgetter",
        "proxied_default",
        "proxied_closure",
        "proxied_global",
    ):
        for mode in ("manual", "temp"):
            t = CountryTaxBenefitSystem()
            try:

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
                        kept = _attach_r51_ud_variant(other, wvd, v)
                        del r.branches["b"], b
                        gc.collect()
                        _ = kept
                        return other.get_branch("b").calculate("salary", period).copy()
                    with r.temporary_branch("b") as b:
                        b.set_input("salary", period, [5200, 2500])
                        b.calculate("salary", period)
                        wvd = weakref.WeakValueDictionary({"b": b})
                        kept = _attach_r51_ud_variant(other, wvd, v)
                    del b
                    gc.collect()
                    _ = kept
                    return other.get_branch("b").calculate("salary", period).copy()

                t.add_variable(_make_month_variable("f_var_r51", "FVARR51", fn))
                res = Simulation(tax_benefit_system=t, situation=SITUATION).calculate(
                    "f_var_r51", p
                )
                np.testing.assert_array_equal(res, exp52)
            finally:
                globals()["_MOD_WEAK_REG"] = None


def test_r51_unhashable_meta_proxied_ud():
    """Verify unhashable metaclass subclasses do not raise TypeError in proxy walk."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)
    unhashable_meta: Any = type("UnhashableMeta", (abc.ABCMeta,), {"__hash__": None})

    for mode in ("manual", "temp"):
        t = CountryTaxBenefitSystem()

        def fn_uh(person: Any, period: Any, _p: Any, m: str = mode, tbs: Any = t):
            r: Any = person.simulation
            other: Any = Simulation(tax_benefit_system=tbs, situation=SITUATION)
            if m == "manual":
                b = r.get_branch("b")
                b.set_input("salary", period, [5200, 2500])
                b.calculate("salary", period)
                wvd: Any = weakref.WeakValueDictionary({"b": b})
                ud = unhashable_meta(
                    "UHUDR51",
                    (collections.UserDict,),
                    {
                        "_data": wvd,
                        "__init__": lambda self: None,
                        "data": property(lambda self: self.__class__._data),
                    },
                )()
                other.branches = weakref.proxy(ud)
                del r.branches["b"], b
                gc.collect()
                _ = ud
                return other.get_branch("b").calculate("salary", period).copy()
            with r.temporary_branch("b") as b:
                b.set_input("salary", period, [5200, 2500])
                b.calculate("salary", period)
                wvd = weakref.WeakValueDictionary({"b": b})
                ud = unhashable_meta(
                    "UHUDR51",
                    (collections.UserDict,),
                    {
                        "_data": wvd,
                        "__init__": lambda self: None,
                        "data": property(lambda self: self.__class__._data),
                    },
                )()
                other.branches = weakref.proxy(ud)
            del b
            gc.collect()
            _ = ud
            assert "b" not in r.branches
            return other.get_branch("b").calculate("salary", period).copy()

        t.add_variable(_make_month_variable("f_uh_r51", "FUHR51", fn_uh))
        np.testing.assert_array_equal(
            Simulation(tax_benefit_system=t, situation=SITUATION).calculate(
                "f_uh_r51", p
            ),
            exp52,
        )


def _assert_unlocked(glock: Lock, msg: str) -> None:
    if not glock.acquire(blocking=False):
        raise RuntimeError(msg)
    glock.release()


def test_r51_guarded_weakref_str_key_and_guarded_dict():
    """Verify guarded weakref overrides, guarded str keys, and exact-Sim GuardedDict."""
    p = _test_period()
    exp_it = np.array([600.0, 375.0], np.float32)
    glock = Lock()

    def _guarded_cb(_self: Any) -> Any:
        _assert_unlocked(glock, "guarded __callback__ invoked")
        return None

    guarded_cb_ref: Any = type(
        "GuardedCBRef", (weakref.ref,), {"__callback__": property(_guarded_cb)}
    )

    class GuardedCallRef(weakref.ref):
        def __call__(self) -> Any:
            _assert_unlocked(glock, "guarded __call__ invoked")
            return super().__call__()

    class GuardedStr(str):
        __slots__ = ()

        def __hash__(self) -> int:
            _assert_unlocked(glock, "guarded str __hash__ invoked")
            return super().__hash__()

    class FwdDict(dict):
        def __getitem__(self, key: Any) -> Any:
            return super().__getitem__(key)

    class GuardedDict(dict):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            _assert_unlocked(glock, "GuardedDict.get invoked")
            return super().get(*args, **kwargs)

    t_g = CountryTaxBenefitSystem()
    unrel_wvd: Any = weakref.WeakValueDictionary()
    other_p: Any = Simulation(tax_benefit_system=t_g, situation=SITUATION)
    other_p.branches = weakref.proxy(unrel_wvd)
    fd_map = FwdDict()
    fd_map.__dict__[GuardedStr("x")] = 123
    other_d: Any = Simulation(tax_benefit_system=t_g, situation=SITUATION)
    other_d.branches = fd_map

    def fn_guarded(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        gcall = GuardedCallRef(other_p)

        def _cb(_wr: Any, _ref: Any = gcall) -> None:
            return None

        with glock:
            with r.temporary_branch("b") as b:
                b.calculate("salary", period)
                obs1 = guarded_cb_ref(b)
                obs2 = weakref.ref(b, _cb)
                _ = (obs1, obs2)
            assert "b" not in r.branches
        return person("salary", period)

    t_g.add_variable(_make_month_variable("f_gd_r51", "FGDR51", fn_guarded))
    Simulation(tax_benefit_system=t_g, situation=SITUATION).calculate("f_gd_r51", p)

    root_gd = Simulation(tax_benefit_system=t_g, situation=SITUATION)
    b_gd = root_gd.get_branch("b")
    b_gd.calculate("income_tax", p)
    b_gd.__dict__ = GuardedDict(b_gd.__dict__)
    with glock, sim_mod._Frame(root_gd):
        np.testing.assert_array_equal(b_gd.calculate("income_tax", p), exp_it)


def test_r51_str_subclasses_and_vars_getter():
    """Verify plain str subclasses (including StrEnum) and vars(self) branch getter."""
    p = _test_period()

    class Name(str):
        __slots__ = ()

    class ChildEnum(enum.StrEnum):
        CHILD = "child"

    for key_obj in (Name("child"), ChildEnum.CHILD):
        tracked: list[weakref.ref[Any]] = []
        t_sub = CountryTaxBenefitSystem()

        def fn_sub(
            person: Any,
            period: Any,
            _p: Any,
            ko: Any = key_obj,
            tr: list[weakref.ref[Any]] = tracked,
        ):
            r: Any = person.simulation
            for i in range(6):
                with r.temporary_branch(f"p{i}") as pb:
                    cb = pb.get_branch(ko)
                    arr = cb.calculate("salary", period)
                    tr.extend([weakref.ref(pb), weakref.ref(cb), weakref.ref(arr)])
                del pb, cb, arr
                gc.collect()
            return person("salary", period)

        t_sub.add_variable(_make_month_variable("f_sub_r51", "FSUBR51", fn_sub))
        Simulation(tax_benefit_system=t_sub, situation=SITUATION).calculate(
            "f_sub_r51", p
        )
        assert sum(1 for ref in tracked if ref() is not None) == 0

    vars_cls: Any = type(
        "VarsSimR51",
        (Simulation,),
        {
            "branches": property(
                lambda self: vars(self)["_branches"],
                lambda self, val: self.__dict__.__setitem__("_branches", val),
            )
        },
    )
    t_v = CountryTaxBenefitSystem()
    other_v: Any = vars_cls(tax_benefit_system=t_v, situation=SITUATION)
    tracked_v: list[weakref.ref[Any]] = []

    def fn_vars(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        other_v.history = []
        for i in range(3):
            with r.temporary_branch(f"v{i}") as tb:
                arr = tb.calculate("salary", period)
                tracked_v.extend([weakref.ref(tb), weakref.ref(arr)])
                other_v.history.append(weakref.ref(tb))
            del tb, arr
            gc.collect()
        return person("salary", period)

    t_v.add_variable(_make_month_variable("f_v_r51", "FVR51", fn_vars))
    Simulation(tax_benefit_system=t_v, situation=SITUATION).calculate("f_v_r51", p)
    assert sum(1 for ref in tracked_v if ref() is not None) == 0


def test_r51_nested_and_observed_cache_hits():
    """Verify nested and observed plain-branch reads hit the zero-scan fast path."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    gc.collect()

    root = Simulation(tax_benefit_system=t, situation=SITUATION)
    c = root.get_branch("c")
    d = c.get_branch("child")
    c.calculate("income_tax", p)
    d.calculate("income_tax", p)

    def _assert_fast(frame_sim: Any, target_sim: Any) -> None:
        counts = {"exotic": 0, "attr": 0}
        orig_ex = sim_mod._is_exotic_branch
        orig_at = sim_mod._static_class_attr

        def _cex(*args: Any, **kwargs: Any) -> bool:
            counts["exotic"] += 1
            return orig_ex(*args, **kwargs)

        def _cat(*args: Any, **kwargs: Any) -> Any:
            counts["attr"] += 1
            return orig_at(*args, **kwargs)

        with sim_mod._Frame(frame_sim):
            sim_mod._is_exotic_branch = _cex
            sim_mod._static_class_attr = _cat
            try:
                for _ in range(50):
                    target_sim.calculate("income_tax", p)
            finally:
                sim_mod._is_exotic_branch = orig_ex
                sim_mod._static_class_attr = orig_at
        assert counts["exotic"] == 0
        assert counts["attr"] == 0

    _assert_fast(c, d)
    _assert_fast(root, d)
    obs = weakref.ref(c)
    _assert_fast(root, c)
    unrel: Any = weakref.WeakValueDictionary()
    other_u: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
    other_u.branches = weakref.proxy(unrel)
    _assert_fast(root, c)
    _ = (obs, unrel, other_u)


def test_r54_ephemeral_singleton_referrer_threshold_respects_external_tuple():
    """Verify an externally held 1-tuple referrer is never skipped as ephemeral."""

    class _Target:
        pass

    target = _Target()
    wr = weakref.ref(target)
    holder = [(wr,)]
    referrers = gc.get_referrers(wr)
    try:
        matched = 0
        for ref in referrers:
            if type(ref) is tuple:
                matched += 1
                assert sim_mod._is_ephemeral_singleton_referrer(ref, wr) is False
        assert matched == 1
    finally:
        referrers.clear()
    _ = holder


def test_r55_frozen_observer_and_dynamic_ud_getters():
    """Verify frozen observer aliases and dynamic UserDict getters retain aliases."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for mode in ("manual", "temp"):
        t1 = CountryTaxBenefitSystem()
        other1: Any = Simulation(tax_benefit_system=t1, situation=SITUATION)
        bk1: Any = _DictWeakMap()
        other1.branches = weakref.proxy(bk1)
        gc.collect()
        gc.freeze()
        try:

            def fn1(
                person: Any,
                period: Any,
                _p: Any,
                m: str = mode,
                bk: Any = bk1,
                oth: Any = other1,
            ):
                r: Any = person.simulation
                obs: list[Any] = []
                if m == "manual":
                    b = r.get_branch("b")
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    bk["alias"] = b
                    obs.append(weakref.ref(b))
                    del r.branches["b"], b
                    gc.collect()
                    return oth.get_branch("alias").calculate("salary", period).copy()
                with r.temporary_branch("b") as b:
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    bk["alias"] = b
                    obs.append(weakref.ref(b))
                del b
                gc.collect()
                return oth.get_branch("alias").calculate("salary", period).copy()

            t1.add_variable(_make_month_variable("f_r55_obs", "FR55OBS", fn1))
            res1 = Simulation(tax_benefit_system=t1, situation=SITUATION).calculate(
                "f_r55_obs", p
            )
            np.testing.assert_array_equal(res1, exp52)
        finally:
            gc.unfreeze()


def test_r55_dynamic_ud_getters():
    """Verify dynamic UserDict getters retain weak branch aliases."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for variant in ("dyn_key", "getmap"):
        for mode in ("manual", "temp"):
            t3 = CountryTaxBenefitSystem()
            wvd3: Any = weakref.WeakValueDictionary()
            other3: Any = Simulation(tax_benefit_system=t3, situation=SITUATION)
            if variant == "dyn_key":
                cls3: Any = type(
                    "DynKeyUDR55",
                    (collections.UserDict,),
                    {
                        "_key": "_data",
                        "_data": wvd3,
                        "__init__": lambda _self: None,
                        "data": property(lambda self: getattr(type(self), self._key)),
                    },
                )
            else:
                cls3 = type(
                    "GetMapUDR55",
                    (collections.UserDict,),
                    {
                        "_data": wvd3,
                        "__init__": lambda _self: None,
                        "getmap": lambda self: self._data,
                        "data": property(lambda self: self.getmap()),
                    },
                )
            other3.branches = cls3()

            def fn3(
                person: Any,
                period: Any,
                _p: Any,
                m: str = mode,
                w: Any = wvd3,
                oth: Any = other3,
            ):
                r: Any = person.simulation
                if m == "manual":
                    b = r.get_branch("b")
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    w["alias"] = b
                    del r.branches["b"], b
                    gc.collect()
                    return oth.get_branch("alias").calculate("salary", period).copy()
                with r.temporary_branch("b") as b:
                    b.set_input("salary", period, [5200, 2500])
                    b.calculate("salary", period)
                    w["alias"] = b
                del b
                gc.collect()
                return oth.get_branch("alias").calculate("salary", period).copy()

            t3.add_variable(_make_month_variable("f_r55_ud", "FR55UD", fn3))
            res3 = Simulation(tax_benefit_system=t3, situation=SITUATION).calculate(
                "f_r55_ud", p
            )
            np.testing.assert_array_equal(res3, exp52)


def test_r55_frozen_local_proxied_history_and_guarded_exit():
    """Verify frozen local observers, proxied UD history, and guarded dict cleanup."""
    p = _test_period()

    t4 = CountryTaxBenefitSystem()
    unrel4: Any = weakref.WeakValueDictionary()
    other4: Any = Simulation(tax_benefit_system=t4, situation=SITUATION)
    other4.branches = weakref.proxy(unrel4)
    gc.collect()
    gc.freeze()
    try:
        arr_refs4: list[weakref.ref[Any]] = []

        def fn4(person: Any, period: Any, _p: Any):
            r: Any = person.simulation
            for i in range(3):
                with r.temporary_branch(f"t{i}") as tb:
                    arr = tb.calculate("salary", period)
                    local = weakref.ref(tb)
                    arr_refs4.append(weakref.ref(arr))
                del tb, arr, local
                gc.collect()
            return person("salary", period)

        t4.add_variable(_make_month_variable("f_r55_loc", "FR55LOC", fn4))
        Simulation(tax_benefit_system=t4, situation=SITUATION).calculate("f_r55_loc", p)
        assert sum(1 for ref in arr_refs4 if ref() is not None) == 0
    finally:
        gc.unfreeze()

    t5 = CountryTaxBenefitSystem()
    ud5: Any = collections.UserDict()
    ud5.history = []
    other5: Any = Simulation(tax_benefit_system=t5, situation=SITUATION)
    other5.branches = weakref.proxy(ud5)
    tracked5: list[weakref.ref[Any]] = []

    def fn5(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(3):
            with r.temporary_branch(f"t{i}") as tb:
                arr = tb.calculate("salary", period)
                ud5.history.append(weakref.ref(tb))
                tracked5.extend([weakref.ref(tb), weakref.ref(arr)])
            del tb, arr
            gc.collect()
        return person("salary", period)

    t5.add_variable(_make_month_variable("f_r55_hist", "FR55HIST", fn5))
    Simulation(tax_benefit_system=t5, situation=SITUATION).calculate("f_r55_hist", p)
    assert sum(1 for ref in tracked5 if ref() is not None) == 0


def test_r55_guarded_exit_and_transient_alias_release():
    """Verify guarded instance dicts and removed transient aliases release cleanly."""
    p = _test_period()
    lock6 = Lock()

    class _GuardedDictR55(dict):
        def get(self, key: Any, default: Any = None) -> Any:
            if lock6.locked():
                msg = "locked get"
                raise RuntimeError(msg)
            return dict.get(self, key, default)

    t6 = CountryTaxBenefitSystem()
    root6 = Simulation(tax_benefit_system=t6, situation=SITUATION)
    with sim_mod._Frame(root6), lock6, root6.temporary_branch("g") as bg:
        bg.calculate("salary", p)
        bg.__dict__ = _GuardedDictR55(bg.__dict__)
        bg_any: Any = bg
        bg_any.branches = weakref.WeakValueDictionary()

    t_tr = CountryTaxBenefitSystem()
    other_tr: Any = Simulation(tax_benefit_system=t_tr, situation=SITUATION)
    tracked_tr: list[weakref.ref[Any]] = []

    def fn_tr(person: Any, period: Any, _p: Any):
        r: Any = person.simulation
        for i in range(3):
            with r.temporary_branch(f"tr{i}") as tb:
                other_tr.branches["aux"] = weakref.proxy(tb)
                arr = tb.calculate("salary", period)
                del other_tr.branches["aux"]
                tracked_tr.extend([weakref.ref(tb), weakref.ref(arr)])
            del tb, arr
            gc.collect()
        return person("salary", period)

    t_tr.add_variable(_make_month_variable("f_r55_tr", "FR55TR", fn_tr))
    Simulation(tax_benefit_system=t_tr, situation=SITUATION).calculate("f_r55_tr", p)
    assert sum(1 for ref in tracked_tr if ref() is not None) == 0


def test_r55_parent_and_sibling_cached_reads_use_fast_path():
    """Verify parent and sibling cached reads hit the zero-scan fast path."""
    p = _test_period()
    t = CountryTaxBenefitSystem()
    root = Simulation(tax_benefit_system=t, situation=SITUATION)
    s1 = root.get_branch("s1")
    s2 = root.get_branch("s2")
    root.calculate("income_tax", p)
    s1.calculate("income_tax", p)
    s2.calculate("income_tax", p)

    def _assert_zero_slow(frame_sim: Any, target_sim: Any) -> None:
        counts = {"exotic": 0, "referrers": 0}
        orig_ex = sim_mod._is_exotic_branch
        orig_rr = gc.get_referrers

        def _cex(*args: Any, **kwargs: Any) -> bool:
            counts["exotic"] += 1
            return orig_ex(*args, **kwargs)

        def _crr(*args: Any, **kwargs: Any) -> Any:
            counts["referrers"] += 1
            return orig_rr(*args, **kwargs)

        with sim_mod._Frame(frame_sim):
            sim_mod._is_exotic_branch = _cex
            gc.get_referrers = _crr
            try:
                for _ in range(50):
                    target_sim.calculate("income_tax", p)
            finally:
                sim_mod._is_exotic_branch = orig_ex
                gc.get_referrers = orig_rr
        assert counts["exotic"] == 0
        assert counts["referrers"] == 0

    _assert_zero_slow(s1, root)
    _assert_zero_slow(s1, s2)
    obs = weakref.ref(s2)
    unrel: Any = weakref.WeakValueDictionary()
    other_u: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
    other_u.branches = weakref.proxy(unrel)
    _assert_zero_slow(s1, s2)
    _ = (obs, unrel, other_u)


_R56_GLOBAL_WVD: dict[str, Any] = {}


class _R56CustomMapping(collections.abc.Mapping[Any, Any]):
    def __init__(self, m: Any) -> None:
        self._m = m

    def __getitem__(self, k: Any) -> Any:
        return self._m[k]

    def __iter__(self) -> Any:
        return iter(self._m)

    def __len__(self) -> int:
        return len(self._m)


class _R56SubChainMap(collections.ChainMap[Any, Any]):
    def __init__(self, alt: Any) -> None:
        super().__init__()
        self._alt = alt

    def __getitem__(self, key: Any) -> Any:
        return self._alt[key]

    def __contains__(self, key: object) -> bool:
        return key in self._alt

    def get(self, key: Any, default: Any = None) -> Any:
        return self._alt.get(key, default)


def _r56_get_global_wvd(_self: Any) -> Any:
    return _R56_GLOBAL_WVD["cur"]


_R56GlobalHelperUD: Any = type(
    "_R56GlobalHelperUD",
    (collections.UserDict,),
    {
        "__init__": lambda self: None,
        "getmap": _r56_get_global_wvd,
        "data": property(lambda self: self.getmap()),
    },
)


def _build_r56_registry(variant: str, wvd: Any) -> tuple[Any, Any]:
    if variant == "mappingproxy":
        mp: Any = types.MappingProxyType(wvd)
        cm: Any = collections.ChainMap({}, mp)
        return cm, weakref.proxy(cm)
    if variant == "custom_mapping":
        custom: Any = _R56CustomMapping(wvd)
        cm = collections.ChainMap({}, custom)
        return cm, weakref.proxy(cm)
    if variant == "userlist_maps":
        cm = collections.ChainMap(wvd)
        cm.maps = collections.UserList([{}, wvd])
        return cm, weakref.proxy(cm)
    if variant == "sub_cm_getitem":
        cm = _R56SubChainMap(wvd)
        return cm, weakref.proxy(cm)
    _R56_GLOBAL_WVD["cur"] = wvd
    cm = _R56GlobalHelperUD()
    return cm, cm


def test_r56_proxied_chainmap_and_global_helper_userdict():
    """Verify proxied ChainMap variants and global UserDict helpers retain branches."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    for variant in (
        "mappingproxy",
        "custom_mapping",
        "userlist_maps",
        "sub_cm_getitem",
        "global_helper_ud",
    ):
        t = CountryTaxBenefitSystem()
        other: Any = Simulation(tax_benefit_system=t, situation=SITUATION)
        holder: list[Any] = []

        def fn(
            person: Any,
            period: Any,
            _p: Any,
            v: str = variant,
            h: list[Any] = holder,
            oth: Any = other,
        ):
            r: Any = person.simulation
            b = r.get_branch("b")
            wvd: Any = weakref.WeakValueDictionary({"b": b})
            cm, reg = _build_r56_registry(v, wvd)
            oth.branches = reg
            h.append(cm)
            del r.branches["b"], b
            gc.collect()
            return oth.get_branch("b").calculate("salary", period).copy()

        t.add_variable(
            _make_month_variable(f"fn_r56_{variant}", f"FNR56_{variant}", fn)
        )
        s = Simulation(tax_benefit_system=t, situation=SITUATION)
        s.get_branch("b").set_input("salary", p, [5200, 2500])
        np.testing.assert_array_equal(s.calculate(f"fn_r56_{variant}", p), exp52)
    _R56_GLOBAL_WVD.clear()


_R57_GLOBAL_REG: Any = weakref.WeakValueDictionary()
entries: list[Any] = []


class _R57GlobalGetitemUD(collections.UserDict):
    def __getitem__(self, key: Any) -> Any:
        return _R57_GLOBAL_REG[key]

    def __contains__(self, key: object) -> bool:
        return key in _R57_GLOBAL_REG

    def __setitem__(self, key: Any, value: Any) -> None:
        _R57_GLOBAL_REG[key] = value


class _R57ByMissingUD(collections.UserDict):
    def __init__(self) -> None:
        super().__init__()
        self.alt: Any = weakref.WeakValueDictionary()

    def __missing__(self, key: Any) -> Any:
        return self.alt[key]

    def __contains__(self, key: object) -> bool:
        return key in self.alt


class _R57LoggingUD(collections.UserDict):
    def __init__(self) -> None:
        super().__init__()
        self.history: list[Any] = []

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(key)


_AnyUserDict: Any = collections.UserDict


class _R57ForwardAttrUD(_AnyUserDict):
    def __init__(self) -> None:
        self.entries: dict[Any, Any] = {}

    def getmap(self) -> dict[Any, Any]:
        return self.entries

    @property
    def data(self) -> Any:
        return self.getmap()


class _R57GuardedSim(Simulation):
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        msg = "unexpected equality"
        raise RuntimeError(msg)


def _r57_temp_branch_result(other: Any, dest: Any) -> Any:
    p = _test_period()
    s = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    with sim_mod._Frame(s):
        with s.temporary_branch("b") as b:
            b.set_input("salary", p, [5200, 2500])
            dest["alias"] = b
        del b
        gc.collect()
        return other.get_branch("alias").calculate("salary", p).copy()


def _r57_temp_branch_alive(log: list[Any]) -> bool:
    p = _test_period()
    s = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    ar: weakref.ref[Any] | None = None
    with sim_mod._Frame(s):
        with s.temporary_branch("b") as b:
            arr = b.calculate("salary", p)
            log.append(weakref.ref(b))
            ar = weakref.ref(arr)
        del b, arr
        gc.collect()
    return ar is not None and ar() is not None


def test_r57_frozen_chainmap_dunder_globals_missing_and_rename():
    """Verify frozen ChainMap, dunder globals, __missing__, and branch rename."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    # P1 #1: frozen proxied ChainMap with newly allocated maps list
    other_cm: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    cm = collections.ChainMap()
    other_cm.branches = weakref.proxy(cm)
    gc.collect()
    gc.freeze()
    try:
        cm.maps = [weakref.WeakValueDictionary()]
        np.testing.assert_array_equal(_r57_temp_branch_result(other_cm, cm), exp52)
    finally:
        gc.unfreeze()

    # P1 #2: overridden __getitem__ reading module global weak registry
    _R57_GLOBAL_REG.clear()
    other_g: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_g.branches = _R57GlobalGetitemUD()
    np.testing.assert_array_equal(
        _r57_temp_branch_result(other_g, other_g.branches), exp52
    )
    _R57_GLOBAL_REG.clear()

    # P1 #3: inherited UserDict.__getitem__ delegating to __missing__
    other_m: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_m.branches = _R57ByMissingUD()
    np.testing.assert_array_equal(
        _r57_temp_branch_result(other_m, other_m.branches.alt), exp52
    )

    # P1 #4: renaming a cached branch while keeping old alias invalidates cache
    s = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    a, other = s.get_branch("a"), s.get_branch("other")
    other.set_input("salary", p, [100.0, 200.0])
    a.calculate("income_tax", p)
    with sim_mod._Frame(s), sim_mod._Frame(s, stale_parent=True) as f:
        a.calculate("income_tax", p)
        a.branch_name = "b"
        s.branches["b"] = a
        f.remember("value", p, s.branches["b"].calculate("income_tax", p))
        s.branches["b"] = other
        assert f.recall("value", p) is None


def test_r57_no_false_retention_or_custom_eq_on_proxies_and_subclasses():
    """Verify f_locals release, frozen observer, proxied spare, logging/attr, and eq."""
    p = _test_period()

    # P1 #5: reading f_locals on 3.11/3.12 does not retain deleted temporary branches
    other_l: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    w_l: Any = weakref.WeakValueDictionary()
    other_l.branches = weakref.proxy(w_l)
    s_l = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    gc.freeze()
    try:
        with s_l.temporary_branch("b") as b:
            arr = b.calculate("salary", p)
            br, ar = weakref.ref(b), weakref.ref(arr)
        del b, arr
        gc.collect()
        assert br() is None
        assert ar() is None
    finally:
        gc.unfreeze()

    # P1 #6: frozen observer list does not accumulate unrelated temporary branches
    other_f: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    w_f: Any = weakref.WeakValueDictionary()
    log_f: list[Any] = []
    other_f.branches = weakref.proxy(w_f)
    gc.collect()
    gc.freeze()
    try:
        assert not _r57_temp_branch_alive(log_f)
    finally:
        gc.unfreeze()

    # P1 #7: proxied UserDict with spare branch does not retain m.history
    other_sp: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    m_sp: Any = collections.UserDict()
    m_sp.history = []
    other_sp.branches = weakref.proxy(m_sp)
    other_sp.get_branch("spare")
    assert not _r57_temp_branch_alive(m_sp.history)

    # P1 #8: super().__getitem__ logging subclass does not retain unrelated history
    other_lg: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_lg.branches = _R57LoggingUD()
    other_lg.branches.history = []
    assert not _r57_temp_branch_alive(other_lg.branches.history)

    # P1 #9: self.entries attribute read does not pull unrelated module global
    other_fw: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_fw.branches = _R57ForwardAttrUD()
    assert not _r57_temp_branch_alive(entries)
    entries.clear()

    # P1 #10: repeated registration never calls custom Simulation.__eq__
    sg = _R57GuardedSim(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    sg.get_branch("a")
    with sim_mod._Frame(sg):
        sg.get_branch("a")
        sg.get_branch("a")
