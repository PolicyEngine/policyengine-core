"""R58 tests for TypeSensitiveStr rename, custom eq, helpers, proxies, and locals."""

from __future__ import annotations

import collections
import collections.abc
import copy
import functools
import gc
import types
import weakref
from typing import Any

import numpy as np
import pytest

from policyengine_core.simulations import Simulation
from policyengine_core.simulations import simulation as sim_mod
from policyengine_core.simulations.simulation import _Frame
from tests.core.test_temporary_branch import (
    SITUATION,
    CountryTaxBenefitSystem,
    _test_period,
)

_R58_HELPER_REG: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
_R58_CLASH_REG: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()


class _R58TypeSensitiveStr(str):
    __slots__ = ()

    def __hash__(self) -> int:
        return hash((_R58TypeSensitiveStr, str.__str__(self)))

    def __eq__(self, other: object) -> bool:
        return type(other) is _R58TypeSensitiveStr and str.__eq__(self, other)


def _r58_get_reg() -> weakref.WeakValueDictionary[str, Any]:
    return _R58_HELPER_REG


def _r58_forward_decorator(fn: Any) -> Any:
    @functools.wraps(fn)
    def _wrapped(self: Any, key: Any) -> Any:
        return fn(self, key)

    return _wrapped


class _R58ChainMissing(collections.ChainMap):
    def __init__(self) -> None:
        super().__init__()
        self.alt: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

    def __missing__(self, key: Any) -> Any:
        return self.alt[key]

    def __contains__(self, key: object) -> bool:
        return key in self.alt


class _R58HelperGetitem(collections.UserDict):
    def __getitem__(self, key: Any) -> Any:
        return _r58_get_reg()[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        _r58_get_reg()[key] = value

    def __contains__(self, key: object) -> bool:
        return key in _r58_get_reg()


class _R58WrappedGetitem(collections.UserDict):
    def __init__(self) -> None:
        super().__init__()
        self.alt: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

    @_r58_forward_decorator
    def __getitem__(self, key: Any) -> Any:
        return self.alt[key]

    def __contains__(self, key: object) -> bool:
        return key in self.alt


_R58AnyUD: Any = collections.UserDict


class _R58ClashPropUD(_R58AnyUD):
    def __init__(self) -> None:
        self._R58_CLASH_REG: dict[Any, Any] = {}

    @property
    def data(self) -> Any:
        return _R58_CLASH_REG


class _R58ClassAttrMutableMap(collections.abc.MutableMapping):
    entries: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

    def __getitem__(self, key: Any) -> Any:
        return self.entries[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.entries[key] = value

    def __delitem__(self, key: Any) -> None:
        del self.entries[key]

    def __iter__(self) -> Any:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


class _R58LoggingAppendUD(collections.UserDict):
    def __init__(self) -> None:
        super().__init__()
        self.history: list[Any] = []

    def __getitem__(self, key: Any) -> Any:
        self.history.append(key)
        return super().__getitem__(key)


class _R58GuardedSim(Simulation):
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        msg = "unexpected equality"
        raise RuntimeError(msg)


def _r58_temp_branch_result(other: Any, dest: Any) -> Any:
    p = _test_period()
    s = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    with _Frame(s):
        with s.temporary_branch("b") as b:
            b.set_input("salary", p, [5200, 2500])
            dest["alias"] = b
        del b
        gc.collect()
        return other.get_branch("alias").calculate("salary", p).copy()


def _r58_temp_branch_alive(log: list[Any]) -> bool:
    p = _test_period()
    s = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    ar: weakref.ref[Any] | None = None
    with _Frame(s):
        with s.temporary_branch("b") as b:
            arr = b.calculate("salary", p)
            log.append(weakref.ref(b))
            ar = weakref.ref(arr)
        del b, arr
        gc.collect()
    return ar is not None and ar() is not None


def test_r58_rename_eq_chainmap_helpers_clash_and_class_attrs():
    """Verify TypeSensitiveStr rename, custom eq, ChainMap missing, and helpers."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    s1 = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    a1, other1 = s1.get_branch("a"), s1.get_branch("other")
    other1.set_input("salary", p, [100.0, 200.0])
    a1.calculate("income_tax", p)
    with _Frame(s1), _Frame(s1, stale_parent=True) as f1:
        a1.calculate("income_tax", p)
        key = _R58TypeSensitiveStr("a")
        a1.branch_name = key
        s1.branches[key] = a1
        f1.remember("value", p, s1.branches[key].calculate("income_tax", p))
        s1.branches[key] = other1
        assert f1.recall("value", p) is None

    sg = _R58GuardedSim(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ag = sg.get_branch("a")
    ag.calculate("income_tax", p)
    with _Frame(sg):
        ag.calculate("income_tax", p)

    ocm: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ocm.branches = _R58ChainMissing()
    np.testing.assert_array_equal(_r58_temp_branch_result(ocm, ocm.branches.alt), exp52)

    _R58_HELPER_REG.clear()
    oh: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    oh.branches = _R58HelperGetitem()
    np.testing.assert_array_equal(_r58_temp_branch_result(oh, oh.branches), exp52)
    _R58_HELPER_REG.clear()

    ow: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ow.branches = _R58WrappedGetitem()
    np.testing.assert_array_equal(_r58_temp_branch_result(ow, ow.branches.alt), exp52)

    _R58_CLASH_REG.clear()
    oc: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    oc.branches = _R58ClashPropUD()
    np.testing.assert_array_equal(_r58_temp_branch_result(oc, _R58_CLASH_REG), exp52)
    _R58_CLASH_REG.clear()

    _R58ClassAttrMutableMap.entries.clear()
    omm: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    omm.branches = _R58ClassAttrMutableMap()
    np.testing.assert_array_equal(_r58_temp_branch_result(omm, omm.branches), exp52)
    _R58ClassAttrMutableMap.entries.clear()


def test_r58_frozen_ordereddict_and_dead_proxy_release():
    """Verify frozen observer with proxied OrderedDict and dead proxy releases."""
    ood: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    od: Any = collections.OrderedDict()
    log_od: list[Any] = []
    ood.branches = weakref.proxy(od)
    gc.collect()
    gc.freeze()
    try:
        assert not _r58_temp_branch_alive(log_od)
    finally:
        gc.unfreeze()

    od_dead: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    tmp_wvd: Any = weakref.WeakValueDictionary()
    od_dead.branches = weakref.proxy(tmp_wvd)
    del tmp_wvd
    gc.collect()
    log_dead: list[Any] = []
    gc.freeze()
    try:
        assert not _r58_temp_branch_alive(log_dead)
    finally:
        gc.unfreeze()


def test_r58_locals_cells_logging_and_class_getter():
    """Verify locals/cells cleanup, logging append, and shadowed __class__ getter."""
    p = _test_period()

    class _Opaque:
        pass

    oop: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    op_tgt = _Opaque()
    oop.branches = weakref.proxy(op_tgt)
    s_loc = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    expected_x = 1234
    expected_custom = 9876
    x = expected_x
    snapshot = locals()
    snapshot["custom"] = expected_custom
    with s_loc.temporary_branch("b") as b:
        arr = b.calculate("salary", p)

        def _use() -> tuple[Any, Any]:
            return b, arr

        assert _use()[0] is b
        br, ar = weakref.ref(b), weakref.ref(arr)
    if snapshot:
        del b, arr, _use
    gc.collect()
    assert x == expected_x
    assert snapshot["x"] == expected_x
    assert snapshot["custom"] == expected_custom
    assert br() is None
    assert ar() is None

    olg: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    olg.branches = _R58LoggingAppendUD()
    assert not _r58_temp_branch_alive(olg.branches.history)

    class_log: list[str] = []

    def _guarded_cls(_self: Any) -> Any:
        class_log.append("called")
        msg = "guarded"
        raise RuntimeError(msg)

    shadow_cls: Any = type(
        "UserDict",
        (collections.UserDict,),
        {"__class__": property(_guarded_cls)},
    )
    m_ud = shadow_cls()
    oud: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    oud.branches = weakref.proxy(m_ud)
    class_log.clear()
    _r58_temp_branch_alive([])
    assert len(class_log) == 0


_R59_AUDIT_LOG: list[Any] = []
_R59_MOD = types.ModuleType("_r59_registries")
_R59_MOD_ENTRIES: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
_R59_MOD.__dict__["entries"] = _R59_MOD_ENTRIES


class _R59AliasMixin:
    def __getattribute__(self, name: str) -> Any:
        d = object.__getattribute__(self, "__dict__")
        if name == "branch_name" and "alias" in d:
            return d["alias"]
        return super().__getattribute__(name)


class _R59AliasedSim(Simulation, _R59AliasMixin):
    pass


_R59RerouteSim: Any = type(
    "_R59RerouteSim",
    (Simulation,),
    {"branch_name": property(lambda _self: "b")},
)


class _R59StorageLogUD(collections.UserDict):
    def __init__(self) -> None:
        super().__init__()
        self.storage = types.SimpleNamespace(log=weakref.WeakValueDictionary())

    def __getitem__(self, key: Any) -> Any:
        return self.storage.log[key]

    def __contains__(self, key: object) -> bool:
        return key in self.storage.log

    def __setitem__(self, key: Any, value: Any) -> None:
        self.storage.log[key] = value


class _R59ModuleQualUD(collections.UserDict):
    def __getitem__(self, key: Any) -> Any:
        return _R59_MOD.entries[key]

    def __contains__(self, key: object) -> bool:
        return key in _R59_MOD.entries

    def __setitem__(self, key: Any, value: Any) -> None:
        _R59_MOD.entries[key] = value


class _R59DelegatingUD(collections.UserDict):
    def __init__(self) -> None:
        super().__init__()
        reg: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
        self.resolve = lambda: reg

    def __getitem__(self, key: Any) -> Any:
        return self.resolve()[key]

    def __contains__(self, key: object) -> bool:
        return key in self.resolve()

    def __setitem__(self, key: Any, value: Any) -> None:
        self.resolve()[key] = value


class _R59LazyGetattrUD(collections.UserDict):
    def __init__(self) -> None:
        self.entries: weakref.WeakValueDictionary[str, Any] = (
            weakref.WeakValueDictionary()
        )

    def __getattr__(self, name: str) -> Any:
        if name == "data":
            return self.entries
        raise AttributeError(name)


class _R59GlobalAuditUD(collections.UserDict):
    def __getitem__(self, key: Any) -> Any:
        _R59_AUDIT_LOG.append(key)
        return super().__getitem__(key)


def test_r59_mixin_reclass_and_registry_walkers():
    """Verify mixin MRO, __class__ change, storage.log, and registry helpers."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    # P1 #1: Mixin after Simulation in MRO providing dynamic branch_name
    s_mix = _R59AliasedSim(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    a_mix: Any = s_mix.get_branch("a")
    other_mix = s_mix.get_branch("other")
    other_mix.set_input("salary", p, [100.0, 200.0])
    a_mix.calculate("income_tax", p)
    with _Frame(s_mix), _Frame(s_mix, stale_parent=True) as f_mix:
        a_mix.calculate("income_tax", p)
        a_mix.alias = "b"
        s_mix.branches["b"] = a_mix
        f_mix.remember("value", p, s_mix.branches["b"].calculate("income_tax", p))
        s_mix.branches["b"] = other_mix
        assert f_mix.recall("value", p) is None

    # P1 #2: Changing simulation __class__ invalidates cached plain reads
    s_rc = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    a_rc: Any = s_rc.get_branch("a")
    other_rc = s_rc.get_branch("other")
    other_rc.set_input("salary", p, [100.0, 200.0])
    a_rc.calculate("income_tax", p)
    with _Frame(s_rc), _Frame(s_rc, stale_parent=True) as f_rc:
        a_rc.calculate("income_tax", p)
        a_rc.__class__ = _R59RerouteSim
        s_rc.branches["b"] = a_rc
        f_rc.remember("value", p, s_rc.branches["b"].calculate("income_tax", p))
        s_rc.branches["b"] = other_rc
        assert f_rc.recall("value", p) is None

    # P1 #3, #4, #5, #6: storage.log, module.entries, instance lambda, __getattr__
    for reg_cls in (
        _R59StorageLogUD,
        _R59ModuleQualUD,
        _R59DelegatingUD,
        _R59LazyGetattrUD,
    ):
        _R59_MOD_ENTRIES.clear()
        other: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        reg_inst: Any = reg_cls()
        other.branches = reg_inst
        target_reg = reg_inst.resolve() if reg_cls is _R59DelegatingUD else reg_inst
        np.testing.assert_array_equal(_r58_temp_branch_result(other, target_reg), exp52)

    # P1 #12: Module-global logging does not retain temporary branches
    _R59_AUDIT_LOG.clear()
    o_aud: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    o_aud.branches = _R59GlobalAuditUD()
    assert not _r58_temp_branch_alive(_R59_AUDIT_LOG)
    _R59_AUDIT_LOG.clear()


def test_r59_proxies_and_metaclass():
    """Verify OrderedDict proxy, shadowed dict UserDict, and raising metaclass."""
    p = _test_period()

    # P1 #7: Proxied OrderedDict with shadowed instance .values does not call it
    calls: list[int] = []
    w_od: Any = collections.OrderedDict()

    def _bad_values() -> list[Any]:
        calls.append(1)
        return []

    w_od.values = _bad_values
    other_od: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    od_proxy: Any = weakref.proxy(w_od)
    other_od.branches = od_proxy
    s_od = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    with _Frame(s_od):
        with s_od.temporary_branch("b") as b_od:
            b_od.set_input("salary", p, [5200, 2500])
            w_od["alias"] = weakref.proxy(b_od)
            assert od_proxy["alias"].calculate("salary", p).tolist() == [
                5200.0,
                2500.0,
            ]
        del b_od
        gc.collect()
        assert od_proxy["alias"].calculate("salary", p).tolist() == [
            5200.0,
            2500.0,
        ]
    assert len(calls) == 0

    # P1 #8: Same-named dict subclass shadowing UserDict on Py3.11/3.12
    class UserDict(dict):
        def __init__(self) -> None:
            super().__init__()
            self.data: dict[Any, Any] = {}
            self.alt: weakref.WeakValueDictionary[str, Any] = (
                weakref.WeakValueDictionary()
            )

        def __getitem__(self, key: Any) -> Any:
            return self.alt[key]

        def __contains__(self, key: object) -> bool:
            return key in self.alt

        def __setitem__(self, key: Any, value: Any) -> None:
            self.alt[key] = value

    other_sh: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    w_sh = UserDict()
    other_sh.branches = weakref.proxy(w_sh)
    np.testing.assert_array_equal(
        _r58_temp_branch_result(other_sh, w_sh.alt),
        np.array([5200.0, 2500.0], np.float32),
    )

    # P1 #9: Unrelated metaclass raising on __name__ does not break branch cleanup
    def _raise_name(_cls: Any) -> str:
        msg = "unrelated name"
        raise RuntimeError(msg)

    bad_meta: Any = type("_BadMeta", (type,), {"__name__": property(_raise_name)})
    unrelated: Any = bad_meta("_Unrelated", (), {})
    assert unrelated is not None
    other_mc: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    w_mc: Any = collections.UserDict()
    other_mc.branches = weakref.proxy(w_mc)
    s_mc = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    with s_mc.temporary_branch("b") as b_mc:
        br_mc = weakref.ref(b_mc)
    del b_mc
    gc.collect()
    assert "b" not in s_mc.branches
    assert br_mc() is None


def test_r59_locals_and_counter_freeze():
    """Verify aliased locals, unaliased EnumArray/box cleanup, and Counter freeze."""
    p = _test_period()
    w_cnt: Any = collections.Counter()
    other_cnt: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_cnt.branches = weakref.proxy(w_cnt)
    s_loc = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    with s_loc.temporary_branch("b") as b_in:
        arr_in = b_in.calculate("salary", p)
        br_in, ar_in = weakref.ref(b_in), weakref.ref(arr_in)
        snap_in = locals()
    missing = [k for k in ("b_in", "arr_in", "br_in", "ar_in") if k not in snap_in]
    assert not missing
    del b_in, arr_in, br_in, ar_in, snap_in, s_loc

    def _check_unaliased_enum_and_box() -> None:
        s_u = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        with s_u.temporary_branch("b") as b_u:
            arr_u = b_u.calculate("housing_occupancy_status", p)
            box_u = (b_u, arr_u)
            br_u, ar_u = weakref.ref(b_u), weakref.ref(arr_u)
        assert box_u[0] is b_u
        del b_u, arr_u, box_u
        gc.collect()
        assert br_u() is None
        assert ar_u() is None

    _check_unaliased_enum_and_box()

    log_cnt: list[Any] = []
    gc.collect()
    gc.freeze()
    try:
        for _ in range(3):
            assert not _r58_temp_branch_alive(log_cnt)
    finally:
        gc.unfreeze()


_R60_MOD_GET: Any = types.ModuleType("_r60_mod_get")
_R60_MOD_GET.entries = weakref.WeakValueDictionary()


class _R60GlobalGet(collections.abc.Mapping):
    def __getitem__(self, key: Any) -> Any:
        val = _R60_MOD_GET.entries.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __iter__(self) -> Any:
        return iter(_R60_MOD_GET.entries)

    def __len__(self) -> int:
        return len(_R60_MOD_GET.entries)


def _r60_init_delegating(self: Any) -> None:
    reg: Any = weakref.WeakValueDictionary()
    self.resolve = lambda: reg


_R60DelegatingProp: Any = type(
    "_R60DelegatingProp",
    (collections.UserDict,),
    {
        "__init__": _r60_init_delegating,
        "data": property(lambda self: self.resolve()),
    },
)


class _R60GetattrDict(dict):
    def __init__(self) -> None:
        super().__init__()
        self._backing: Any = weakref.WeakValueDictionary()

    def __getattr__(self, name: str) -> Any:
        if name == "data":
            return self._backing
        raise AttributeError(name)

    def __getitem__(self, key: Any) -> Any:
        return self.data[key]

    def __contains__(self, key: object) -> bool:
        return key in self.data

    def get(self, key: Any, default: Any = None) -> Any:
        return self.data.get(key, default)


def test_r60_mixin_defaults_and_module_resolvers():
    """Verify Simulation class defaults do not shadow mixins and resolvers work."""
    p = _test_period()
    exp52 = np.array([5200.0, 2500.0], np.float32)

    assert not hasattr(Simulation, "branch_name")
    assert not hasattr(Simulation, "parent_branch")

    class _NameMixin:
        _branch_name: str = "default"
        alias: str

        @property
        def branch_name(self) -> str:
            return getattr(self, "alias", self._branch_name)

        @branch_name.setter
        def branch_name(self, value: str) -> None:
            self._branch_name = value

    aliased_cls: Any = type("_Aliased", (Simulation, _NameMixin), {})
    root: Any = aliased_cls(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    a = root.get_branch("a")
    a.calculate("income_tax", p)
    with _Frame(root):
        a.alias = "b"
        assert a.branch_name == "b"
        assert a.get_array("income_tax", p) is None
        a.set_input("salary", p, [100, 200])
        np.testing.assert_allclose(
            a.calculate("income_tax", p), np.array([15.0, 30.0], np.float32), atol=1.0
        )

    # P1 #3: module.entries.get(k) and closure-captured module
    other_g: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_g.branches = _R60GlobalGet()
    np.testing.assert_array_equal(
        _r58_temp_branch_result(other_g, _R60_MOD_GET.entries), exp52
    )

    def _make_captured_mod_reg() -> tuple[Any, Any]:
        cmod: Any = types.ModuleType("_r60_captured_mod")
        cmod.entries = weakref.WeakValueDictionary()

        class _CapturedModMap(collections.abc.Mapping):
            def __getitem__(self, key: Any) -> Any:
                val = cmod.entries.get(key)
                if val is None:
                    raise KeyError(key)
                return val

            def __iter__(self) -> Any:
                return iter(cmod.entries)

            def __len__(self) -> int:
                return len(cmod.entries)

        return _CapturedModMap(), cmod.entries

    cmap, centries = _make_captured_mod_reg()
    other_c: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_c.branches = cmap
    np.testing.assert_array_equal(_r58_temp_branch_result(other_c, centries), exp52)


def test_r60_dynamic_helpers_properties_and_proxied_registries():
    """Verify dynamic helpers, property/getattr storage, and proxied mappings."""
    exp52 = np.array([5200.0, 2500.0], np.float32)

    class _PartialGetattr(collections.abc.Mapping):
        def __init__(self, mode: str) -> None:
            self.entries: Any = weakref.WeakValueDictionary()
            if mode == "partial_getattr":
                self.resolve: Any = functools.partial(getattr, self, "entries")
            elif mode == "lambda_getattr":
                attr_name = "entries"
                self.resolve = lambda: getattr(self, attr_name)
            else:
                reg = self.entries
                self.resolve = functools.partial(lambda fn: fn(), lambda: reg)

        def __getitem__(self, key: Any) -> Any:
            return self.resolve()[key]

        def __iter__(self) -> Any:
            return iter(self.resolve())

        def __len__(self) -> int:
            return len(self.resolve())

    for mode in ("partial_getattr", "lambda_getattr", "nested_partial"):
        other: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        reg_m = _PartialGetattr(mode)
        other.branches = reg_m
        np.testing.assert_array_equal(
            _r58_temp_branch_result(other, reg_m.entries), exp52
        )

    # P1 #5: Delegating(UserDict) property and __getattr__ dict subclass
    other_dp: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    dp = _R60DelegatingProp()
    other_dp.branches = dp
    np.testing.assert_array_equal(_r58_temp_branch_result(other_dp, dp.data), exp52)

    other_ga: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    gd = _R60GetattrDict()
    other_ga.branches = gd
    np.testing.assert_array_equal(_r58_temp_branch_result(other_ga, gd._backing), exp52)

    # P1 #6: Weak proxies to Global and Delegating mappings
    other_pg: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    wg = _R60GlobalGet()
    other_pg.branches = weakref.proxy(wg)
    np.testing.assert_array_equal(
        _r58_temp_branch_result(other_pg, _R60_MOD_GET.entries), exp52
    )

    other_pd: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    wd = _R60DelegatingProp()
    other_pd.branches = weakref.proxy(wd)
    np.testing.assert_array_equal(_r58_temp_branch_result(other_pd, wd.data), exp52)


def test_r60_proxy_hashing_and_raising_name_eq():
    """Verify proxied OrderedDict/Counter avoid key hashing and Name.__eq__ is safe."""
    p = _test_period()

    class _TrackedKey(str):
        __slots__ = ()
        hashes: int = 0

        def __hash__(self) -> int:
            _TrackedKey.hashes += 1
            return str.__hash__(self)

    class _BadName(str):
        __slots__ = ()
        __hash__ = str.__hash__

        def __eq__(self, _other: object) -> bool:
            msg = "name compared"
            raise RuntimeError(msg)

    class _Unrelated:
        pass

    _Unrelated.__name__ = _BadName("_Unrelated")

    od: Any = collections.OrderedDict([(_TrackedKey("k1"), object())])
    ct: Any = collections.Counter({_TrackedKey("k2"): 1})
    other_od: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_ct: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_od.branches = weakref.proxy(od)
    other_ct.branches = weakref.proxy(ct)

    _TrackedKey.hashes = 0
    s_err = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )

    def _raise_in_temp() -> None:
        with s_err.temporary_branch("b") as b:
            br = weakref.ref(b)
            b.calculate("salary", p)
            msg = "original"
            raise ValueError(msg)
        assert br is not None

    with pytest.raises(ValueError, match="original"):
        _raise_in_temp()
    assert "b" not in s_err.branches
    assert _TrackedKey.hashes == 0


def test_r60_locals_closure_audit_and_frozen_counter_subclass():
    """Verify locals snapshot, closure audit, Counter subclass, and stack scan."""
    p = _test_period()

    class _Registry(dict):
        pass

    def _probe_locals() -> tuple[Any, Any, bool, bool, bool]:
        other: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        w = _Registry()
        other.branches = weakref.proxy(w)
        s = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        x, token = 1, 42
        snapshot = locals()
        x = 2
        del token
        with s.temporary_branch("b") as b:
            arr = b.calculate("salary", p)
            br, ar = weakref.ref(b), weakref.ref(arr)
            log = [br]
        assert log is not None
        del b, arr, log
        gc.collect()
        return (
            snapshot.get("x"),
            snapshot.get("token"),
            "b" in snapshot,
            br() is not None,
            ar() is not None,
        )

    assert _probe_locals() == (1, 42, False, False, False)

    # P1 #10: Closure-based logging does not retain discarded temporary branches
    def _run_closure_audit() -> bool:
        audit: list[Any] = []

        class _ClosureLogMap(collections.abc.Mapping):
            def __init__(self) -> None:
                self._d: dict[str, Any] = {}

            def __getitem__(self, key: Any) -> Any:
                audit.append(key)
                return self._d[key]

            def __iter__(self) -> Any:
                return iter(self._d)

            def __len__(self) -> int:
                return len(self._d)

        other_a: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        other_a.branches = _ClosureLogMap()
        return any(_r58_temp_branch_alive(audit) for _ in range(3))

    assert not _run_closure_audit()


def test_r60_frozen_counter_subclass_and_opaque_stack_scan():
    """Verify frozen Counter subclass, shadowed Counter, and opaque stack scan."""
    p = _test_period()

    # P1 #11: Frozen observers with proxied Counter subclass and shadowed Counter
    class _SubCounter(collections.Counter):
        pass

    class Counter:
        pass

    assert Counter is not collections.Counter
    w_sc: Any = _SubCounter()
    w_ct: Any = collections.Counter()
    other_sc: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_ct2: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_sc.branches = weakref.proxy(w_sc)
    other_ct2.branches = weakref.proxy(w_ct)

    log_f: list[Any] = []
    gc.collect()
    gc.freeze()
    try:
        for _ in range(3):
            assert not _r58_temp_branch_alive(log_f)
    finally:
        gc.unfreeze()

    # P1 #8, #9 & P2 #2: Frozen opaque proxy + aliased locals snapshot + observer list
    class _OpaqueGA(dict):
        def __getattribute__(self, name: str) -> Any:
            return object.__getattribute__(self, name)

    def _probe_frozen_opaque() -> tuple[Any, Any, bool, bool, bool, int]:
        w_op: Any = _OpaqueGA()
        other_op: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        other_op.branches = weakref.proxy(w_op)
        obs: list[Any] = []
        s_op = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        x, token = 1, 42
        gc.collect()
        gc.freeze()
        try:
            snapshot = locals()
            x = 2
            del token
            with s_op.temporary_branch("b") as b_op:
                arr_op = b_op.calculate("salary", p)
                br_op, ar_op = weakref.ref(b_op), weakref.ref(arr_op)
            del b_op, arr_op
            gc.collect()
            leaked = sum(int(_r58_temp_branch_alive(obs)) for _ in range(3))
        finally:
            gc.unfreeze()
        return (
            snapshot.get("x"),
            snapshot.get("token"),
            "b" in snapshot,
            br_op() is not None,
            ar_op() is not None,
            leaked,
        )

    assert _probe_frozen_opaque() == (1, 42, False, False, False, 0)


def test_r60_cooperative_lifecycle_and_custom_mapping_state():
    """Verify UserDict __getstate__, cooperative __setstate__, __new__, and __del__."""

    # P1 #12: Custom __getstate__ returning UserDict and mixin __setstate__
    class _CustomState(Simulation):
        def __getstate__(self) -> Any:
            return collections.UserDict(self.__dict__)

    s_cs = _CustomState(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    c_cs = copy.copy(s_cs)
    assert len(vars(c_cs)) == len(vars(s_cs))
    assert hasattr(c_cs, "branches")

    setstate_calls: list[Any] = []

    class _SetStateMixin:
        def __setstate__(self, state: Any) -> None:
            setstate_calls.append(state)
            if isinstance(state, collections.abc.Mapping):
                self.__dict__.update(state)

    class _MixinState(Simulation, _SetStateMixin):
        pass

    s_ms = _MixinState(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    c_ms = copy.copy(s_ms)
    assert len(setstate_calls) == 1
    assert hasattr(c_ms, "branches")

    # P1 #13: Cooperative __new__ kwargs forwarding and __del__ chaining
    new_calls: list[tuple[Any, Any]] = []
    del_calls: list[bool] = []

    class _LifecycleMixin:
        def __new__(
            cls,
            *,
            tax_benefit_system: Any = None,
            situation: Any = None,
        ) -> Any:
            new_calls.append((tax_benefit_system is not None, situation is SITUATION))
            return super().__new__(cls)

        def __del__(self) -> None:
            del_calls.append(True)

    class _CoopSim(Simulation, _LifecycleMixin):
        pass

    s_lc = _CoopSim(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    assert new_calls == [(True, True)]
    del s_lc
    gc.collect()
    assert del_calls == [True]


def test_r61_global_proxy_and_super_resolve():
    """Verify Global proxy (ast.Global collision) and Python 3.12+ super()."""
    exp52 = np.array([5200.0, 2500.0], dtype=np.float32)

    # P1 #1: Class named Global collides with ast.Global
    registries: Any = types.ModuleType("_r61_registries")
    registries.entries = weakref.WeakValueDictionary()

    class Global(collections.UserDict):
        def __getitem__(self, k: Any) -> Any:
            return registries.entries[k]

        def __contains__(self, k: object) -> bool:
            return k in registries.entries

        def __setitem__(self, k: Any, v: Any) -> None:
            registries.entries[k] = v

    other_g: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    wg = Global()
    other_g.branches = weakref.proxy(wg)
    np.testing.assert_array_equal(_r58_temp_branch_result(other_g, wg), exp52)

    # P1 #2: super().registry() uses LOAD_SUPER_ATTR on Python 3.12-3.14
    class _Provider:
        _entries: Any

        def registry(self) -> Any:
            return self._entries

    _ud_base: Any = collections.UserDict

    class _SuperResolve(_Provider, _ud_base):
        def __init__(self) -> None:
            self._entries = weakref.WeakValueDictionary()

        @property
        def data(self) -> Any:
            return super().registry()

    other_sup: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    ws = _SuperResolve()
    other_sup.branches = ws
    np.testing.assert_array_equal(_r58_temp_branch_result(other_sup, ws), exp52)


def test_r61_namespace_aliases():
    """Verify local module alias and default-arg module registries."""
    exp52 = np.array([5200.0, 2500.0], dtype=np.float32)
    registries: Any = types.ModuleType("_r61_alias_reg")
    registries.entries = weakref.WeakValueDictionary()

    class _AliasMap(collections.UserDict):
        def __getitem__(self, k: Any) -> Any:
            storage = registries
            return storage.entries[k]

        def __contains__(self, k: object) -> bool:
            return k in registries.entries

        def __setitem__(self, k: Any, v: Any) -> None:
            registries.entries[k] = v

    class _DefaultModMap(collections.UserDict):
        def __getitem__(self, k: Any, storage: Any = registries) -> Any:
            return storage.entries[k]

        def __contains__(self, k: object) -> bool:
            return k in registries.entries

        def __setitem__(self, k: Any, v: Any) -> None:
            registries.entries[k] = v

    for map_cls in (_AliasMap, _DefaultModMap):
        other_m: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        wm = map_cls()
        other_m.branches = wm
        np.testing.assert_array_equal(_r58_temp_branch_result(other_m, wm), exp52)


def test_r61_class_attr_registry():
    """Verify class-level registry attribute traversal."""
    exp52 = np.array([5200.0, 2500.0], dtype=np.float32)

    class _ClassHolder:
        entries: Any = weakref.WeakValueDictionary()

    class _ClassAttrMap(collections.UserDict):
        def __getitem__(self, k: Any) -> Any:
            return _ClassHolder.entries[k]

        def __contains__(self, k: object) -> bool:
            return k in _ClassHolder.entries

        def __setitem__(self, k: Any, v: Any) -> None:
            _ClassHolder.entries[k] = v

    other_m: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    wm = _ClassAttrMap()
    other_m.branches = wm
    np.testing.assert_array_equal(_r58_temp_branch_result(other_m, wm), exp52)


def test_r61_dynamic_callables_and_lru_cache():
    """Verify getattr() callables, Resolver.__call__, and lru_cache helper."""
    exp52 = np.array([5200.0, 2500.0], dtype=np.float32)

    _ud_base: Any = collections.UserDict

    # P1 #4: getattr(self, "resolve")() in property
    class _DynProp(_ud_base):
        def __init__(self) -> None:
            reg: Any = weakref.WeakValueDictionary()
            self.resolve = lambda: reg

        @property
        def data(self) -> Any:
            attr_name = "resolve"
            return getattr(self, attr_name)()

    # P1 #5: Callable object Resolver.__call__ and @lru_cache helper
    class _CallObjProp(_ud_base):
        def __init__(self) -> None:
            reg: Any = weakref.WeakValueDictionary()

            class _Resolver:
                def __call__(self) -> Any:
                    return reg

            self.resolve = _Resolver()

        @property
        def data(self) -> Any:
            return self.resolve()

    mod_lru: Any = types.ModuleType("_r61_lru_reg")
    mod_lru.entries = weakref.WeakValueDictionary()

    def _raw_backing(_self: object) -> Any:
        return mod_lru.entries

    class _LruMap(_ud_base):
        def __hash__(self) -> int:
            return id(self)

        def __init__(self) -> None:
            pass

        _backing = functools.lru_cache(maxsize=None)(_raw_backing)

        @property
        def data(self) -> Any:
            return self._backing()

    for map_cls in (_DynProp, _CallObjProp, _LruMap):
        other_c: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        wc = map_cls()
        other_c.branches = wc
        np.testing.assert_array_equal(_r58_temp_branch_result(other_c, wc), exp52)


def test_r61_info_lookup_not_discarded():
    """Verify info() whose return value is used is not discarded as a mutator."""
    exp52 = np.array([5200.0, 2500.0], dtype=np.float32)

    class _BranchIndex:
        def __init__(self) -> None:
            self.entries: Any = weakref.WeakValueDictionary()

        def info(self, k: Any) -> Any:
            return self.entries[k]

    class _InfoMap(collections.UserDict):
        def __init__(self) -> None:
            self.index = _BranchIndex()

        def __getitem__(self, k: Any) -> Any:
            return self.index.info(k)

        def __contains__(self, k: object) -> bool:
            return k in self.index.entries

        def __setitem__(self, k: Any, v: Any) -> None:
            self.index.entries[k] = v

    other_i: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    wi = _InfoMap()
    other_i.branches = wi
    np.testing.assert_array_equal(_r58_temp_branch_result(other_i, wi), exp52)


def test_r61_no_custom_eq_and_logging_defaults():
    """Verify identity checks, default-arg logging, and deque.appendleft."""

    # P1 #7: partial(Resolver()) with raising __eq__ does not mask original error
    class _EqBoomResolver:
        __hash__: Any = None

        def __call__(self) -> Any:
            return {}

        def __eq__(self, _other: object) -> bool:
            msg = "resolver compared"
            raise RuntimeError(msg)

    _ud_base: Any = collections.UserDict

    class _PartialBoomMap(_ud_base):
        def __init__(self) -> None:
            self.resolve = functools.partial(_EqBoomResolver())

        @property
        def data(self) -> Any:
            return self.resolve()

    other_eq: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_eq.branches = _PartialBoomMap()
    s_eq = Simulation(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)

    def _raise_eq() -> None:
        with s_eq.temporary_branch("b") as b:
            br = weakref.ref(b)
            msg = "original"
            raise ValueError(msg)
        assert br is not None

    with pytest.raises(ValueError, match="original"):
        _raise_eq()
    assert "b" not in s_eq.branches

    # P1 #10: Default-argument list logging and deque.appendleft do not retain branches
    def _run_default_and_deque_audit() -> bool:
        audit: list[Any] = []
        dq: Any = collections.deque()

        class _DefaultLogMap(collections.UserDict):
            def __getitem__(self, k: Any, log: Any = audit) -> Any:
                log.append(k)
                return super().__getitem__(k)

        class _DequeLogMap(collections.UserDict):
            def __getitem__(self, k: Any) -> Any:
                dq.appendleft(k)
                return super().__getitem__(k)

        other_l1: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        other_l2: Any = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
        )
        other_l1.branches = _DefaultLogMap()
        other_l2.branches = _DequeLogMap()
        return any(_r58_temp_branch_alive(audit) for _ in range(3)) or any(
            _r58_temp_branch_alive(dq) for _ in range(3)
        )

    assert not _run_default_and_deque_audit()


def test_r61_slots_mixin_del_and_track_method():
    """Verify slot setattr on copy, downstream Mixin.__del__, and _track() method."""
    p = _test_period()

    # P1 #11: copy.copy uses setattr for slots so subclass __setattr__ runs
    class _WithSlot(Simulation):
        __slots__ = ("overrides",)

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, dict(value) if name == "overrides" else value)

    expected_salary = 4500
    a_slot = _WithSlot(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    a_slot.overrides = {"salary": expected_salary}
    b_slot = copy.copy(a_slot)
    b_slot.overrides["salary"] = 100
    assert a_slot.overrides["salary"] == expected_salary

    # P1 #12: Downstream Mixin.__del__ still runs after _Frame exit
    del_names: list[str] = []

    class _DelMixin:
        def __del__(self) -> None:
            del_names.append(getattr(self, "branch_name", ""))

    class _CustomDel(Simulation, _DelMixin):
        pass

    s_del = _CustomDel(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_del: Any = Simulation(
        tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION
    )
    other_del.branches = weakref.WeakValueDictionary()
    br_copy = copy.copy(s_del)
    br_copy.branches = {}
    br_copy.branch_name = "test"
    br_copy.parent_branch = s_del
    s_del.branches["test"] = br_copy
    wr_del = weakref.ref(br_copy)
    with sim_mod._Frame(s_del):
        got = s_del.get_branch("test")
        assert got is br_copy
        del s_del.branches["test"]
        other_del.branches["test"] = br_copy
        del got, br_copy
        gc.collect()
        assert wr_del() is not None
        assert not gc.is_finalized(wr_del())
    gc.collect()
    assert wr_del() is None
    assert del_names == ["test"]

    # P1 #13: Subclass _track() method is never overwritten by Simulation internals
    class _Tracked(Simulation):
        def _track(self) -> str:
            return "custom"

    s_tr = _Tracked(tax_benefit_system=CountryTaxBenefitSystem(), situation=SITUATION)
    s_tr.clone()
    assert s_tr._track() == "custom"
    assert np.asarray(s_tr.calculate("salary", p)).shape == (2,)
