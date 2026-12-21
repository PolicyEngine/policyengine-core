"""R58 tests for TypeSensitiveStr rename, custom eq, helpers, proxies, and locals."""

from __future__ import annotations

import collections
import collections.abc
import functools
import gc
import types
import weakref
from typing import Any

import numpy as np

from policyengine_core.simulations import Simulation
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
