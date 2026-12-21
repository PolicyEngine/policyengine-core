"""R58 tests for TypeSensitiveStr rename, custom eq, helpers, proxies, and locals."""

from __future__ import annotations

import collections
import collections.abc
import functools
import gc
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
        self.REG: dict[Any, Any] = {}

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
