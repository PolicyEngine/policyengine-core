import dis
import gc
import hashlib
import json
import logging
import numbers
import operator
import os
import random
import sys
import types
import weakref
from collections import ChainMap, OrderedDict, UserDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
from pathlib import Path
from threading import Lock, RLock
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    List,
    Optional,
    Self,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    overload,
)

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from policyengine_core import commons, periods
from policyengine_core._calculation_counts import (
    COMPUTED_VALUES,
    RETRY_RESULTS,
    STORED_VALUES,
    CalculationCounts,
)
from policyengine_core._step_timings import _call_step, _timed_step
from policyengine_core.data.dataset import Dataset
from policyengine_core.data_storage._memory_usage import (
    _add_fast_cache_bytes,
    _ByteCounter,
    _fast_cache_arrays,
)
from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.storage_directory import (
    TemporaryStorageDirectory,
    directory_containing,
)
from policyengine_core.data_storage.storage_keys import check_branch_name
from policyengine_core.data_storage.store_history import (
    StoreHistory,
    next_sequence_number,
)
from policyengine_core.entities.entity import Entity
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.errors import CycleError, ReadOnlySimulationError, SpiralError
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.holders.holder import (
    Holder,
    _check_input_length,
    _input_period,
    parse_boolean_input,
)
from policyengine_core.periods import Instant, Period
from policyengine_core.periods.config import ETERNITY, MONTH, YEAR
from policyengine_core.periods.helpers import period
from policyengine_core.simulations.current_law_values import (
    LOGGER as current_law_values_logger,
)
from policyengine_core.simulations.current_law_values import (
    CurrentLawValues,
    SuppliedCurrentLawValues,
    check_population,
    prepare_supplied_values,
)
from policyengine_core.tools.google_cloud import (
    download_gcs_file,
    parse_gs_url,
)
from policyengine_core.tools.hugging_face import *
from policyengine_core.tracers import (
    FullTracer,
    SimpleTracer,
    TracingParameterNode,
    TracingParameterNodeAtInstant,
)


class _BranchClone:
    """The simulation ``get_branch`` is cloning into a new branch.

    ``get_branch`` announces the clone it is about to make, and ``clone``
    shares the cached arrays with the copy (instead of copying them) only for
    that simulation, and only once: the first ``clone`` of it while
    ``get_branch`` runs. Any other ``clone`` call made meanwhile, or after
    ``get_branch`` returns, copies as usual. A subclass's ``clone`` normally
    reaches this class's ``clone`` once, through ``super().clone``; if it
    first clones the same simulation directly, that clone is the one that
    shares.
    """

    def __init__(self, simulation: "Simulation"):
        self.simulation = simulation
        self.pending = True


# Set by ``get_branch`` around its ``clone`` call. This is a context variable
# rather than a ``clone`` argument because country packages override ``clone``
# with its existing signature and call ``super().clone`` (policyengine-us's
# SPM ``Simulation`` does), so an extra argument could not reach this class's
# ``clone`` through them.
_branch_clone: ContextVar[_BranchClone | None] = ContextVar(
    "_branch_clone", default=None
)


def _is_whole_derivative_step(delta: float) -> bool:
    """Check the step without rounding extended-precision NumPy scalars."""
    if isinstance(delta, np.floating):
        return bool(np.isfinite(delta) and delta == np.trunc(delta))
    return float(delta).is_integer()


def _stable_hash_to_seed(value: str) -> int:
    """Deterministically hash a string to an int suitable for numpy.random.seed.

    Python's built-in ``hash()`` is randomized per process (PYTHONHASHSEED) for
    strings, which makes seeds derived from it non-reproducible across runs.
    Use a stable cryptographic hash truncated to the seed range instead.
    """
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 1000000


def _uprating_index_value(parameter, instant) -> float | None:
    """Value of a variable's uprating index at ``instant``, held flat where
    the index has no value.

    Before the index's first value this returns that first value, as if the
    earliest value had been extended backward (country packages backdate
    parameters this way; a parameter itself returns ``None`` there). After an
    explicit null it returns the last value before the null. A value known
    for a period the index does not reach is therefore carried over
    unchanged until the index starts, then uprated with it. Returns ``None``
    only if the index has no non-null value at all.
    """
    value = parameter(instant)
    if value is not None:
        return value
    defined = [
        value_at_instant
        for value_at_instant in getattr(parameter, "values_list", [])
        if value_at_instant.value is not None
    ]
    if not defined:
        return None
    # ``values_list`` runs from the latest instant to the earliest.
    instant_str = str(instant)
    for value_at_instant in defined:
        if value_at_instant.instant_str <= instant_str:
            return value_at_instant.value
    return defined[-1].value


_DAYS_BEFORE_MONTH = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def _end_order(period: Period) -> float:
    """Sorts periods by when they end: the number of the day after the
    period's last day, counting days as ``date.toordinal`` does.

    ``period.stop`` gives the same order wherever it has a value, but it
    raises for a period that ends after 9999-12-31 (``day:9999-12-30:3``),
    the last date ``datetime`` can represent. This is integer arithmetic on
    the same (proleptic Gregorian) calendar, so every period has a value and
    one that ends later always sorts later.
    """
    unit, (year, month, day), size = period
    if unit == ETERNITY:
        return float("inf")
    if unit == periods.DAY:
        day += size
    elif unit == MONTH:
        year, month = divmod(year * 12 + month - 1 + size, 12)
        month += 1
    else:
        year += size
    # The first day of that month, then ``day - 1`` days on: a day past the
    # month's end runs into the next month, as it does in ``period.stop``.
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days_before_year = (
        (year - 1) * 365 + (year - 1) // 4 - (year - 1) // 100 + (year - 1) // 400
    )
    return days_before_year + _DAYS_BEFORE_MONTH[month - 1] + (leap and month > 2) + day


def _latest_input_key(period: Period, definition_period: str) -> tuple:
    """Sort key for the stored input that auto-carry-over or uprating reads.

    The input at the variable's own definition-period unit beats one in
    another unit; then the one that starts last wins; on a tie, the one that
    ends last (``_end_order``), then the larger unit, then the period's
    string form. Distinct periods never tie, so the input chosen depends only
    on which periods are stored, never on the order they were stored in (or
    on whether a value is in memory or on disk). Compare ``period.start``
    (temporal order): sorting Period tuples lexicographically puts "year"
    before "month" alphabetically, so a known "2023" annual value would win
    over a later "2024-06" monthly value (bug H1).
    """
    return (
        period.unit == definition_period,
        period.start,
        _end_order(period),
        periods.unit_weight(period.unit),
        str(period),
    )


if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.tracers.dependency_recorder import DependencyRecorder

from policyengine_core.experimental import MemoryConfig
from policyengine_core.parameters import get_parameter
from policyengine_core.parameters.parameter_node import change_counting_nodes
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.reforms.reform import Reform
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from policyengine_core.variables import QuantityType, Variable

# The simulation whose formula is running. When that formula calculates a
# value in another simulation (a branch it created, say), what the formula
# returns, and so what its simulation stores, may be calculated from the other
# simulation's values: ``calculate`` then merges the other's store history into
# this one's (see ``StoreHistory``).
_formula_simulation: ContextVar[Optional["Simulation"]] = ContextVar(
    "_formula_simulation", default=None
)

# How many times ``calculate`` runs a calculation again when an input set on
# the simulation while it ran (by a formula, say) dropped values. A formula
# that changes an input on every run is kept from looping; its last result is
# returned but not kept.
_RERUNS_AFTER_INPUT_CHANGE = 10

# Keep this with the frame so rewrapping a sample in a Dataset keeps its IDs.
_PRESERVE_GROUP_IDS = "policyengine_preserve_group_ids"

# The calculations running in this context, innermost last (``_Frame``).
_calculation_frames: ContextVar[tuple] = ContextVar("_calculation_frames", default=())

# Only these frames try to keep work that the stale shared frame refused.
# Context-free activity anywhere prevents that optional cache write, without
# changing ordinary frames' scoped read tracking or convergence decisions.
_restricted_frames = set()
_restricted_frames_lock = Lock()
# Activity between restricted calculations must also invalidate their shared
# attempt cache, even when no restricted child is currently running.
_unobserved_activity_generation = 0


def _note_unobserved_activity() -> None:
    global _unobserved_activity_generation
    with _restricted_frames_lock:
        _unobserved_activity_generation += 1
        for frame in _restricted_frames:
            frame.unobserved_activity = True


def _dead_ref() -> None:
    return None


_T = TypeVar("_T")


class _StrongRef:
    """Hashable strong-reference stand-in for non-weakrefable objects."""

    __slots__ = ("_obj",)

    def __init__(self, obj: object) -> None:
        self._obj = obj

    def __call__(self) -> object:
        return self._obj

    def __eq__(self, other: object) -> bool:
        return type(other) is _StrongRef and self._obj is other._obj

    def __hash__(self) -> int:
        return hash((_StrongRef, id(self._obj)))


def _strong_ref(obj: _T) -> Callable[[], _T | None]:
    return cast("Callable[[], _T | None]", _StrongRef(obj))


class _InternalBranchRef(weakref.ref):
    """Internal weakref owned by simulation tracking with identity semantics."""

    __slots__ = ("target_id",)
    target_id: int

    def __new__(
        cls,
        obj: object,
        callback: Callable[[object], None] | None = None,
    ) -> Self:
        ref = (
            super().__new__(cls, obj)
            if callback is None
            else super().__new__(cls, obj, callback)
        )
        ref.target_id = id(obj)
        return ref

    def __hash__(self) -> int:
        return hash((_InternalBranchRef, self.target_id))

    def __eq__(self, other: object) -> bool:
        if type(other) is not _InternalBranchRef:
            return False
        left = weakref.ref.__call__(self)
        right = weakref.ref.__call__(other)
        if left is None or right is None:
            return self is other
        return left is right


def _safe_weakref(
    obj: _T,
    callback: Callable[[object], None] | None = None,
) -> Callable[[], _T | None]:
    """Return an internal weak reference to ``obj``, or a strong ref for stand-ins."""
    try:
        return (
            _InternalBranchRef(obj)
            if callback is None
            else _InternalBranchRef(obj, callback)
        )
    except TypeError:
        return _strong_ref(obj)


def _on_tracked_sim_collected(track: "_SimulationTrack") -> Callable[[object], None]:
    def _callback(_ref: object) -> None:
        parent_track = track.parent_track
        if parent_track is not None and parent_track.sim_ref() is not None:
            track.registered_in_parent = False

    return _callback


class _SimulationTrack:
    """Lightweight identity and counter token for a ``Simulation``.

    Calculation frames hold tracks and weak references rather than strong
    references to foreign branches, so popped temporary branches can be
    garbage-collected before the enclosing calculation returns while preserving
    exact epoch, input-count, and fixed-point branch-path checks.
    """

    __slots__ = (
        "_owner_id",
        "_supports_weakref",
        "branch_name",
        "epoch",
        "fixed_point_branch",
        "gc_matched_keys",
        "inputs_set",
        "parent_track",
        "registered_in_parent",
        "sim_ref",
    )

    def __init__(self, simulation: "Simulation | None" = None) -> None:
        self.epoch = 0
        self.inputs_set = 0
        self.parent_track: _SimulationTrack | None = None
        self.branch_name: str = "default"
        self.fixed_point_branch: bool = False
        self.registered_in_parent: bool = False
        self.gc_matched_keys: tuple = ()
        if simulation is None:
            self.sim_ref: Callable[[], Simulation | None] = _dead_ref
            self._supports_weakref = False
            self._owner_id = 0
        else:
            self._owner_id = id(simulation)
            ref = _safe_weakref(simulation, _on_tracked_sim_collected(self))
            self.sim_ref = ref
            self._supports_weakref = isinstance(ref, weakref.ReferenceType)

    def matches(self, simulation: object) -> bool:
        """Return whether this track belongs to ``simulation``."""
        if self._supports_weakref:
            return self.sim_ref() is simulation
        return self._owner_id != 0 and self._owner_id == id(simulation)

    def matches_finalizing(self, simulation: object) -> bool:
        """Return whether this track belongs to ``simulation`` during ``__del__``."""
        return self._owner_id != 0 and self._owner_id == id(simulation)

    def __getstate__(self) -> tuple[int, int]:
        return (self.epoch, self.inputs_set)

    def __setstate__(self, state: tuple[int, int]) -> None:
        self.epoch, self.inputs_set = state
        self.sim_ref = _dead_ref
        self._supports_weakref = False
        self._owner_id = 0
        self.parent_track = None
        self.branch_name = "default"
        self.fixed_point_branch = False
        self.registered_in_parent = False
        self.gc_matched_keys = ()

    def current_epoch(self) -> int:
        """Return the live ``_input_epoch`` while alive, or the last cached value."""
        sim = self.sim_ref()
        if sim is not None:
            return _as_int_counter(getattr(sim, "_input_epoch", self.epoch), self.epoch)
        return self.epoch

    def current_inputs_set(self) -> int:
        """Return the live ``_inputs_set`` while alive, or the last cached value."""
        sim = self.sim_ref()
        if sim is not None:
            return _as_int_counter(
                getattr(sim, "_inputs_set", self.inputs_set), self.inputs_set
            )
        return self.inputs_set

    def __deepcopy__(self, memo: dict) -> "_SimulationTrack":
        copied = _SimulationTrack()
        sim = self.sim_ref()
        if sim is not None:
            copied.epoch = _as_int_counter(
                _safe_raw_attr(sim, "_input_epoch", self.epoch), self.epoch
            )
            copied.inputs_set = _as_int_counter(
                _safe_raw_attr(sim, "_inputs_set", self.inputs_set), self.inputs_set
            )
        else:
            copied.epoch = self.epoch
            copied.inputs_set = self.inputs_set
        return copied


_TRACK_INIT_LOCK = Lock()
_MISSING = object()
_TRACKED_SIM_ATTRS = frozenset(
    {
        "branch_name",
        "parent_branch",
        "_fixed_point_branch",
        "_input_epoch",
        "_inputs_set",
    }
)


def _as_int_counter(value: object, default: int) -> int:
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    return default


def _registry_holds(branches: object, name: str, branch: object) -> bool:
    getter = getattr(branches, "get", None)
    return callable(getter) and getter(name) is branch


_TYPE_MRO = type.__dict__["__mro__"].__get__
_TYPE_DICT = type.__dict__["__dict__"].__get__


def _safe_mro(cls: type) -> tuple[type, ...]:
    """Return ``cls.__mro__`` without invoking metaclass descriptors."""
    return cast("tuple[type, ...]", _TYPE_MRO(cls, type))


def _safe_class_dict(cls: type) -> Mapping[str, object]:
    """Return ``cls.__dict__`` without invoking metaclass descriptors."""
    return cast("Mapping[str, object]", _TYPE_DICT(cls, type))


def _type_in(cls: type, targets: tuple[type, ...]) -> bool:
    """Check exact type membership by identity without invoking metaclass ``__eq__``."""
    return any(cls is target for target in targets)


def _is_subclass_fast(cls: type, target: type) -> bool:
    """Check concrete MRO membership by identity without ABC hooks or hashing."""
    return any(base is target for base in _safe_mro(cls))


def _static_class_attr(cls: type, name: str) -> object:
    """Look up ``name`` along ``cls.__mro__`` without invoking descriptors."""
    for base in _safe_mro(cls):
        base_dict = _safe_class_dict(base)
        if name in base_dict:
            return base_dict[name]
    return None


def _is_descriptor_obj(obj: object) -> bool:
    return _static_class_attr(type(obj), "__get__") is not None


_TRACK_ATTR = "_Simulation__branch_track"
_FAST_SIM_OVERRIDE_NAMES = frozenset(
    {
        "__getattribute__",
        "__getattr__",
        "__setattr__",
        "__del__",
        "branches",
        "parent_branch",
        "branch_name",
        "populations",
        _TRACK_ATTR,
        "_input_epoch",
    }
)


def _plain_sim_dict(obj: object) -> dict[str, object] | None:
    """Return plain instance ``__dict__`` for ``Simulation`` or plain subclasses."""
    cls = type(obj)
    if cls is Simulation:
        obj_dict = object.__getattribute__(obj, "__dict__")
        return cast("dict[str, object]", obj_dict) if type(obj_dict) is dict else None
    if type(cls) is not type or not issubclass(cls, Simulation):
        return None
    for base in cls.__mro__:
        if base is Simulation or base is object:
            continue
        base_dict = base.__dict__
        dict_desc = base_dict.get("__dict__")
        if dict_desc is not None and type(dict_desc) is not types.GetSetDescriptorType:
            return None
        if any(name in base_dict for name in _FAST_SIM_OVERRIDE_NAMES):
            return None
    obj_dict = object.__getattribute__(obj, "__dict__")
    return cast("dict[str, object]", obj_dict) if type(obj_dict) is dict else None


def _own_instance_dict(obj: object) -> dict[str, object] | None:
    """Return ``obj``'s own ``__dict__`` without invoking custom getters."""
    obj_type = type(obj)
    if (
        obj_type is Simulation
        or obj_type is Population
        or obj_type is GroupPopulation
        or obj_type is types.ModuleType
    ):
        obj_dict = object.__getattribute__(obj, "__dict__")
        return (
            cast("dict[str, object]", obj_dict)
            if _is_subclass_fast(type(obj_dict), dict)
            else None
        )
    if type(_static_class_attr(obj_type, "__dict__")) is types.GetSetDescriptorType:
        try:
            obj_dict = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            return None
        return (
            cast("dict[str, object]", obj_dict)
            if _is_subclass_fast(type(obj_dict), dict)
            else None
        )
    for base in _safe_mro(obj_type):
        dict_desc = _safe_class_dict(base).get("__dict__")
        if type(dict_desc) is types.GetSetDescriptorType:
            try:
                obj_dict = cast("types.GetSetDescriptorType", dict_desc).__get__(
                    obj, base
                )
            except TypeError:
                continue
            return (
                cast("dict[str, object]", obj_dict)
                if _is_subclass_fast(type(obj_dict), dict)
                else None
            )
    return None


def _has_custom_getattribute(obj: object) -> bool:
    return (
        _static_class_attr(type(obj), "__getattribute__") is not object.__getattribute__
    )


def _has_custom_tracked_access(obj: object) -> bool:
    if _has_custom_getattribute(obj):
        return True
    return any(_has_custom_attr_getter(obj, attr) for attr in _TRACKED_SIM_ATTRS)


def _has_custom_attr_getter(obj: object, name: str) -> bool:
    desc = _static_class_attr(type(obj), name)
    return (
        desc is not None
        and _is_descriptor_obj(desc)
        and type(desc) is not types.MemberDescriptorType
    )


def _safe_raw_attr(obj: object, name: str, default: object = None) -> object:
    """Read a plain or slotted attribute without invoking custom getters."""
    desc = _static_class_attr(type(obj), name)
    if type(desc) is types.MemberDescriptorType:
        try:
            return cast("types.MemberDescriptorType", desc).__get__(obj, type(obj))
        except (AttributeError, TypeError):
            return default
    if desc is not None and _is_descriptor_obj(desc):
        return default
    obj_dict = _own_instance_dict(obj)
    if obj_dict is not None and dict.__contains__(obj_dict, name):
        return dict.__getitem__(obj_dict, name)
    return desc if desc is not None else default


def _safe_parent_of(obj: object) -> object:
    """Return ``obj``'s parent branch without invoking custom getters."""
    obj_dict = _own_instance_dict(obj)
    track = dict.get(obj_dict, _TRACK_ATTR) if obj_dict is not None else None
    if (
        isinstance(track, _SimulationTrack)
        and track.matches(obj)
        and track.parent_track is not None
    ):
        parent = track.parent_track.sim_ref()
        if parent is not None:
            return parent
    if _has_custom_attr_getter(obj, "parent_branch") or _has_custom_getattribute(obj):
        return None
    return _safe_raw_attr(obj, "parent_branch")


def _plain_dict_matched_keys(parent: object, branch: object) -> list[object]:
    """Return plain-dict keys pointing to ``branch`` without calling ``__eq__``."""
    if (
        parent is None
        or parent is branch
        or _has_custom_getattribute(parent)
        or _has_custom_attr_getter(parent, "branches")
    ):
        return []
    parent_dict = _own_instance_dict(parent)
    branches = dict.get(parent_dict, "branches") if parent_dict is not None else None
    if type(branches) is not dict or not branches:
        return []
    return [key for key, val in dict.items(branches) if val is branch]


def _is_plain_dict_registered(parent: object, name: object, branch: object) -> bool:
    """Check registration in a plain ``dict`` using exact dict key semantics."""
    matched = _plain_dict_matched_keys(parent, branch) if isinstance(name, str) else []
    if not matched:
        return False
    if any(key is name for key in matched):
        return True
    if type(name) is str and all(type(key) is str for key in matched):
        return any(
            isinstance(key, str) and str.__eq__(key, name) is True for key in matched
        )
    parent_dict = _own_instance_dict(parent)
    branches = dict.get(parent_dict, "branches") if parent_dict is not None else None
    try:
        return type(branches) is dict and dict.get(branches, name) is branch
    except (RuntimeError, TypeError, ValueError):
        return False


_OPAQUE_CODE_NAMES = frozenset({"vars", "__dict__", "globals", "locals"})
_NON_MAPPING_SKIP_TYPES = (set, frozenset, weakref.ReferenceType)
_NON_REGISTRY_SIM_ATTRS = frozenset(
    {
        _TRACK_ATTR,
        "_live_sim_ref",
        "populations",
        "tax_benefit_system",
        "parent_branch",
        "default_input_period",
        "default_calculation_period",
        "holders",
        "_fast_cache",
        "_current_law",
        "_open_frames",
        "_store_history",
        "_calculation_counts",
        "_dependency_recorder",
        "dataset",
        "datasets",
        "entities",
        "people",
        "person",
        "persons",
    }
)
_LEAF_SKIP_TYPES = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    types.FrameType,
    types.ModuleType,
    types.FunctionType,
    types.MethodType,
    types.CellType,
    types.TracebackType,
    types.CodeType,
    type,
    _SimulationTrack,
)
_ALL_LIVE_SIMS_LOCK = RLock()
_ALL_LIVE_SIMS: dict[int, _InternalBranchRef] = {}
_EXOTIC_REGISTRY_EPOCH: list[int] = [0]


def _bump_exotic_registry_epoch() -> None:
    _EXOTIC_REGISTRY_EPOCH[0] += 1


def _register_live_sim(sim: object) -> None:
    if not _is_subclass_fast(type(sim), Simulation):
        return
    if _plain_sim_dict(sim) is None:
        _bump_exotic_registry_epoch()
    sid = id(sim)
    existing = _ALL_LIVE_SIMS.get(sid)
    if existing is not None and existing() is sim:
        return

    def _discard(ref: object, _sid: int = sid) -> None:
        if _ALL_LIVE_SIMS_LOCK is None or _ALL_LIVE_SIMS is None:
            return
        with _ALL_LIVE_SIMS_LOCK:
            if _ALL_LIVE_SIMS.get(_sid) is ref:
                _ALL_LIVE_SIMS.pop(_sid, None)

    try:
        ref = _InternalBranchRef(sim, _discard)
    except TypeError:
        return
    with _ALL_LIVE_SIMS_LOCK:
        _ALL_LIVE_SIMS[sid] = ref


def _non_track_weakrefs(obj: object) -> list[object]:
    try:
        wrs = weakref.getweakrefs(obj)
    except TypeError:
        return []
    if not wrs:
        return []
    return [wr for wr in wrs if type(wr) is not _InternalBranchRef]


def _slot_values(obj: object) -> list[object]:
    values: list[object] = []
    seen_slots: set[str] = set()
    obj_type = type(obj)
    for base in _safe_mro(obj_type):
        for name, desc in _safe_class_dict(base).items():
            if name in seen_slots or type(desc) is not types.MemberDescriptorType:
                continue
            seen_slots.add(name)
            with suppress(AttributeError, TypeError):
                val = cast("types.MemberDescriptorType", desc).__get__(obj, obj_type)
                if val is not None:
                    values.append(val)
    return values


def _fallback_instance_values(
    obj: object, skip_attrs: frozenset[str] = frozenset()
) -> list[object]:
    values: list[object] = []
    obj_dict = _own_instance_dict(obj)
    if obj_dict is not None:
        if skip_attrs:
            values.extend(
                val
                for key, val in dict.items(obj_dict)
                if (type(key) is not str or key not in skip_attrs) and val is not None
            )
        else:
            values.extend(val for val in dict.values(obj_dict) if val is not None)
    values.extend(_slot_values(obj))
    return values


def _closure_values(
    fget: types.FunctionType,
    skip_freevars: frozenset[str] = frozenset(),
    skip_params: frozenset[str] = frozenset(),
) -> list[object]:
    values: list[object] = []
    closure = fget.__closure__ or ()
    code = fget.__code__
    freevars = code.co_freevars
    for idx, cell in enumerate(closure):
        if idx < len(freevars) and freevars[idx] in skip_freevars:
            continue
        with suppress(ValueError):
            if cell.cell_contents is not None:
                values.append(cell.cell_contents)
    defaults = fget.__defaults__
    if defaults:
        arg_names = code.co_varnames[: code.co_argcount]
        offset = len(arg_names) - len(defaults)
        for idx, dval in enumerate(defaults):
            pname = arg_names[offset + idx] if offset + idx >= 0 else ""
            if dval is not None and pname not in skip_params:
                values.append(dval)
    if fget.__kwdefaults__:
        for kname, kval in dict.items(fget.__kwdefaults__):
            if kval is not None and kname not in skip_params:
                values.append(kval)
    return values


_DYNAMIC_LOOKUP_NAMES = frozenset(
    {"getattr", "__dict__", "__class__", "get", "setdefault", "type", "vars"}
)
_PROPERTY_HELPER_METHOD_NAMES = frozenset({"__class__", "get", "setdefault"})


def _attrgetter_backing_values(
    obj: object,
    getter: operator.attrgetter,
    skip_attrs: frozenset[str],
) -> list[object]:
    reduced = operator.attrgetter.__reduce__(getter)
    if not (
        isinstance(reduced, tuple)
        and len(reduced) >= _PAIR_STATE_LEN
        and isinstance(reduced[1], tuple)
    ):
        return _fallback_instance_values(obj, skip_attrs)
    values: list[object] = []
    for spec in cast("tuple[object, ...]", reduced[1]):
        if type(spec) is not str:
            return _fallback_instance_values(obj, skip_attrs)
        parts = spec.split(".")
        if parts[0] in skip_attrs:
            continue
        cur_vals: list[object] = [obj]
        for part in parts:
            next_vals: list[object] = []
            for cur in cur_vals:
                found = _lookup_property_names(cur, (part,))
                if found is None:
                    return _fallback_instance_values(obj, skip_attrs)
                next_vals.extend(found)
            cur_vals = next_vals
        values.extend(cur_vals)
    return values


def _lookup_property_names(
    obj: object,
    names: Iterable[str],
    fget_globals: dict[str, object] | None = None,
) -> list[object] | None:
    obj_dict = _own_instance_dict(obj)
    obj_type = type(obj)
    values: list[object] = []
    for name in names:
        if obj_dict is not None and dict.__contains__(obj_dict, name):
            val = dict.__getitem__(obj_dict, name)
            if val is not None:
                values.append(val)
            continue
        desc = _static_class_attr(obj_type, name)
        if type(desc) is types.MemberDescriptorType:
            with suppress(AttributeError, TypeError):
                val = cast("types.MemberDescriptorType", desc).__get__(obj, obj_type)
                if val is not None:
                    values.append(val)
        elif desc is not None and not _is_descriptor_obj(desc):
            values.append(desc)
        elif desc is not None:
            return None
        elif fget_globals is not None and dict.__contains__(fget_globals, name):
            gval = dict.__getitem__(fget_globals, name)
            if gval is not None and not _type_in(type(gval), _LEAF_SKIP_TYPES):
                values.append(gval)
    return values


_DYNAMIC_CODE_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "getattr",
        "vars",
        "globals",
        "locals",
        "__dict__",
        "eval",
        "exec",
        "__getattribute__",
    }
)
_LOOKUP_DUNDER_NAMES: frozenset[str] = frozenset(
    {
        "__getitem__",
        "__missing__",
        "__contains__",
        "__iter__",
        "__getattr__",
        "__getattribute__",
        "__call__",
    }
)


_MUTATOR_ONLY_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "appendleft",
        "extend",
        "extendleft",
        "add",
        "insert",
        "clear",
        "remove",
        "discard",
        "write",
        "log",
        "info",
        "debug",
        "warning",
        "error",
    }
)
_FAST_LOAD_OPS: frozenset[str] = frozenset(
    {
        "LOAD_FAST",
        "LOAD_FAST_BORROW",
        "LOAD_FAST_CHECK",
        "LOAD_FAST_AND_CLEAR",
    }
)
_ATTR_LOAD_OPS: frozenset[str] = frozenset(
    {"LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"}
)
_CALL_DISCARD_SKIP_OPS: frozenset[str] = frozenset(
    {"PRECALL", "KW_NAMES", "CACHE", "NOP", "COPY_FREE_VARS", "RESUME"}
)
_CALL_DISCARD_STOP_OPS: frozenset[str] = frozenset(
    {"RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "FOR_ITER", "POP_TOP"}
)
_MUTATOR_CALL_LOOKAHEAD = 20
_MAX_CALLABLE_WALK = 64
_MAX_CALLABLE_OBJ_DEPTH = 1
_LOAD_ATTR_METHOD_BIT = sys.version_info >= (3, 12)
_SAFE_GETATTRIBUTES: tuple[object, ...] = (
    object.__getattribute__,
    dict.__getattribute__,
)
_BUILTIN_METHOD_DESC_TYPES: tuple[type, ...] = (
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
)
_DYNAMIC_BUILTIN_FUNCS: tuple[object, ...] = (getattr, vars)
_LRU_CACHE_WRAPPER_TYPE: type = type(lru_cache(maxsize=1)(lambda: None))
_TYPE_NAME_GET = cast("types.GetSetDescriptorType", type.__dict__["__name__"]).__get__
_TYPE_MODULE_GET = cast(
    "types.GetSetDescriptorType", type.__dict__["__module__"]
).__get__
_TYPE_QUALNAME_GET = cast(
    "types.GetSetDescriptorType", type.__dict__["__qualname__"]
).__get__
_PROXY_REFERENT_CACHE_LOCK = RLock()
_PROXY_REFERENT_CACHE: dict[int, _InternalBranchRef] = {}
_PROXY_HEX_OFFSET = 4
_PROXY_QUOTED_PREFIX_LEN = 6
_PROXY_PLAIN_PREFIX_LEN = 4
_FRAME_SCAN_MAX_DEPTH = 32
_LOCALS_ALIAS_NAMES: frozenset[str] = frozenset(
    {
        "locals",
        "vars",
        "f_locals",
        "eval",
        "exec",
        "_getframe",
        "currentframe",
        "inspect",
    }
)


def _str_eq_safe(value: object, target: str) -> bool:
    return isinstance(value, str) and str.__eq__(value, target) is True


def _parse_proxy_info(raw_repr: str) -> tuple[str, int | None]:
    addr: int | None = None
    addr_idx = raw_repr.rfind(" at 0x")
    if addr_idx != -1 and raw_repr.endswith(">"):
        with suppress(ValueError):
            addr = int(raw_repr[addr_idx + _PROXY_HEX_OFFSET : -1], 16)
    idx = raw_repr.find("; to '")
    if idx != -1:
        end = raw_repr.find("' at 0x", idx + _PROXY_QUOTED_PREFIX_LEN)
        if end > idx + _PROXY_QUOTED_PREFIX_LEN:
            return raw_repr[idx + _PROXY_QUOTED_PREFIX_LEN : end], addr
    idx = raw_repr.find(" to ")
    if idx != -1 and addr_idx > idx + _PROXY_PLAIN_PREFIX_LEN:
        return raw_repr[idx + _PROXY_PLAIN_PREFIX_LEN : addr_idx], addr
    return "", addr


def _class_matches_proxy_name(cls: type, tname: str) -> bool:
    with suppress(TypeError, AttributeError):
        cname = _TYPE_NAME_GET(cls, type)
        if _str_eq_safe(cname, tname):
            return True
        cqual = _TYPE_QUALNAME_GET(cls, type)
        if _str_eq_safe(cqual, tname):
            return True
        cmod = _TYPE_MODULE_GET(cls, type)
        if isinstance(cmod, str) and isinstance(cqual, str):
            mod_s = str.__str__(cmod)
            qual_s = str.__str__(cqual)
            if str.__eq__(f"{mod_s}.{qual_s}", tname) is True:
                return True
            if isinstance(cname, str) and (
                str.__eq__(f"{mod_s}.{str.__str__(cname)}", tname) is True
            ):
                return True
    return False


def _find_proxy_matching_classes(tname: str) -> list[type]:
    matches: list[type] = []
    pending: list[type] = [object]
    seen: set[int] = set()
    while pending:
        cur = pending.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        with suppress(TypeError):
            pending.extend(type.__subclasses__(cur))
        if cur is not object and _class_matches_proxy_name(cur, tname):
            matches.append(cur)
    return matches


def _raw_mro_attr(cls: type, name: str) -> object:
    for base in _safe_mro(cls):
        bdict = _safe_class_dict(base)
        if name in bdict:
            return bdict[name]
    return None


def _class_allows_safe_sizeof(cls: type) -> bool:
    ga = _raw_mro_attr(cls, "__getattribute__")
    if all(ga is not safe for safe in _SAFE_GETATTRIBUTES):
        return False
    return _type_in(
        type(_raw_mro_attr(cls, "__sizeof__")),
        _BUILTIN_METHOD_DESC_TYPES,
    )


def _proxy_target_verified(node: object, target: object) -> bool:
    with suppress(TypeError):
        return any(wr is node for wr in weakref.getweakrefs(target))
    return False


def _get_cached_proxy_referent(node: object) -> object:
    pid = id(node)
    with _PROXY_REFERENT_CACHE_LOCK:
        target_ref = _PROXY_REFERENT_CACHE.get(pid)
    if target_ref is None:
        return None
    target = target_ref()
    if target is not None and _proxy_target_verified(node, target):
        return target
    return None


def _store_cached_proxy_referent(node: object, target: object) -> None:
    pid = id(node)

    def _discard(ref: object, _pid: int = pid) -> None:
        if _PROXY_REFERENT_CACHE_LOCK is None or _PROXY_REFERENT_CACHE is None:
            return
        with _PROXY_REFERENT_CACHE_LOCK:
            if _PROXY_REFERENT_CACHE.get(_pid) is ref:
                _PROXY_REFERENT_CACHE.pop(_pid, None)

    try:
        t_ref = _InternalBranchRef(target, _discard)
    except TypeError:
        return
    with _PROXY_REFERENT_CACHE_LOCK:
        _PROXY_REFERENT_CACHE[pid] = t_ref


def _find_proxy_target_by_gc_addr(
    node: object, matches: list[type], target_addr: int
) -> object:
    for cls in matches:
        refs = gc.get_referrers(cls)
        try:
            for cand in refs:
                if (
                    id(cand) == target_addr
                    and type(cand) is cls
                    and _proxy_target_verified(node, cand)
                ):
                    return cand
        finally:
            refs.clear()
    return None


def _find_proxy_target_in_frames(node: object, target_addr: int) -> object:
    frame: types.FrameType | None = _GET_FRAME(2)
    try:
        depth = 0
        while frame is not None and depth < _FRAME_SCAN_MAX_DEPTH:
            depth += 1
            f_globals = frame.f_globals
            if type(f_globals) is dict:
                for val in dict.values(f_globals):
                    if id(val) == target_addr and _proxy_target_verified(node, val):
                        return val
            if not _PRE_PEP667_FRAMES:
                for val in frame.f_locals.values():
                    if id(val) == target_addr and _proxy_target_verified(node, val):
                        return val
            frame = frame.f_back
    finally:
        del frame
    return None


def _unwrap_proxy_via_sizeof(node: object, matches: list[type]) -> object:
    if not all(_class_allows_safe_sizeof(cls) for cls in matches):
        return None
    with suppress(ReferenceError):
        bound = cast("Any", node).__sizeof__
        if type(bound) is types.BuiltinMethodType:
            target = bound.__self__
            if _proxy_target_verified(node, target):
                _store_cached_proxy_referent(node, target)
                return target
    return None


def _unwrap_safe_proxy(node: object) -> object:
    """Return the referent of ``node`` without invoking untrusted hooks."""
    cached = _get_cached_proxy_referent(node)
    if cached is not None:
        return cached
    tname, target_addr = _parse_proxy_info(_proxy_raw_repr(node))
    matches = _find_proxy_matching_classes(tname) if tname else []
    if not matches:
        return None
    if target_addr is not None:
        found = _find_proxy_target_by_gc_addr(node, matches, target_addr)
        if found is None and gc.get_freeze_count() > 0:
            found = _find_proxy_target_in_frames(node, target_addr)
        if found is not None:
            _store_cached_proxy_referent(node, found)
            return found
    return _unwrap_proxy_via_sizeof(node, matches)


def _cache_proxy_referent_from_value(value: object) -> None:
    if _type_in(type(value), weakref.ProxyTypes) and _is_live_proxy(value):
        _unwrap_safe_proxy(value)


def _is_method_load_instr(instr: dis.Instruction) -> bool:
    if instr.opname == "LOAD_METHOD":
        return True
    return (
        _LOAD_ATTR_METHOD_BIT
        and instr.opname in {"LOAD_ATTR", "LOAD_SUPER_ATTR"}
        and bool(instr.arg is not None and instr.arg & 1)
    )


def _call_arg_depth_needed(op: str, arg: int | None) -> int:
    if op == "CALL":
        return arg or 0
    if op == "CALL_KW":
        return (arg or 0) + 1
    return 2 if bool((arg or 0) & 1) else 1


def _call_result_discarded(instrs: list[dis.Instruction], load_idx: int) -> bool:
    depth = 0
    n_instrs = len(instrs)
    end = min(n_instrs, load_idx + _MUTATOR_CALL_LOOKAHEAD)
    for pos in range(load_idx + 1, end):
        ins = instrs[pos]
        op = ins.opname
        if op in {"CALL", "CALL_KW", "CALL_FUNCTION_EX"}:
            if depth <= _call_arg_depth_needed(op, ins.arg):
                return pos + 1 < n_instrs and instrs[pos + 1].opname == "POP_TOP"
        elif op in _CALL_DISCARD_SKIP_OPS:
            continue
        elif "JUMP" in op or op in _CALL_DISCARD_STOP_OPS:
            return False
        try:
            depth += dis.stack_effect(ins.opcode, ins.arg)
        except ValueError:
            return False
        if depth < 0:
            return False
    return False


def _is_mutator_call_next(instrs: list[dis.Instruction], idx: int) -> bool:
    if idx + 1 >= len(instrs):
        return False
    nxt = instrs[idx + 1]
    return (
        _is_method_load_instr(nxt)
        and type(nxt.argval) is str
        and nxt.argval in _MUTATOR_ONLY_METHODS
        and _call_result_discarded(instrs, idx + 1)
    )


def _collect_attr_chain(instrs: list[dis.Instruction], idx: int) -> tuple[str, ...]:
    chain: list[str] = []
    pos = idx + 1
    n_instrs = len(instrs)
    while pos < n_instrs:
        nxt = instrs[pos]
        if nxt.opname not in _ATTR_LOAD_OPS or type(nxt.argval) is not str:
            break
        if _is_mutator_call_next(instrs, pos):
            break
        chain.append(cast("str", nxt.argval))
        pos += 1
    return tuple(chain)


@dataclass(frozen=True, slots=True)
class _CodeRefs:
    global_names: frozenset[str]
    attr_names: frozenset[str]
    global_chains: frozenset[tuple[str, tuple[str, ...]]]
    deref_chains: frozenset[tuple[str, tuple[str, ...]]]
    mutator_only_derefs: frozenset[str]
    mutator_only_params: frozenset[str]
    import_names: frozenset[str]
    import_froms: frozenset[str]
    has_dynamic: bool


@dataclass(slots=True)
class _CodeScanAccum:
    global_names: set[str]
    attr_names: set[str]
    global_chains: set[tuple[str, tuple[str, ...]]]
    deref_chains: set[tuple[str, tuple[str, ...]]]
    mutator_derefs: set[str]
    non_mutator_derefs: set[str]
    mutator_fasts: set[str]
    non_mutator_fasts: set[str]
    import_names: set[str]
    import_froms: set[str]


def _scan_var_load_op(
    instrs: list[dis.Instruction],
    idx: int,
    op: str,
    val: str,
    acc: _CodeScanAccum,
) -> None:
    is_mut = _is_mutator_call_next(instrs, idx)
    if op == "LOAD_GLOBAL":
        if not is_mut:
            acc.global_names.add(val)
            chain = _collect_attr_chain(instrs, idx)
            if chain:
                acc.global_chains.add((val, chain))
        return
    if op in {"LOAD_DEREF", "LOAD_CLASSDEREF"}:
        if is_mut:
            acc.mutator_derefs.add(val)
        else:
            acc.non_mutator_derefs.add(val)
            chain = _collect_attr_chain(instrs, idx)
            if chain:
                acc.deref_chains.add((val, chain))
        return
    if is_mut:
        acc.mutator_fasts.add(val)
    else:
        acc.non_mutator_fasts.add(val)


def _scan_code_op(
    instrs: list[dis.Instruction],
    idx: int,
    op: str,
    val: str,
    acc: _CodeScanAccum,
) -> None:
    if op in {"LOAD_GLOBAL", "LOAD_DEREF", "LOAD_CLASSDEREF"} or op in _FAST_LOAD_OPS:
        _scan_var_load_op(instrs, idx, op, val, acc)
    elif op in _ATTR_LOAD_OPS and not _is_mutator_call_next(instrs, idx):
        acc.attr_names.add(val)
    elif op == "IMPORT_NAME":
        acc.import_names.add(val)
    elif op == "IMPORT_FROM":
        acc.import_froms.add(val)
        acc.attr_names.add(val)


def _scan_code_instructions(
    instrs: list[dis.Instruction],
    acc: _CodeScanAccum,
) -> None:
    for idx, instr in enumerate(instrs):
        val = instr.argval
        if type(val) is str:
            _scan_code_op(instrs, idx, instr.opname, val, acc)


@lru_cache(maxsize=512)
def _code_referenced_names(code: types.CodeType) -> _CodeRefs:
    acc = _CodeScanAccum(
        set(), set(), set(), set(), set(), set(), set(), set(), set(), set()
    )
    pending: list[types.CodeType] = [code]
    seen_codes: set[int] = set()
    while pending:
        cur = pending.pop()
        cid = id(cur)
        if cid in seen_codes:
            continue
        seen_codes.add(cid)
        _scan_code_instructions(list(dis.get_instructions(cur)), acc)
        pending.extend(
            const for const in cur.co_consts if type(const) is types.CodeType
        )
    has_dynamic = bool((acc.global_names | acc.attr_names) & _DYNAMIC_CODE_ATTR_NAMES)
    return _CodeRefs(
        frozenset(acc.global_names),
        frozenset(acc.attr_names),
        frozenset(acc.global_chains),
        frozenset(acc.deref_chains),
        frozenset(acc.mutator_derefs - acc.non_mutator_derefs),
        frozenset(acc.mutator_fasts - acc.non_mutator_fasts),
        frozenset(acc.import_names),
        frozenset(acc.import_froms),
        has_dynamic,
    )


def _unwrap_callable_method(val: object) -> types.FunctionType | None:
    fn_obj: object = val
    for _ in range(4):
        ftype = type(fn_obj)
        if ftype is types.FunctionType:
            return cast("types.FunctionType", fn_obj)
        if ftype is classmethod or ftype is staticmethod:
            fn_obj = cast("Any", fn_obj).__func__
        elif _is_subclass_fast(ftype, property):
            fn_obj = cast(
                "types.GetSetDescriptorType", property.__dict__["fget"]
            ).__get__(fn_obj, property)
        elif ftype is _LRU_CACHE_WRAPPER_TYPE:
            fn_obj = cast("Any", fn_obj).__wrapped__
        elif ftype is cached_property:
            fn_obj = cast("cached_property[object]", fn_obj).func
        else:
            return None
    return (
        cast("types.FunctionType", fn_obj)
        if type(fn_obj) is types.FunctionType
        else None
    )


_SKIP_NAMESPACE_PREFIXES: tuple[str, ...] = (
    "builtins",
    "collections",
    "contextlib",
    "copy",
    "dis",
    "functools",
    "gc",
    "importlib",
    "inspect",
    "logging",
    "numpy",
    "operator",
    "os",
    "pandas",
    "policyengine_core",
    "pytest",
    "_pytest",
    "sys",
    "threading",
    "types",
    "typing",
    "weakref",
)


def _is_skipped_module_name(mod_name: object) -> bool:
    if not isinstance(mod_name, str):
        return False
    raw = str.__str__(mod_name)
    return any(
        raw == prefix or raw.startswith(f"{prefix}.")
        for prefix in _SKIP_NAMESPACE_PREFIXES
    )


def _is_attr_namespace(obj: object) -> bool:
    otype = type(obj)
    if _is_subclass_fast(otype, types.ModuleType):
        obj_dict = _own_instance_dict(obj)
        mod_name = dict.get(obj_dict, "__name__") if obj_dict is not None else None
        return not _is_skipped_module_name(mod_name)
    if _is_subclass_fast(otype, type):
        cls = cast("type", obj)
        if _skip_proxy_walk_type(cls):
            return False
        return not _is_skipped_module_name(_safe_class_dict(cls).get("__module__"))
    return False


def _namespace_attr_lookup(root: object, aname: str) -> object:
    if _is_subclass_fast(type(root), types.ModuleType):
        cdict = _own_instance_dict(root)
        if cdict is not None and dict.__contains__(cdict, aname):
            return dict.__getitem__(cdict, aname)
        return None
    if _is_subclass_fast(type(root), type):
        return _raw_mro_attr(cast("type", root), aname)
    return None


def _record_global_target(
    gval: object,
    seen_funcs: set[int],
    pending: list[types.FunctionType],
    values: list[object],
) -> None:
    if gval is None:
        return
    g_fn = _unwrap_callable_method(gval)
    if g_fn is not None:
        if id(g_fn) not in seen_funcs and not _str_eq_safe(g_fn.__module__, __name__):
            pending.append(g_fn)
    elif not _type_in(type(gval), _LEAF_SKIP_TYPES) and not _is_descriptor_obj(gval):
        values.append(gval)


def _walk_namespace_attrs(
    root: object,
    names: Iterable[str],
    seen_ns: set[int],
    target_ctx: tuple[set[int], list[types.FunctionType], list[object]],
) -> None:
    if not _is_attr_namespace(root) or len(seen_ns) >= _MAX_CALLABLE_WALK:
        return
    rid = id(root)
    if rid in seen_ns:
        return
    seen_ns.add(rid)
    seen_funcs, pending, values = target_ctx
    name_list = tuple(names)
    for aname in name_list:
        nxt_val = _namespace_attr_lookup(root, aname)
        if nxt_val is None:
            continue
        _record_global_target(nxt_val, seen_funcs, pending, values)
        if _is_attr_namespace(nxt_val):
            _walk_namespace_attrs(nxt_val, name_list, seen_ns, target_ctx)


def _walk_module_attr_chain(
    root: object,
    chain: tuple[str, ...],
    seen_funcs: set[int],
    pending: list[types.FunctionType],
    values: list[object],
) -> None:
    if not _is_attr_namespace(root):
        return
    cur: object = root
    for aname in chain:
        nxt_val = _namespace_attr_lookup(cur, aname)
        if nxt_val is None:
            break
        cur = nxt_val
        _record_global_target(cur, seen_funcs, pending, values)


def _collect_fn_globals(
    fn: types.FunctionType,
    refs: _CodeRefs,
    seen_ns: set[int],
    target_ctx: tuple[set[int], list[types.FunctionType], list[object]],
) -> None:
    seen_funcs, pending, values = target_ctx
    fn_globals = fn.__globals__ if type(fn.__globals__) is dict else None
    all_attrs = refs.attr_names | refs.import_froms
    if fn_globals is not None:
        for gname in refs.global_names:
            if dict.__contains__(fn_globals, gname):
                gval = dict.__getitem__(fn_globals, gname)
                _record_global_target(gval, seen_funcs, pending, values)
                if all_attrs and _is_attr_namespace(gval):
                    _walk_namespace_attrs(gval, all_attrs, seen_ns, target_ctx)
        for gname, chain in refs.global_chains:
            if dict.__contains__(fn_globals, gname):
                _walk_module_attr_chain(
                    dict.__getitem__(fn_globals, gname),
                    chain,
                    seen_funcs,
                    pending,
                    values,
                )
    for mod_name in refs.import_names:
        mod = sys.modules.get(mod_name)
        if mod is not None and all_attrs:
            _walk_namespace_attrs(mod, all_attrs, seen_ns, target_ctx)


def _record_target_and_attrs(
    val: object,
    all_attrs: frozenset[str],
    seen_ns: set[int],
    target_ctx: tuple[set[int], list[types.FunctionType], list[object]],
) -> None:
    seen_funcs, pending, values = target_ctx
    _record_global_target(val, seen_funcs, pending, values)
    if all_attrs and _is_attr_namespace(val):
        _walk_namespace_attrs(val, all_attrs, seen_ns, target_ctx)


def _collect_fn_default_targets(
    fn: types.FunctionType,
    refs: _CodeRefs,
    seen_ns: set[int],
    target_ctx: tuple[set[int], list[types.FunctionType], list[object]],
) -> None:
    code = fn.__code__
    all_attrs = refs.attr_names | refs.import_froms
    defaults = fn.__defaults__
    if defaults:
        arg_names = code.co_varnames[: code.co_argcount]
        offset = len(arg_names) - len(defaults)
        for idx, dval in enumerate(defaults):
            pname = arg_names[offset + idx] if offset + idx >= 0 else ""
            if pname not in refs.mutator_only_params:
                _record_target_and_attrs(dval, all_attrs, seen_ns, target_ctx)
    if fn.__kwdefaults__:
        for kname, kval in dict.items(fn.__kwdefaults__):
            if kname not in refs.mutator_only_params:
                _record_target_and_attrs(kval, all_attrs, seen_ns, target_ctx)


def _collect_fn_closure_targets(
    fn: types.FunctionType,
    refs: _CodeRefs,
    seen_ns: set[int],
    target_ctx: tuple[set[int], list[types.FunctionType], list[object]],
) -> None:
    seen_funcs, pending, values = target_ctx
    closure = fn.__closure__ or ()
    freevars = fn.__code__.co_freevars
    all_attrs = refs.attr_names | refs.import_froms
    for idx, cell in enumerate(closure):
        fname = freevars[idx] if idx < len(freevars) else ""
        if fname and fname in refs.mutator_only_derefs:
            continue
        with suppress(ValueError):
            cval = cell.cell_contents
            _record_target_and_attrs(cval, all_attrs, seen_ns, target_ctx)
            for dname, chain in refs.deref_chains:
                if dname == fname:
                    _walk_module_attr_chain(cval, chain, seen_funcs, pending, values)
    _collect_fn_default_targets(fn, refs, seen_ns, target_ctx)


def _expand_callable_dependencies(
    seed_funcs: Iterable[types.FunctionType],
) -> tuple[list[object], set[str], bool]:
    """Walk lookup methods, wrappers, and helpers to collect values and attrs."""
    values: list[object] = []
    attr_names: set[str] = set()
    has_dynamic = False
    pending: list[types.FunctionType] = list(seed_funcs)
    seen_funcs: set[int] = set()
    seen_ns: set[int] = set()
    target_ctx = (seen_funcs, pending, values)
    while pending and len(seen_funcs) < _MAX_CALLABLE_WALK:
        fn = pending.pop()
        fid = id(fn)
        if fid in seen_funcs:
            continue
        seen_funcs.add(fid)
        refs = _code_referenced_names(fn.__code__)
        attr_names.update(refs.attr_names)
        has_dynamic = has_dynamic or refs.has_dynamic
        fn_dict = _own_instance_dict(fn)
        w_fn = (
            _unwrap_callable_method(dict.get(fn_dict, "__wrapped__"))
            if fn_dict is not None
            else None
        )
        if w_fn is not None and id(w_fn) not in seen_funcs:
            pending.append(w_fn)
        _collect_fn_closure_targets(fn, refs, seen_ns, target_ctx)
        _collect_fn_globals(fn, refs, seen_ns, target_ctx)
    return values, attr_names, has_dynamic


def _function_global_values(fn: types.FunctionType) -> list[object]:
    values, _attr_names, _has_dynamic = _expand_callable_dependencies((fn,))
    return values


def _collect_lookup_method_functions(
    obj_type: type,
    method_names: tuple[str, ...],
) -> tuple[list[object], set[str], bool]:
    values: list[object] = []
    attr_names: set[str] = set()
    has_dynamic = False
    seen_funcs: set[int] = set()
    pending_names: list[str] = list(method_names)
    checked_names: set[str] = set()
    while pending_names:
        mname = pending_names.pop()
        if mname in checked_names:
            continue
        checked_names.add(mname)
        for base in _safe_mro(obj_type):
            if _skip_proxy_walk_type(base):
                continue
            raw_attr = _safe_class_dict(base).get(mname)
            fn = _unwrap_callable_method(raw_attr)
            if fn is None or id(fn) in seen_funcs:
                continue
            seen_funcs.add(id(fn))
            fn_vals, fn_attrs, dyn = _expand_callable_dependencies((fn,))
            values.extend(fn_vals)
            attr_names.update(fn_attrs)
            if dyn:
                has_dynamic = True
            pending_names.extend(
                next_name for next_name in fn_attrs if next_name not in checked_names
            )
    return values, attr_names, has_dynamic


@dataclass(slots=True)
class _AttrResolveState:
    obj: object
    items: list[object]
    pending_attrs: list[str]
    seen_attrs: set[str]
    seen_vals: set[int]
    skip_attrs: frozenset[str] = frozenset()
    fallback_done: bool = False
    depth: int = 0


def _trigger_attr_fallback(state: _AttrResolveState, target: object) -> None:
    if target is state.obj:
        if state.fallback_done:
            return
        state.fallback_done = True
    state.items.extend(_fallback_class_and_instance_values(target, state.skip_attrs))


def _expand_bound_method_attr(
    state: _AttrResolveState, method: types.MethodType
) -> None:
    m_self = method.__self__
    m_fn = _unwrap_callable_method(method.__func__)
    if m_fn is not None:
        fn_vals, fn_attrs, fn_dyn = _expand_callable_dependencies((m_fn,))
        state.items.extend(fn_vals)
        if m_self is state.obj:
            state.pending_attrs.extend(a for a in fn_attrs if a not in state.seen_attrs)
        if fn_dyn and m_self is not None:
            _trigger_attr_fallback(state, m_self)
    if m_self is not None and m_self is not state.obj:
        state.items.append(m_self)


def _expand_partial_attr(state: _AttrResolveState, part: partial[object]) -> None:
    if any(part.func is fn for fn in _DYNAMIC_BUILTIN_FUNCS):
        target = part.args[0] if part.args else state.obj
        _trigger_attr_fallback(state, target)
    _append_resolved_attr_value(state, part.func)
    for arg in part.args:
        _append_resolved_attr_value(state, arg)
    if part.keywords:
        for kw_val in dict.values(part.keywords):
            _append_resolved_attr_value(state, kw_val)


def _expand_callable_object_attr(
    state: _AttrResolveState, val: object, vtype: type
) -> None:
    if (
        state.depth >= _MAX_CALLABLE_OBJ_DEPTH
        or val is state.obj
        or _type_in(vtype, _LEAF_SKIP_TYPES)
        or _type_in(vtype, _NON_MAPPING_SKIP_TYPES)
        or _is_subclass_fast(vtype, Simulation)
        or _skip_proxy_walk_type(vtype)
    ):
        return
    call_desc = _raw_mro_attr(vtype, "__call__")
    if _unwrap_callable_method(call_desc) is None:
        return
    state.items.extend(
        _lookup_override_values(
            val,
            vtype,
            ("__call__",),
            seen_vals=state.seen_vals,
            depth=state.depth + 1,
        )
    )


def _append_resolved_attr_value(state: _AttrResolveState, val: object) -> None:
    if val is None:
        return
    vid = id(val)
    if vid in state.seen_vals:
        return
    state.seen_vals.add(vid)
    vtype = type(val)
    if vtype is types.FunctionType:
        fn_vals, fn_attrs, fn_dyn = _expand_callable_dependencies(
            (cast("types.FunctionType", val),)
        )
        state.items.extend(fn_vals)
        state.pending_attrs.extend(a for a in fn_attrs if a not in state.seen_attrs)
        if fn_dyn:
            _trigger_attr_fallback(state, state.obj)
    elif vtype is types.MethodType:
        _expand_bound_method_attr(state, cast("types.MethodType", val))
    elif vtype is partial:
        _expand_partial_attr(state, cast("partial[object]", val))
    elif vtype is operator.attrgetter:
        state.items.extend(
            _attrgetter_backing_values(
                state.obj, cast("operator.attrgetter", val), state.skip_attrs
            )
        )
    elif vtype is _LRU_CACHE_WRAPPER_TYPE:
        unwrapped = _unwrap_callable_method(val)
        if unwrapped is not None:
            _append_resolved_attr_value(state, unwrapped)
    else:
        state.items.append(val)
        _expand_callable_object_attr(state, val, vtype)


def _resolve_raw_attr_values(
    obj: object,
    raw_values: Iterable[object],
    skip_attrs: frozenset[str] = frozenset(),
    seen_vals: set[int] | None = None,
    depth: int = 0,
) -> list[object]:
    active_seen = seen_vals if seen_vals is not None else set()
    active_seen.add(id(obj))
    state = _AttrResolveState(
        obj=obj,
        items=[],
        pending_attrs=[],
        seen_attrs=set(),
        seen_vals=active_seen,
        skip_attrs=skip_attrs,
        depth=depth,
    )
    for val in raw_values:
        _append_resolved_attr_value(state, val)
    _drain_attr_resolve_state(state, type(obj))
    return state.items


def _expand_class_desc_attr(
    state: _AttrResolveState,
    obj_type: type,
    name: str,
    desc: object,
) -> None:
    if type(desc) is types.MemberDescriptorType:
        with suppress(AttributeError, TypeError):
            val = cast("types.MemberDescriptorType", desc).__get__(state.obj, obj_type)
            _append_resolved_attr_value(state, val)
    elif _is_subclass_fast(type(desc), property):
        for pval in _property_backing_values(
            state.obj, cast("property", desc), state.skip_attrs | frozenset({name})
        ):
            _append_resolved_attr_value(state, pval)
    else:
        m_fn = _unwrap_callable_method(desc)
        if m_fn is not None:
            _append_resolved_attr_value(state, m_fn)
        elif not _is_descriptor_obj(desc) and not _type_in(
            type(desc), _LEAF_SKIP_TYPES
        ):
            _append_resolved_attr_value(state, desc)


def _walk_getattr_override(state: _AttrResolveState, obj_type: type) -> None:
    if _static_class_attr(obj_type, "__getattr__") is None:
        return
    ga_vals, ga_attrs, ga_dyn = _collect_lookup_method_functions(
        obj_type, ("__getattr__",)
    )
    for gval in ga_vals:
        _append_resolved_attr_value(state, gval)
    if ga_dyn:
        _trigger_attr_fallback(state, state.obj)
    else:
        state.pending_attrs.extend(a for a in ga_attrs if a not in state.seen_attrs)


def _drain_attr_resolve_state(
    state: _AttrResolveState,
    obj_type: type,
    *,
    allow_getattr: bool = True,
) -> None:
    obj_dict = _own_instance_dict(state.obj)
    walked_getattr = not allow_getattr
    while state.pending_attrs:
        name = state.pending_attrs.pop()
        if name in state.seen_attrs or name in state.skip_attrs:
            continue
        state.seen_attrs.add(name)
        if obj_dict is not None and dict.__contains__(obj_dict, name):
            _append_resolved_attr_value(state, dict.__getitem__(obj_dict, name))
            continue
        desc = _static_class_attr(obj_type, name)
        if desc is not None:
            _expand_class_desc_attr(state, obj_type, name, desc)
        elif not walked_getattr:
            walked_getattr = True
            _walk_getattr_override(state, obj_type)


def _lookup_override_values(
    obj: object,
    obj_type: type,
    method_names: tuple[str, ...],
    *,
    seen_vals: set[int] | None = None,
    depth: int = 0,
) -> list[object]:
    values, attr_names, has_dynamic = _collect_lookup_method_functions(
        obj_type, method_names
    )
    active_seen = seen_vals if seen_vals is not None else set()
    active_seen.add(id(obj))
    if has_dynamic:
        inst_resolved = _resolve_raw_attr_values(
            obj,
            [*values, *_fallback_instance_values(obj)],
            seen_vals=active_seen,
            depth=depth,
        )
        return [*inst_resolved, *_fallback_class_and_instance_values(obj)]
    state = _AttrResolveState(
        obj=obj,
        items=[],
        pending_attrs=list(attr_names),
        seen_attrs=set(),
        seen_vals=active_seen,
        depth=depth,
    )
    for val in values:
        _append_resolved_attr_value(state, val)
    _drain_attr_resolve_state(
        state, obj_type, allow_getattr="__getattr__" not in method_names
    )
    return state.items


def _fallback_class_and_instance_values(
    obj: object,
    skip_attrs: frozenset[str] = frozenset(),
    extra_values: Iterable[object] = (),
) -> list[object]:
    values = list(extra_values)
    values.extend(_fallback_instance_values(obj, skip_attrs))
    for base in _safe_mro(type(obj)):
        if _skip_proxy_walk_type(base):
            continue
        for key, val in _safe_class_dict(base).items():
            if key in skip_attrs or (
                type(key) is str
                and key.startswith("__")
                and key.endswith("__")
                and key not in _LOOKUP_DUNDER_NAMES
            ):
                continue
            fn_obj = _unwrap_callable_method(val)
            if fn_obj is not None:
                refs = _code_referenced_names(fn_obj.__code__)
                values.extend(
                    _closure_values(
                        fn_obj, refs.mutator_only_derefs, refs.mutator_only_params
                    )
                )
                values.extend(_function_global_values(fn_obj))
            elif (
                val is not None
                and not _is_descriptor_obj(val)
                and not _type_in(type(val), _LEAF_SKIP_TYPES)
            ):
                values.append(val)
    return values


def _property_backing_values(
    obj: object,
    prop: property,
    skip_attrs: frozenset[str] = frozenset(),
) -> list[object]:
    fget = cast("types.GetSetDescriptorType", property.__dict__["fget"]).__get__(
        prop, property
    )
    if type(fget) is operator.attrgetter:
        return _attrgetter_backing_values(
            obj, cast("operator.attrgetter", fget), skip_attrs
        )
    if type(fget) is not types.FunctionType:
        return _fallback_class_and_instance_values(obj, skip_attrs)
    fget_fn = cast("types.FunctionType", fget)
    names = fget_fn.__code__.co_names
    fget_globals = fget_fn.__globals__ if type(fget_fn.__globals__) is dict else None
    if names and all(name in _DYNAMIC_LOOKUP_NAMES for name in names):
        refs = _code_referenced_names(fget_fn.__code__)
        values = _closure_values(
            fget_fn, refs.mutator_only_derefs, refs.mutator_only_params
        )
        const_names = [
            c
            for c in (*fget_fn.__code__.co_consts, *values)
            if type(c) is str and c not in skip_attrs
        ]
        if const_names:
            found = _lookup_property_names(obj, const_names, fget_globals)
            raw_vals = (
                _fallback_class_and_instance_values(obj, skip_attrs, values)
                if found is None
                else values + found
            )
            return _resolve_raw_attr_values(obj, raw_vals, skip_attrs)
    values, attr_names, has_dynamic = _expand_callable_dependencies((fget_fn,))
    if has_dynamic or any(name in _OPAQUE_CODE_NAMES for name in names):
        return _resolve_raw_attr_values(
            obj,
            _fallback_class_and_instance_values(obj, skip_attrs, values),
            skip_attrs,
        )
    filtered_attrs = [
        n
        for n in attr_names
        if n not in _PROPERTY_HELPER_METHOD_NAMES and n not in skip_attrs
    ]
    state = _AttrResolveState(
        obj=obj,
        items=[],
        pending_attrs=filtered_attrs,
        seen_attrs=set(),
        seen_vals=set(),
        skip_attrs=skip_attrs,
    )
    for val in values:
        _append_resolved_attr_value(state, val)
    _drain_attr_resolve_state(state, type(obj))
    return state.items


def _attr_backing_values(
    obj: object,
    attr: str,
    skip_attrs: frozenset[str] = frozenset(),
) -> list[object]:
    if _has_custom_getattribute(obj):
        raw = [
            *_lookup_override_values(obj, type(obj), ("__getattribute__",)),
            *_fallback_class_and_instance_values(obj, skip_attrs),
        ]
        return _resolve_raw_attr_values(obj, raw, skip_attrs)
    desc = _static_class_attr(type(obj), attr)
    if _is_subclass_fast(type(desc), property):
        return _property_backing_values(obj, cast("property", desc), skip_attrs)
    if (
        desc is not None
        and _is_descriptor_obj(desc)
        and type(desc) is not types.MemberDescriptorType
    ):
        return _fallback_instance_values(obj, skip_attrs)
    raw = _safe_raw_attr(obj, attr)
    if raw is not None:
        return [raw]
    if _static_class_attr(type(obj), "__getattr__") is not None:
        return _lookup_override_values(obj, type(obj), ("__getattr__",))
    return []


def _is_live_proxy(proxy: object) -> bool:
    raw = _proxy_raw_repr(proxy)
    return bool(raw) and not raw.endswith("; dead>") and " to NoneType at " not in raw


def _resolve_proxy_in_sim(proxy: object, sim: object) -> object:
    sim_dict = _own_instance_dict(sim)
    if sim_dict is None:
        return None
    for val in dict.values(sim_dict):
        if val is None or val is proxy or _type_in(type(val), _LEAF_SKIP_TYPES):
            continue
        with suppress(TypeError):
            if any(wr is proxy for wr in weakref.getweakrefs(val)):
                return val
    return None


def _all_sim_weakref_ids(sim_refs: tuple[weakref.ref[object], ...]) -> set[int]:
    ids: set[int] = set()
    for sim_ref in sim_refs:
        sim = sim_ref()
        if sim is not None:
            for wr in weakref.getweakrefs(sim):
                ids.add(id(wr))
    return ids


_STD_MAPPING_GETS: tuple[object, ...] = (
    dict.get,
    OrderedDict.get,
    UserDict.get,
    ChainMap.get,
    weakref.WeakValueDictionary.get,
    Mapping.get,
)


def _mapping_override_values(
    node: object,
    node_type: type,
    base_getitems: tuple[object, ...],
    extra_methods: tuple[str, ...] = (),
) -> list[object]:
    getitem = _static_class_attr(node_type, "__getitem__")
    override_names: list[str] = []
    if all(getitem is not base for base in base_getitems):
        override_names.append("__getitem__")
    get_method = _static_class_attr(node_type, "get")
    if get_method is not None and all(
        get_method is not base for base in _STD_MAPPING_GETS
    ):
        override_names.append("get")
    override_names.extend(
        mname
        for mname in extra_methods
        if _static_class_attr(node_type, mname) is not None
    )
    if not override_names:
        return []
    return _lookup_override_values(node, node_type, tuple(override_names))


def _expand_exact_mapping_node(node: object, node_type: type) -> list[object] | None:
    if node_type is dict or node_type is OrderedDict:
        return list(dict.values(cast("dict[object, object]", node)))
    if node_type is weakref.WeakValueDictionary or node_type is UserDict:
        obj_dict = object.__getattribute__(node, "__dict__")
        raw = dict.get(obj_dict, "data") if type(obj_dict) is dict else None
        return [raw] if raw is not None else []
    if node_type is ChainMap:
        obj_dict = object.__getattribute__(node, "__dict__")
        raw = dict.get(obj_dict, "maps") if type(obj_dict) is dict else None
        return [raw] if raw is not None else []
    return None


def _expand_mapping_node(node: object, node_type: type) -> list[object] | None:
    exact = _expand_exact_mapping_node(node, node_type)
    if exact is not None:
        return exact
    if _is_subclass_fast(node_type, dict):
        items = list(dict.values(cast("dict[object, object]", node)))
        items.extend(
            _mapping_override_values(
                node,
                node_type,
                (dict.__getitem__, OrderedDict.__getitem__),
                ("__missing__",),
            )
        )
        return items
    if _is_subclass_fast(node_type, weakref.WeakValueDictionary):
        items = _attr_backing_values(node, "data")
        items.extend(
            _mapping_override_values(
                node,
                node_type,
                (weakref.WeakValueDictionary.__getitem__,),
            )
        )
        return items
    if _is_subclass_fast(node_type, UserDict):
        items = _attr_backing_values(node, "data")
        items.extend(
            _mapping_override_values(
                node,
                node_type,
                (UserDict.__getitem__,),
                ("__missing__",),
            )
        )
        return items
    if _is_subclass_fast(node_type, ChainMap):
        items = _attr_backing_values(node, "maps")
        items.extend(
            _mapping_override_values(
                node,
                node_type,
                (ChainMap.__getitem__,),
                ("__missing__",),
            )
        )
        return items
    return None


def _expand_sequence_node(node: object, node_type: type) -> list[object] | None:
    if _is_subclass_fast(node_type, list):
        return list(list.__iter__(cast("list[object]", node)))
    if _is_subclass_fast(node_type, tuple):
        return list(tuple.__iter__(cast("tuple[object, ...]", node)))
    if _is_subclass_fast(node_type, deque):
        return list(deque.__iter__(cast("deque[object]", node)))
    return None


def _proxy_raw_repr(node: object) -> str:
    ntype = type(node)
    if ntype is weakref.ProxyType:
        return weakref.ProxyType.__repr__(cast("Any", node))
    if ntype is weakref.CallableProxyType:
        return weakref.CallableProxyType.__repr__(cast("Any", node))
    return ""


def _expand_standard_proxy(node: object) -> list[object] | None:
    target = _unwrap_safe_proxy(node)
    return [target] if target is not None else None


def _expand_proxy_node(
    node: object,
    sim: object,
    live_proxies: set[int],
    sim_refs: tuple[weakref.ref[object], ...],
    sim_wr_cache: list[set[int] | None],
) -> list[object]:
    if not _is_live_proxy(node):
        return []
    if sim_wr_cache[0] is None:
        sim_wr_cache[0] = _all_sim_weakref_ids(sim_refs)
    if id(node) in sim_wr_cache[0]:
        return []
    resolved = _resolve_proxy_in_sim(node, sim)
    if resolved is not None:
        return [resolved]
    std_children = _expand_standard_proxy(node)
    if std_children is not None:
        return std_children
    live_proxies.add(id(node))
    return []


def _expand_registry_node(
    node: object,
    sim: object,
    live_proxies: set[int],
    sim_refs: tuple[weakref.ref[object], ...],
    sim_wr_cache: list[set[int] | None],
) -> list[object]:
    node_type = type(node)
    if (
        _type_in(node_type, _LEAF_SKIP_TYPES)
        or _type_in(node_type, _NON_MAPPING_SKIP_TYPES)
        or _is_subclass_fast(node_type, Simulation)
    ):
        return []
    if _type_in(node_type, weakref.ProxyTypes):
        return _expand_proxy_node(node, sim, live_proxies, sim_refs, sim_wr_cache)
    if node_type is types.MappingProxyType:
        return list(gc.get_referents(node))
    expanded = _expand_mapping_node(node, node_type)
    if expanded is None:
        expanded = _expand_sequence_node(node, node_type)
    if expanded is not None:
        return expanded
    if _static_class_attr(node_type, "__getitem__") is not None:
        override_vals = _lookup_override_values(
            node, node_type, ("__getitem__", "__missing__")
        )
        if override_vals:
            return override_vals
    return _fallback_instance_values(node)


def _registry_contains_weakref(
    sim: object,
    target_wr_ids: set[int],
    live_proxies: set[int],
    sim_refs: tuple[weakref.ref[object], ...],
    sim_wr_cache: list[set[int] | None],
) -> bool:
    sim_dict = _plain_sim_dict(sim)
    if sim_dict is not None:
        raw = dict.get(sim_dict, "branches")
        if type(raw) is dict:
            if not raw:
                return False
            roots: list[object] = list(dict.values(raw))
        elif raw is None:
            return False
        else:
            roots = [raw]
    else:
        roots = _attr_backing_values(sim, "branches", _NON_REGISTRY_SIM_ATTRS)
        if not roots:
            return False
    seen: set[int] = set()
    stack: list[object] = list(roots)
    while stack:
        node = stack.pop()
        if node is None:
            continue
        nid = id(node)
        if nid in target_wr_ids:
            return True
        if nid in seen:
            continue
        seen.add(nid)
        stack.extend(
            _expand_registry_node(node, sim, live_proxies, sim_refs, sim_wr_cache)
        )
    return False


def _ephemeral_singleton_refcount(ref: object) -> int:
    return sys.getrefcount(ref)


def _measure_ephemeral_referrer_max_refs() -> int:
    """Measure ``sys.getrefcount`` for an ephemeral singleton referrer tuple."""
    sentinel = object()
    referrers: list[object] = [(sentinel,)]
    rc = 0
    for ref in referrers:
        rc = _ephemeral_singleton_refcount(ref)
    referrers.clear()
    return rc


def _measure_node_rc_overhead() -> int:
    """Measure ``sys.getrefcount`` overhead for an indexed node local."""

    def _probe(nodes: list[object], idx: int) -> int:
        node = nodes[idx]
        return sys.getrefcount(node)

    return _probe([object()], 0) - 1


_EPHEMERAL_REFERRER_MAX_REFS: int = _measure_ephemeral_referrer_max_refs()
_NODE_RC_OVERHEAD: int = _measure_node_rc_overhead()
_BORROWED_ARG_FRAMES: bool = sys.version_info >= (3, 14)
_PRE_PEP667_FRAMES: bool = sys.version_info < (3, 13)
_CO_NEWLOCALS: int = 0x0002
_WEAKREF_CALLBACK_DESC = cast(
    "types.MemberDescriptorType",
    weakref.ReferenceType.__dict__["__callback__"],
)
_PROXY_WALK_SKIP_TYPES = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    types.FrameType,
    types.ModuleType,
    types.MethodType,
    types.CodeType,
    types.TracebackType,
    _SimulationTrack,
)
_FROZEN_BOUNDARY_STOP_TYPES = (
    types.FrameType,
    types.ModuleType,
    types.FunctionType,
    types.MethodType,
    types.CellType,
    types.CodeType,
    types.TracebackType,
)
_PROXY_WALK_SKIP_CLASS_IDS = frozenset(
    id(cls)
    for cls in (
        object,
        type,
        dict,
        list,
        tuple,
        set,
        frozenset,
        weakref.WeakValueDictionary,
        UserDict,
        ChainMap,
    )
)
_PROXY_WALK_MAX_DEPTH = 64


def _weakref_callback_raw(wr: object) -> object:
    if not _is_subclass_fast(type(wr), weakref.ReferenceType):
        return None
    with suppress(TypeError):
        return _WEAKREF_CALLBACK_DESC.__get__(wr, weakref.ReferenceType)
    return None


def _is_finalize_weakref(wr: object) -> bool:
    return type(_weakref_callback_raw(wr)) is weakref.finalize


def _skip_proxy_walk_type(cls: type) -> bool:
    if id(cls) in _PROXY_WALK_SKIP_CLASS_IDS or _is_subclass_fast(cls, Simulation):
        return True
    return _str_eq_safe(_safe_class_dict(cls).get("__module__"), "builtins")


def _seed_callback_targets(
    other_wrs: list[object],
    live_proxies: set[int],
    seen: set[int],
    frontier_nodes: list[object],
    frontier_track: list[bool],
) -> bool:
    for wr in other_wrs:
        cb = _weakref_callback_raw(wr)
        if type(cb) is not types.FunctionType:
            continue
        for val in _closure_values(cast("types.FunctionType", cb)):
            if not _is_subclass_fast(type(val), weakref.ReferenceType):
                continue
            target = weakref.ReferenceType.__call__(
                cast("weakref.ReferenceType[object]", val)
            )
            if target is None or id(target) in seen:
                continue
            with suppress(TypeError):
                if any(id(pw) in live_proxies for pw in weakref.getweakrefs(target)):
                    return True
            seen.add(id(target))
            frontier_nodes.append(target)
            frontier_track.append(True)
    return False


_GET_FRAME: Callable[[int], types.FrameType] = cast(
    "Callable[[int], types.FrameType]", sys.__dict__["_getframe"]
)


_LOCALS_UNALIASED_REFCOUNT = 3


def _frame_may_alias_locals(frame: types.FrameType) -> bool:
    if sys.gettrace() is not None:
        return True
    return bool(set(frame.f_code.co_names) & _LOCALS_ALIAS_NAMES)


def _count_stack_local_refs(
    node: object,
    skip_frame_ids: set[int],
    target_obj: object = None,
) -> int:
    """Count pure stack-local strong references to ``node`` across active frames."""
    del target_obj
    count = 0
    frame: types.FrameType | None = _GET_FRAME(2)
    try:
        depth = 0
        while frame is not None and depth < _PROXY_WALK_MAX_DEPTH:
            depth += 1
            if id(frame) not in skip_frame_ids and not (
                _PRE_PEP667_FRAMES and _frame_may_alias_locals(frame)
            ):
                code = frame.f_code
                cell_or_free = code.co_cellvars + code.co_freevars
                start = (
                    code.co_argcount + code.co_kwonlyargcount
                    if _BORROWED_ARG_FRAMES
                    else 0
                )
                loc = frame.f_locals
                unaliased_loc = (
                    _PRE_PEP667_FRAMES
                    and type(loc) is dict
                    and loc is not frame.f_globals
                    and bool(code.co_flags & _CO_NEWLOCALS)
                    and sys.getrefcount(loc) <= _LOCALS_UNALIASED_REFCOUNT
                )
                if type(loc) is dict and loc is node:
                    count += 1
                for var_name in code.co_varnames[start:]:
                    if var_name not in cell_or_free and loc.get(var_name) is node:
                        count += 1
                if unaliased_loc:
                    for var_name in (*code.co_varnames, *cell_or_free):
                        loc.pop(var_name, None)
            frame = frame.f_back
        return count
    finally:
        del frame


def _count_container_refs(ref: object, node: object) -> int:
    rtype = type(ref)
    if rtype is list or rtype is tuple:
        count = 0
        for item in cast("Iterable[object]", ref):
            if item is node:
                count += 1
        return count
    if rtype is dict:
        count = 0
        for key, val in dict.items(cast("dict[object, object]", ref)):
            if key is node:
                count += 1
            if val is node:
                count += 1
        return count
    if rtype is set or rtype is frozenset:
        return 1
    if rtype is types.CellType:
        with suppress(ValueError):
            return 1 if cast("types.CellType", ref).cell_contents is node else 0
        return 0
    slot_hits = sum(1 for val in _slot_values(ref) if val is node)
    return slot_hits if slot_hits > 0 else 1


def _is_stack_local_only_weakref(
    other_wrs: list[object],
    idx: int,
    caller_frame_id: int,
    target_obj: object = None,
) -> bool:
    """Return True if every strong reference to ``other_wrs[idx]`` is a stack local."""
    wr = other_wrs[idx]
    rc = sys.getrefcount(wr)
    my_frame = _GET_FRAME(0)
    try:
        internal_refs = 0
        for item in other_wrs:
            if item is wr:
                internal_refs += 1
        if (_NODE_RC_OVERHEAD + internal_refs) >= rc:
            return True
        referrers = gc.get_referrers(wr)
        try:
            internal_ids = {id(other_wrs), id(my_frame), caller_frame_id}
            has_non_frame_ref = any(
                id(ref) not in internal_ids and type(ref) is not types.FrameType
                for ref in referrers
            )
        finally:
            referrers.clear()
        if has_non_frame_ref:
            return False
        if gc.get_freeze_count() == 0:
            return True
        stack_refs = _count_stack_local_refs(
            wr, {id(my_frame), caller_frame_id}, target_obj
        )
        return (_NODE_RC_OVERHEAD + internal_refs + stack_refs) >= rc
    finally:
        del my_frame


def _proxy_target_children(item: object, itype: type) -> list[object]:
    if itype is types.MappingProxyType:
        return list(gc.get_referents(item))
    children = _expand_mapping_node(item, itype)
    if children is not None:
        return children
    children = _expand_sequence_node(item, itype)
    if children is not None:
        return children
    return _fallback_class_and_instance_values(item)


def _proxy_target_contains_weakref(
    target: object,
    target_type: type,
    target_wr_ids: set[int],
    obj_id: int,
) -> bool:
    """Verify whether a proxied mapping's registry entries reach ``target_wr_ids``."""
    initial = _expand_mapping_node(target, target_type)
    if initial is None:
        return True
    seen: set[int] = {id(target)}
    stack: list[object] = list(initial)
    while stack:
        item = stack.pop()
        if item is None:
            continue
        iid = id(item)
        if iid in target_wr_ids or iid == obj_id:
            return True
        if iid in seen:
            continue
        itype = type(item)
        if _type_in(itype, weakref.ProxyTypes):
            std_children = _expand_standard_proxy(item)
            if std_children is not None:
                seen.add(iid)
                stack.extend(std_children)
                continue
            return True
        if (
            _type_in(itype, _LEAF_SKIP_TYPES)
            or _type_in(itype, _NON_MAPPING_SKIP_TYPES)
            or _is_subclass_fast(itype, Simulation)
        ):
            continue
        seen.add(iid)
        stack.extend(_proxy_target_children(item, itype))
    return False


def _is_ephemeral_singleton_referrer(ref: object, node: object) -> bool:
    return (
        type(ref) is tuple
        and len(cast("tuple[object, ...]", ref)) == 1
        and cast("tuple[object, ...]", ref)[0] is node
        and sys.getrefcount(ref) <= _EPHEMERAL_REFERRER_MAX_REFS
    )


def _is_frozen_registry_node(node_type: type) -> bool:
    return (
        _is_subclass_fast(node_type, weakref.ReferenceType)
        or _type_in(node_type, weakref.ProxyTypes)
        or _is_subclass_fast(node_type, dict)
        or _is_subclass_fast(node_type, UserDict)
        or _is_subclass_fast(node_type, ChainMap)
        or _is_subclass_fast(node_type, weakref.WeakValueDictionary)
        or _is_subclass_fast(node_type, list)
    )


def _should_skip_proxy_referrer(
    node_type: type, node: object, rtype: type, ref: object
) -> bool:
    if (
        _is_subclass_fast(node_type, weakref.ReferenceType)
        or _type_in(node_type, weakref.ProxyTypes)
    ) and (rtype is types.CellType or rtype is types.FunctionType):
        return True
    if node_type is types.CellType and rtype is not tuple:
        return True
    if node_type is types.FunctionType and not (
        _is_descriptor_obj(ref)
        or (
            rtype is dict
            and not dict.__contains__(cast("dict[object, object]", ref), "__builtins__")
        )
        or rtype is types.MappingProxyType
    ):
        return True
    if (
        node_type is dict
        and dict.__contains__(cast("dict[object, object]", node), "__builtins__")
        and rtype is not types.FunctionType
    ):
        return True
    return (
        rtype is _Frame
        or (_is_subclass_fast(rtype, type) and _skip_proxy_walk_type(cast("type", ref)))
        or _type_in(rtype, _PROXY_WALK_SKIP_TYPES)
        or _is_subclass_fast(rtype, Simulation)
    )


@dataclass(slots=True)
class _ProxyWalkState:
    obj: object
    live_proxies: set[int]
    target_wr_ids: set[int]
    seen: set[int]
    internal_ids: set[int]
    internal_frame_ids: set[int]
    extra_internal_lists: tuple[list[object], ...]
    check_frozen: bool


def _node_has_hidden_frozen_ref(
    state: _ProxyWalkState,
    frontier_nodes: list[object],
    node: object,
    rc: int,
    vis_refs: int,
) -> bool:
    internal_refs = 0
    for item in frontier_nodes:
        if item is node:
            internal_refs += 1
    for extra_list in state.extra_internal_lists:
        if extra_list is not frontier_nodes:
            for item in extra_list:
                if item is node:
                    internal_refs += 1
    if rc <= _NODE_RC_OVERHEAD + internal_refs + vis_refs:
        return False
    stack_refs = _count_stack_local_refs(node, state.internal_frame_ids, state.obj)
    return rc > (_NODE_RC_OVERHEAD + internal_refs + vis_refs + stack_refs)


def _expand_proxy_frontier_node(
    state: _ProxyWalkState,
    frontier_nodes: list[object],
    idx: int,
    next_frontier: tuple[list[object], list[bool]],
    *,
    track_frozen: bool,
) -> tuple[bool, bool]:
    node = frontier_nodes[idx]
    rc = sys.getrefcount(node)
    own_frame_id = id(_GET_FRAME(0))
    state.internal_ids.add(own_frame_id)
    state.internal_frame_ids.add(own_frame_id)
    node_type = type(node)
    next_nodes, next_track_flags = next_frontier
    referrers = gc.get_referrers(node)
    rr_id = id(referrers)
    state.seen.add(rr_id)
    state.internal_ids.add(rr_id)
    vis_refs = 0
    try:
        for ref in referrers:
            rid = id(ref)
            if rid in state.internal_ids or _is_ephemeral_singleton_referrer(ref, node):
                continue
            rtype = type(ref)
            if rtype is not types.FrameType and ref is not state.obj:
                vis_refs += _count_container_refs(ref, node)
            if rid in state.seen:
                continue
            if _should_skip_proxy_referrer(node_type, node, rtype, ref):
                continue
            with suppress(TypeError):
                if any(id(wr) in state.live_proxies for wr in weakref.getweakrefs(ref)):
                    if _proxy_target_contains_weakref(
                        ref, rtype, state.target_wr_ids, id(state.obj)
                    ):
                        return True, False
                    state.seen.add(rid)
                    continue
            state.seen.add(rid)
            next_nodes.append(ref)
            next_track_flags.append(
                track_frozen
                and not _type_in(rtype, _FROZEN_BOUNDARY_STOP_TYPES)
                and not _is_subclass_fast(rtype, type)
            )
    finally:
        referrers.clear()
    hit_frozen = (
        state.check_frozen
        and track_frozen
        and _is_frozen_registry_node(node_type)
        and _node_has_hidden_frozen_ref(state, frontier_nodes, node, rc, vis_refs)
    )
    return False, hit_frozen


def _weakref_reaches_proxy(
    obj: object,
    other_wrs: list[object],
    live_proxies: set[int],
    target_wr_ids: set[int],
    caller_ctx: tuple[tuple[int, ...], tuple[int, ...], tuple[list[object], ...]] = (
        (),
        (),
        (),
    ),
) -> bool:
    extra_internal_ids, extra_internal_frame_ids, extra_internal_lists = caller_ctx
    own_frame_id = id(_GET_FRAME(0))
    check_frozen = gc.get_freeze_count() > 0
    seen: set[int] = {
        id(obj),
        id(other_wrs),
        *extra_internal_ids,
        *(id(wr) for wr in other_wrs),
    }
    frontier_nodes: list[object] = list(other_wrs)
    frontier_track: list[bool] = [not _is_finalize_weakref(wr) for wr in other_wrs]
    internal_ids: set[int] = {
        own_frame_id,
        id(other_wrs),
        id(frontier_nodes),
        id(seen),
        *extra_internal_ids,
    }
    internal_frame_ids: set[int] = {own_frame_id, *extra_internal_frame_ids}
    seen.add(id(frontier_nodes))
    if _seed_callback_targets(
        other_wrs, live_proxies, seen, frontier_nodes, frontier_track
    ):
        return True
    state = _ProxyWalkState(
        obj,
        live_proxies,
        target_wr_ids,
        seen,
        internal_ids,
        internal_frame_ids,
        (other_wrs, *extra_internal_lists),
        check_frozen,
    )
    hit_frozen_boundary = False
    depth = 0
    try:
        while frontier_nodes and depth < _PROXY_WALK_MAX_DEPTH:
            depth += 1
            next_nodes: list[object] = []
            next_track_flags: list[bool] = []
            nn_id = id(next_nodes)
            seen.add(nn_id)
            internal_ids.add(nn_id)
            next_frontier = (next_nodes, next_track_flags)
            for idx in range(len(frontier_nodes)):
                reached, node_frozen = _expand_proxy_frontier_node(
                    state,
                    frontier_nodes,
                    idx,
                    next_frontier,
                    track_frozen=frontier_track[idx],
                )
                if reached:
                    return True
                if node_frozen:
                    hit_frozen_boundary = True
            frontier_nodes.clear()
            frontier_nodes = next_nodes
            frontier_track = next_track_flags
        return bool(frontier_nodes) or hit_frozen_boundary
    finally:
        frontier_nodes.clear()


def _is_in_sim_weak_registry(
    obj: object, other_wrs: list[object] | None = None
) -> bool:
    if other_wrs is None:
        other_wrs = _non_track_weakrefs(obj)
    if not other_wrs:
        return False
    target_wr_ids = {id(wr) for wr in other_wrs}
    with _ALL_LIVE_SIMS_LOCK:
        sim_refs = tuple(_ALL_LIVE_SIMS.values())
    live_proxies: set[int] = set()
    sim_wr_cache: list[set[int] | None] = [None]
    for sim_ref in sim_refs:
        sim = sim_ref()
        if sim is not None and _registry_contains_weakref(
            sim, target_wr_ids, live_proxies, sim_refs, sim_wr_cache
        ):
            return True
    if live_proxies:
        my_frame_id = id(_GET_FRAME(0))
        unresolved_wrs = [
            other_wrs[idx]
            for idx in range(len(other_wrs))
            if not _is_finalize_weakref(other_wrs[idx])
            and not _is_stack_local_only_weakref(other_wrs, idx, my_frame_id, obj)
        ]
        if unresolved_wrs and _weakref_reaches_proxy(
            obj,
            unresolved_wrs,
            live_proxies,
            target_wr_ids,
            ((id(other_wrs), my_frame_id), (my_frame_id,), (other_wrs,)),
        ):
            return True
    return False


def _fast_plain_sim_ok_for_weak_registry(
    frame: "_Frame", sim: object, sim_track: _SimulationTrack
) -> bool:
    if (
        weakref.getweakrefcount(sim) == _PAIR_STATE_LEN
        and id(sim) in _ALL_LIVE_SIMS
        and sim_track.sim_ref() is sim
    ):
        return True
    other_wrs = _non_track_weakrefs(sim)
    if not other_wrs:
        return True
    wr_sig = tuple((id(wr), sys.getrefcount(wr)) for wr in other_wrs)
    cache_key = id(sim)
    epoch = _EXOTIC_REGISTRY_EPOCH[0]
    if frame.plain_weak_ok.get(cache_key) == (wr_sig, epoch):
        return True
    if _is_in_sim_weak_registry(sim, other_wrs):
        return False
    wr_sig_after = tuple((id(wr), sys.getrefcount(wr)) for wr in other_wrs)
    frame.plain_weak_ok[cache_key] = (wr_sig_after, _EXOTIC_REGISTRY_EPOCH[0])
    return True


def _fast_plain_sim_is_shallow_clone(
    sim: object, sim_dict: dict[str, object], parent: object
) -> bool:
    pops = dict.get(sim_dict, "populations")
    if type(pops) is not dict or not pops:
        return False
    first_pop = next(iter(dict.values(pops)))
    if first_pop is None:
        return False
    if type(first_pop) is Population or type(first_pop) is GroupPopulation:
        pop_dict = object.__getattribute__(first_pop, "__dict__")
        pop_sim = (
            dict.get(pop_dict, "simulation")
            if type(pop_dict) is dict
            else _safe_raw_attr(first_pop, "simulation")
        )
    else:
        pop_sim = _safe_raw_attr(first_pop, "simulation")
    return pop_sim is not sim and pop_sim is not parent


def _resolve_plain_parent_link(
    cur: object,
    cur_dict: dict[str, object],
    cur_track: _SimulationTrack,
    parent: object,
) -> (
    tuple[
        dict[str, object],
        _SimulationTrack,
        tuple[Callable[[], object | None], str, Callable[[], object | None]],
    ]
    | None
):
    parent_dict = _plain_sim_dict(parent)
    if parent_dict is None:
        return None
    parent_branches = dict.get(parent_dict, "branches")
    branch_name = dict.get(cur_dict, "branch_name")
    if (
        type(parent_branches) is not dict
        or type(branch_name) is not str
        or dict.get(parent_branches, branch_name) is not cur
    ):
        return None
    raw_pt = dict.get(parent_dict, _TRACK_ATTR)
    parent_track = (
        raw_pt
        if type(raw_pt) is _SimulationTrack and raw_pt.sim_ref() is parent
        else _track_for(parent)
    )
    return (
        parent_dict,
        parent_track,
        (parent_track.sim_ref, branch_name, cur_track.sim_ref),
    )


def _fast_cached_read_still_valid(
    frame: "_Frame", sim: object
) -> _SimulationTrack | None:
    entry = frame.plain_read_ok.get(id(sim))
    if entry is None:
        return None
    c_track, c_epoch, c_links = entry
    if (
        c_epoch != _EXOTIC_REGISTRY_EPOCH[0]
        or c_track.sim_ref() is not sim
        or c_track not in frame.reads
    ):
        return None
    dict_get = dict.get
    get_wrc = weakref.getweakrefcount
    for n_ref, p_ref, bname, exp_wrc in c_links:
        n_sim = n_ref()
        if n_sim is None or get_wrc(n_sim) != exp_wrc:
            return None
        n_dict = _plain_sim_dict(n_sim)
        p_sim = p_ref() if p_ref is not None else None
        if (
            n_dict is None
            or type(dict_get(n_dict, "branches")) is not dict
            or dict_get(n_dict, "parent_branch") is not p_sim
        ):
            return None
        if p_sim is not None:
            p_dict = _plain_sim_dict(p_sim)
            p_branches = dict_get(p_dict, "branches") if p_dict is not None else None
            cur_bname = dict_get(n_dict, "branch_name")
            if (
                type(cur_bname) is not str
                or type(bname) is not str
                or cur_bname != bname
                or type(p_branches) is not dict
                or dict_get(p_branches, bname) is not n_sim
            ):
                return None
    return c_track


def _plain_frame_root(frame: "_Frame") -> object:
    cached_track = frame.root_track
    if cached_track is not None:
        cached = cached_track.sim_ref()
        if cached is not None:
            return cached
    cur: object = frame.simulation
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cur_dict = _plain_sim_dict(cur)
        if cur_dict is None:
            return None
        parent = dict.get(cur_dict, "parent_branch")
        if parent is None or parent is cur:
            raw_t = dict.get(cur_dict, _TRACK_ATTR)
            frame.root_track = (
                raw_t
                if type(raw_t) is _SimulationTrack and raw_t.sim_ref() is cur
                else _track_for(cur)
            )
            return cur
        cur = parent
    return None


def _is_plain_chain_node_ok(
    frame: "_Frame",
    cur: object,
    cur_dict: dict[str, object] | None,
    cur_track: _SimulationTrack,
    parent: object,
) -> bool:
    if (
        cur_dict is None
        or gc.is_finalized(cur)
        or type(dict.get(cur_dict, "branches")) is not dict
    ):
        return False
    return not (
        cur is not frame.simulation
        and _fast_plain_sim_is_shallow_clone(cur, cur_dict, parent)
    ) and _fast_plain_sim_ok_for_weak_registry(frame, cur, cur_track)


def _fast_record_plain_cached_read(
    frame: "_Frame",
    sim: object,
    sim_track: _SimulationTrack,
    sim_dict: dict[str, object] | None,
) -> bool:
    """Fast-path registration & weak-registry check for plain-dict branch chains."""
    if sim_dict is None:
        return False
    frame_root = _plain_frame_root(frame)
    if frame_root is None:
        return False
    cur: object = sim
    cur_dict: dict[str, object] | None = sim_dict
    cur_track = sim_track
    seen_ids: set[int] = set()
    regs: list[
        tuple[Callable[[], object | None], str, Callable[[], object | None]]
    ] = []
    links: list[
        tuple[
            Callable[[], object | None],
            Callable[[], object | None] | None,
            str | None,
            int,
        ]
    ] = []
    all_internal_only = True
    reached_same_tree = False
    while cur is not None:
        cid = id(cur)
        parent = dict.get(cur_dict, "parent_branch") if cur_dict is not None else None
        if cid in seen_ids or not _is_plain_chain_node_ok(
            frame, cur, cur_dict, cur_track, parent
        ):
            return False
        seen_ids.add(cid)
        reached_same_tree = (
            reached_same_tree or cur is frame.simulation or cur is frame_root
        )
        wrc = weakref.getweakrefcount(cur)
        all_internal_only = all_internal_only and (
            wrc == _PAIR_STATE_LEN or not _non_track_weakrefs(cur)
        )
        if parent is None:
            links.append((cur_track.sim_ref, None, None, wrc))
            break
        link = _resolve_plain_parent_link(
            cur, cast("dict[str, object]", cur_dict), cur_track, parent
        )
        if link is None:
            return False
        cur_dict, parent_track, reg = link
        links.append((cur_track.sim_ref, parent_track.sim_ref, reg[1], wrc))
        regs.append(reg)
        cur_track = parent_track
        cur = parent
    if not reached_same_tree:
        return False
    if regs:
        frame.registrations.update(regs)
    if all_internal_only:
        frame.plain_read_ok[id(sim)] = (
            sim_track,
            _EXOTIC_REGISTRY_EPOCH[0],
            tuple(links),
        )
    return True


def _has_exotic_registry(sim: object) -> bool:
    if not _is_standard_sim(sim):
        return True
    sim_dict = _own_instance_dict(sim)
    raw = dict.get(sim_dict, "branches") if sim_dict is not None else None
    return type(raw) is not dict


def _has_exotic_registry_in_tree(sim: object) -> bool:
    cur: object = sim
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _has_exotic_registry(cur):
            return True
        cur = _safe_parent_of(cur)
    return False


def _is_shallow_branch_copy(obj: object) -> bool:
    obj_dict = _own_instance_dict(obj)
    if obj_dict is None:
        return False
    pops = dict.get(obj_dict, "populations")
    if type(pops) is not dict or not pops:
        return False
    first_pop = next(iter(dict.values(pops)))
    pop_sim = _safe_raw_attr(first_pop, "simulation")
    return pop_sim is not obj and pop_sim is not _safe_parent_of(obj)


def _has_custom_mro_method(cls: type, name: str) -> bool:
    for base in _safe_mro(cls):
        if base is Simulation or base is object:
            continue
        if name in _safe_class_dict(base):
            return True
    return False


def _is_standard_sim(obj: object) -> bool:
    cls = type(obj)
    if cls is Simulation:
        return not gc.is_finalized(obj) and not _is_shallow_branch_copy(obj)
    return (
        _is_subclass_fast(cls, Simulation)
        and not gc.is_finalized(obj)
        and not _has_custom_mro_method(cls, "__del__")
        and not _has_custom_mro_method(cls, "__setattr__")
        and not _has_custom_getattribute(obj)
        and not _has_custom_attr_getter(obj, "branches")
        and not _has_custom_attr_getter(obj, "parent_branch")
        and not _has_custom_attr_getter(obj, "branch_name")
        and not _is_shallow_branch_copy(obj)
    )


def _should_retain_branch_in_frame(parent: object, branch: object) -> bool:
    """Whether active frames must keep ``branch`` alive until frame exit.

    Standard ``Simulation`` branches held in a plain ``dict`` are released
    immediately when removed from ``branches``. Exotic registries (such as
    ``WeakValueDictionary``, custom locking ``dict`` subclasses, or custom
    ``branches`` properties), subclasses overriding ``__del__``,
    ``__setattr__``, ``__getattribute__``, or tracked branch descriptors, and
    non-``Simulation`` stand-ins retain ``branch`` for the active frame so
    finalizers and weak-value callbacks cannot race mid-calculation.
    """
    if not _is_standard_sim(parent) or not _is_standard_sim(branch):
        return True
    parent_dict = _own_instance_dict(parent)
    raw_branches = (
        dict.get(parent_dict, "branches") if parent_dict is not None else None
    )
    return type(raw_branches) is not dict


def _root_of(sim: object) -> object:
    cur: object = sim
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parent = _safe_parent_of(cur)
        if parent is None or parent is cur:
            return cur
        cur = parent
    return cur


def _is_exotic_root(cur: object, branch: object, frame_sim: object) -> bool:
    if frame_sim is None or cur is frame_sim or cur is _root_of(frame_sim):
        return False
    cur_dict = _own_instance_dict(cur)
    if cur is branch:
        return not (
            cur_dict is not None
            and dict.get(cur_dict, "_initializing", False)
            and not (
                _has_exotic_registry_in_tree(frame_sim) or _is_in_sim_weak_registry(cur)
            )
        )
    return (
        _has_exotic_registry(cur)
        or _has_exotic_registry_in_tree(frame_sim)
        or _is_in_sim_weak_registry(cur)
    )


def _is_active_frame_sim(sim: object, frame_sim: object) -> bool:
    if sim is frame_sim:
        return True
    return any(frame.simulation is sim for frame in _calculation_frames.get())


def _is_exotic_branch(branch: object, *, frame_sim: object = None) -> bool:
    """Return True unless ``branch`` is a plain-dict ``get_branch`` branch or own root.

    Standard ``Simulation`` branches created via ``get_branch`` /
    ``temporary_branch`` inside plain ``dict`` registries (including on clones
    such as ``Simulation.derivative()``) are zero-retained so removing them
    from ``branches`` releases memory immediately. Standalone foreign
    simulations (clones, deepcopies, fresh instances, or popped/detached
    branches), parented clones without ``_fixed_point_branch``, subclasses
    overriding ``__del__`` / ``__setattr__`` / ``__getattribute__`` / tracked
    branch descriptors, non-``Simulation`` stand-ins, and branches under
    non-``dict`` registries are retained for active frames.
    """
    cur: object = branch
    seen: set[int] = set()
    frame_root = _root_of(frame_sim) if frame_sim is not None else None
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if not _is_standard_sim(cur) or _is_in_sim_weak_registry(cur):
            return True
        if cur is not branch and _is_active_frame_sim(cur, frame_sim):
            return False
        cur_dict = _own_instance_dict(cur)
        parent = _safe_parent_of(cur)
        if parent is None or parent is cur:
            return _is_exotic_root(cur, branch, frame_sim)
        if cur is not branch and not (
            cur_dict is not None and dict.get(cur_dict, "_fixed_point_branch", False)
        ):
            return _is_exotic_root(cur, branch, frame_sim)
        same_tree = frame_root is not None and _root_of(parent) is frame_root
        is_fp = cur_dict is not None and dict.get(
            cur_dict, "_fixed_point_branch", False
        )
        parent_dict = _own_instance_dict(parent)
        parent_read_only = parent_dict is not None and bool(
            dict.get(parent_dict, "_read_only", False)
        )
        if _should_retain_branch_in_frame(parent, cur) or (
            cur is branch
            and frame_root is not None
            and not same_tree
            and is_fp
            and not parent_read_only
            and not _is_plain_dict_registered(
                parent, _safe_raw_attr(cur, "branch_name", "default"), cur
            )
        ):
            return True
        cur = parent
    return False


def _is_exotic_parent(parent: object, frame_sim: object) -> bool:
    if _is_active_frame_sim(parent, frame_sim) or parent is _root_of(frame_sim):
        return False
    return (
        _is_exotic_branch(parent, frame_sim=frame_sim)
        or _has_exotic_registry_in_tree(frame_sim)
        or _is_in_sim_weak_registry(parent)
    )


def _track_is_ancestor_or_same(descendant: object, target: _SimulationTrack) -> bool:
    cur = descendant
    seen: set[int] = set()
    while isinstance(cur, _SimulationTrack) and id(cur) not in seen:
        if cur is target:
            return True
        seen.add(id(cur))
        cur = cur.parent_track
    return False


def _frame_observes_track(frame: "_Frame", target: _SimulationTrack) -> bool:
    return any(
        _track_is_ancestor_or_same(tracked, target)
        for tracked in _iter_frame_tracks(frame)
    )


def _frame_observes_branch(
    frame: "_Frame", target: _SimulationTrack | None, branch: object
) -> bool:
    if target is not None and _frame_observes_track(frame, target):
        return True
    return any(
        b_ref() is branch or p_ref() is branch
        for p_ref, _name, b_ref in tuple(frame.registrations)
    )


def _retain_weak_aliased_branch(
    branch: "Simulation", *, finalizing: bool = False
) -> bool:
    """Retain a branch aliased into a weak registry while observed by open frames."""
    with _ALL_OPEN_FRAMES_LOCK:
        open_frames = tuple(_ALL_OPEN_FRAMES)
    if not open_frames:
        return False
    sim_dict = _own_instance_dict(branch)
    raw_track = dict.get(sim_dict, _TRACK_ATTR) if sim_dict is not None else None
    track: _SimulationTrack | None
    if finalizing:
        track = (
            raw_track
            if isinstance(raw_track, _SimulationTrack)
            and raw_track.matches_finalizing(branch)
            else None
        )
    elif isinstance(raw_track, _SimulationTrack) and raw_track.matches(branch):
        track = raw_track
    else:
        track = _track_for(branch)
    retained = False
    for frame in open_frames:
        if _frame_observes_branch(frame, track, branch):
            _retain_branch(frame, branch, export=True)
            retained = True
    return retained


def _collect_frame_weak_candidates(
    frame: "_Frame",
) -> tuple[dict[int, object], set[int]]:
    candidates, read_ids = _collect_track_candidates(frame)
    for parent_ref, _name, branch_ref in tuple(frame.registrations):
        branch = branch_ref()
        if branch is not None:
            candidates[id(branch)] = branch
        parent = parent_ref()
        if parent is not None:
            candidates[id(parent)] = parent
    for branch in list(candidates.values()):
        cur = _safe_parent_of(branch)
        seen = {id(branch)}
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if id(cur) not in candidates:
                candidates[id(cur)] = cur
            cur = _safe_parent_of(cur)
    return candidates, read_ids


def _is_plain_str_branch_key(key: object) -> bool:
    key_type = type(key)
    if key_type is str or key_type is np.str_:
        return True
    return (
        _is_subclass_fast(key_type, str)
        and _static_class_attr(key_type, "__eq__") is str.__eq__
        and _static_class_attr(key_type, "__hash__") is str.__hash__
        and _static_class_attr(key_type, "__del__") is None
    )


def _has_custom_branch_keys(sim: object) -> bool:
    sim_dict = _own_instance_dict(sim)
    raw_branches = dict.get(sim_dict, "branches") if sim_dict is not None else None
    return type(raw_branches) is dict and any(
        not _is_plain_str_branch_key(key) for key in dict.keys(raw_branches)
    )


def _retain_weak_aliased_before_gc(phase: str, _info: object) -> None:
    """Temporarily pin observed weak-aliased branches during a GC cycle."""
    if phase == "stop":
        _PRE_GC_PINNED.clear()
        return
    if phase != "start" or not _ALL_OPEN_FRAMES:
        return
    with _ALL_OPEN_FRAMES_LOCK:
        open_frames = tuple(_ALL_OPEN_FRAMES)
    seen: set[int] = set()
    for frame in open_frames:
        candidates, _read_ids = _collect_frame_weak_candidates(frame)
        for bid, sim in candidates.items():
            if _has_custom_branch_keys(sim):
                _retain_branch(frame, sim, export=True)
            if bid not in seen and _is_in_sim_weak_registry(sim):
                seen.add(bid)
                _PRE_GC_PINNED.append(sim)


def _release_temporary_branch(parent: object, branch: object) -> None:
    """Drop frame retention for a plain-dict temporary branch on exit."""
    if (
        not isinstance(parent, Simulation)
        or not isinstance(branch, Simulation)
        or _static_class_attr(type(parent), "__del__") is not Simulation.__del__
        or _static_class_attr(type(branch), "__del__") is not Simulation.__del__
        or _has_custom_getattribute(parent)
        or _has_custom_attr_getter(parent, "branches")
        or _has_custom_getattribute(branch)
        or _has_custom_attr_getter(branch, "branches")
        or _is_shallow_branch_copy(branch)
        or _has_custom_branch_keys(branch)
    ):
        return
    parent_dict = _own_instance_dict(parent)
    raw_branches = (
        dict.get(parent_dict, "branches") if parent_dict is not None else None
    )
    branch_dict = _own_instance_dict(branch)
    branch_branches = (
        dict.get(branch_dict, "branches") if branch_dict is not None else None
    )
    if (
        type(raw_branches) is not dict
        or type(branch_branches) is not dict
        or any(val is branch for val in dict.values(raw_branches))
        or _is_in_sim_weak_registry(branch)
    ):
        return
    branch_id = id(branch)
    for frame in _calculation_frames.get():
        if any(
            b_ref() is branch and p_ref() is not parent
            for p_ref, _name, b_ref in frame.registrations
        ):
            continue
        frame.retained_branches.pop(branch_id, None)
        frame.export_retained.pop(branch_id, None)


def _retain_branch(
    frame: "_Frame",
    branch: object,
    *,
    export: bool = False,
    known_parent: object = None,
) -> None:
    frame.retained_branches[id(branch)] = branch
    if export:
        frame.export_retained[id(branch)] = branch
    parent = known_parent
    seen = {id(branch)}
    while (
        parent is not None
        and id(parent) not in seen
        and _is_exotic_parent(parent, frame.simulation)
    ):
        seen.add(id(parent))
        frame.retained_branches[id(parent)] = parent
        if export:
            frame.export_retained[id(parent)] = parent
        parent = _safe_parent_of(parent)


def _retain_frame_registrations(frame: "_Frame", registrations: Iterable) -> None:
    """Keep exotic registered branches and their exotic parents alive in-context."""
    for parent_ref, _name, branch_ref in registrations:
        parent = parent_ref()
        branch = branch_ref()
        if (
            branch is not None
            and branch is not frame.simulation
            and (
                (parent is not None and _should_retain_branch_in_frame(parent, branch))
                or _is_exotic_branch(branch, frame_sim=frame.simulation)
            )
        ):
            frame.retained_branches[id(branch)] = branch
        if parent is not None and _is_exotic_parent(parent, frame.simulation):
            frame.retained_branches[id(parent)] = parent


def _record_branch_creation(
    frames: tuple,
    parent: "Simulation",
    name: str,
    branch: "Simulation",
) -> None:
    if not frames:
        _note_unobserved_activity()
        return
    branch_track = _track_for(branch, known_parent=parent)
    parent_track = _track_for(parent)
    for frame in frames:
        frame.attempt_cache.clear()
        frame.created_branches[branch_track] = (parent_track, name)
        if _should_retain_branch_in_frame(parent, branch) or _is_exotic_branch(
            branch, frame_sim=frame.simulation
        ):
            _retain_branch(frame, branch, known_parent=parent)


_PAIR_STATE_LEN = 2
_ALL_OPEN_FRAMES_LOCK = RLock()
_ALL_OPEN_FRAMES: set["_Frame"] = set()
_PRE_GC_PINNED: list[object] = []

if _retain_weak_aliased_before_gc not in gc.callbacks:
    gc.callbacks.append(_retain_weak_aliased_before_gc)


def _branch_owned_by(branch: object, owner: object) -> bool:
    cur: object = branch
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parent = _safe_parent_of(cur)
        if parent is owner:
            return True
        if parent is None or parent is cur:
            break
        cur = parent
    return False


def _iter_frame_tracks(frame: "_Frame") -> tuple:
    creation_parents = tuple(
        parent_track for parent_track, _name in tuple(frame.created_branches.values())
    )
    carried_parents = tuple(
        parent_track for parent_track, _name in tuple(frame.carried_branches.values())
    )
    change_tracks = tuple(
        other_track for _op, other_track, *_rest in tuple(frame.changes)
    )
    return (
        *frame.created_branches,
        *creation_parents,
        *frame.carried_branches,
        *carried_parents,
        *tuple(frame.reads),
        *tuple(frame.drop_epochs),
        *change_tracks,
    )


def _collect_track_candidates(frame: "_Frame") -> tuple[dict[int, object], set[int]]:
    candidates: dict[int, object] = {}
    read_ids: set[int] = set()
    for track in tuple(frame.reads):
        if isinstance(track, _SimulationTrack):
            branch = track.sim_ref()
            if branch is not None:
                candidates[id(branch)] = branch
                read_ids.add(id(branch))
    for track in _iter_frame_tracks(frame):
        if isinstance(track, _SimulationTrack):
            branch = track.sim_ref()
            if branch is not None:
                candidates[id(branch)] = branch
    return candidates, read_ids


def _collect_observed_branches(
    frame: "_Frame", owner: object, old_value_ids: set[int]
) -> tuple[list[object], list[object]]:
    track_candidates, read_ids = _collect_track_candidates(frame)
    export_matched: dict[int, object] = {}
    local_matched: dict[int, object] = {}
    for bid, branch in track_candidates.items():
        if bid in old_value_ids or _branch_owned_by(branch, owner):
            if bid in read_ids:
                export_matched[bid] = branch
            else:
                local_matched[bid] = branch
    for parent_ref, _name, branch_ref in tuple(frame.registrations):
        parent = parent_ref()
        branch = branch_ref()
        if branch is not None and (
            parent is owner
            or id(branch) in old_value_ids
            or _branch_owned_by(branch, owner)
        ):
            if id(branch) in read_ids:
                export_matched[id(branch)] = branch
            else:
                local_matched[id(branch)] = branch
        if (
            parent is not None
            and parent is not owner
            and (id(parent) in old_value_ids or _branch_owned_by(parent, owner))
        ):
            if id(parent) in read_ids:
                export_matched[id(parent)] = parent
            else:
                local_matched[id(parent)] = parent
    return list(export_matched.values()), list(local_matched.values())


def _retain_non_dict_registry_branches(owner: object) -> None:
    """Retain already-observed branches across all open frames on registry swap."""
    with _ALL_OPEN_FRAMES_LOCK:
        open_frames = tuple(_ALL_OPEN_FRAMES)
    if not open_frames:
        return
    owner_dict = _own_instance_dict(owner)
    raw_old = dict.get(owner_dict, "branches") if owner_dict is not None else None
    old_value_ids = (
        {id(val) for val in dict.values(raw_old)} if type(raw_old) is dict else set()
    )
    for frame in open_frames:
        export_items, local_items = _collect_observed_branches(
            frame, owner, old_value_ids
        )
        for item in export_items:
            _retain_branch(frame, item, export=True)
        for item in local_items:
            _retain_branch(frame, item, export=False)


def _snapshot_tracked_metadata(
    simulation: "Simulation", track: _SimulationTrack
) -> None:
    """Refresh metadata fields on ``track`` without invoking custom getters."""
    raw_name = _safe_raw_attr(simulation, "branch_name", _MISSING)
    if isinstance(raw_name, str):
        track.branch_name = raw_name
    raw_fp = _safe_raw_attr(simulation, "_fixed_point_branch", _MISSING)
    if raw_fp is not _MISSING:
        track.fixed_point_branch = bool(raw_fp)
    raw_ep = _safe_raw_attr(simulation, "_input_epoch", _MISSING)
    if raw_ep is not _MISSING:
        track.epoch = _as_int_counter(raw_ep, track.epoch)
    raw_in = _safe_raw_attr(simulation, "_inputs_set", _MISSING)
    if raw_in is not _MISSING:
        track.inputs_set = _as_int_counter(raw_in, track.inputs_set)


def _snapshot_before_gc(simulation: "Simulation", track: _SimulationTrack) -> None:
    """Snapshot live metadata and parent registration before GC clears refs."""
    if _SimulationTrack is None or _is_plain_dict_registered is None:
        return
    if not track.matches_finalizing(simulation):
        return
    _snapshot_tracked_metadata(simulation, track)
    if _has_custom_attr_getter(simulation, "parent_branch"):
        track.registered_in_parent = False
        return
    parent = _safe_raw_attr(simulation, "parent_branch")
    if parent is None or parent is simulation:
        track.parent_track = None
        track.registered_in_parent = False
        return
    parent_dict = _own_instance_dict(parent)
    parent_track = (
        dict.get(parent_dict, _TRACK_ATTR) if parent_dict is not None else None
    )
    valid_parent_track = (
        parent_track
        if isinstance(parent_track, _SimulationTrack)
        and parent_track.matches_finalizing(parent)
        else None
    )
    track.parent_track = valid_parent_track
    matched = _plain_dict_matched_keys(parent, simulation)
    if not matched:
        track.registered_in_parent = False
        track.gc_matched_keys = ()
    elif any(key is track.branch_name for key in matched) or (
        type(track.branch_name) is str
        and all(type(key) is str for key in matched)
        and any(
            isinstance(key, str) and str.__eq__(key, track.branch_name) is True
            for key in matched
        )
    ):
        track.registered_in_parent = True
        track.gc_matched_keys = ()
    else:
        track.registered_in_parent = False
        track.gc_matched_keys = tuple(matched)


def _track_for_dictless(simulation: "Simulation") -> _SimulationTrack:
    """Return a frame-scoped track for slotted stand-ins without ``__dict__``."""
    frames = _calculation_frames.get()
    sim_id = id(simulation)
    for frame in reversed(frames):
        existing = frame.standin_tracks.get(sim_id)
        if isinstance(existing, _SimulationTrack) and existing.matches(simulation):
            return existing
    candidate = _SimulationTrack(simulation)
    candidate.epoch = _as_int_counter(
        _read_track_attr(simulation, "_input_epoch", default=0), 0
    )
    candidate.inputs_set = _as_int_counter(
        _read_track_attr(simulation, "_inputs_set", default=0), 0
    )
    branch_name = _read_track_attr(simulation, "branch_name", default="default")
    candidate.branch_name = branch_name if isinstance(branch_name, str) else "default"
    candidate.fixed_point_branch = bool(
        _read_track_attr(simulation, "_fixed_point_branch", default=False)
    )
    parent = _read_track_attr(simulation, "parent_branch")
    candidate.parent_track = (
        None if parent is None or parent is simulation else _track_for(parent)
    )
    for frame in frames:
        frame.standin_tracks[sim_id] = candidate
    return candidate


def _read_track_attr(
    simulation: "Simulation", name: str, *, default: object = None
) -> object:
    if (
        _has_custom_getattribute(simulation)
        or _has_custom_attr_getter(simulation, name)
        or _static_class_attr(type(simulation), "__getattr__") is not None
    ):
        return _safe_raw_attr(simulation, name, default)
    return getattr(simulation, name, default)


def _track_for(
    simulation: object, *, known_parent: object = _MISSING
) -> _SimulationTrack:
    sim_obj = cast("Simulation", simulation)
    _register_live_sim(sim_obj)
    sim_dict = _own_instance_dict(sim_obj)
    if sim_dict is None:
        return _track_for_dictless(sim_obj)
    track = dict.get(sim_dict, _TRACK_ATTR)
    if isinstance(track, _SimulationTrack) and track.matches(sim_obj):
        return track
    # Read live metadata without invoking custom getters so lock-guarded
    # subclass properties can never reenter or deadlock during branch creation.
    epoch_val = _read_track_attr(sim_obj, "_input_epoch", default=0)
    inputs_val = _read_track_attr(sim_obj, "_inputs_set", default=0)
    branch_name = _read_track_attr(sim_obj, "branch_name", default="default")
    fixed_point = bool(_read_track_attr(sim_obj, "_fixed_point_branch", default=False))
    candidate = _SimulationTrack(sim_obj)
    candidate.epoch = _as_int_counter(epoch_val, 0)
    candidate.inputs_set = _as_int_counter(inputs_val, 0)
    candidate.branch_name = branch_name if isinstance(branch_name, str) else "default"
    candidate.fixed_point_branch = fixed_point
    with _TRACK_INIT_LOCK:
        existing = dict.get(sim_dict, _TRACK_ATTR)
        if isinstance(existing, _SimulationTrack) and existing.matches(simulation):
            return existing
        sim_dict[_TRACK_ATTR] = candidate
    parent = (
        known_parent
        if known_parent is not _MISSING
        else _read_track_attr(sim_obj, "parent_branch")
    )
    candidate.parent_track = (
        None if parent is None or parent is simulation else _track_for(parent)
    )
    return candidate


def _sync_track(
    simulation: "Simulation", *, known_parent: object = _MISSING
) -> _SimulationTrack:
    """Return ``simulation``'s track in O(1); refresh custom counter/stand-in tracks."""
    track = _track_for(simulation, known_parent=known_parent)
    if type(simulation) is Simulation:
        return track
    if isinstance(simulation, Simulation):
        cls = type(simulation)
        if not _has_custom_getattribute(simulation) and (
            _static_class_attr(cls, "__setattr__") is not Simulation.__setattr__
            or _has_custom_attr_getter(simulation, "_input_epoch")
            or _has_custom_attr_getter(simulation, "_inputs_set")
        ):
            track.epoch = _as_int_counter(
                getattr(simulation, "_input_epoch", track.epoch), track.epoch
            )
            track.inputs_set = _as_int_counter(
                getattr(simulation, "_inputs_set", track.inputs_set), track.inputs_set
            )
        return track
    branch_name = getattr(simulation, "branch_name", "default")
    track.branch_name = branch_name if isinstance(branch_name, str) else "default"
    track.fixed_point_branch = bool(getattr(simulation, "_fixed_point_branch", False))
    track.epoch = _as_int_counter(
        getattr(simulation, "_input_epoch", track.epoch), track.epoch
    )
    track.inputs_set = _as_int_counter(
        getattr(simulation, "_inputs_set", track.inputs_set), track.inputs_set
    )
    parent = getattr(simulation, "parent_branch", None)
    track.parent_track = (
        None if parent is None or parent is simulation else _track_for(parent)
    )
    return track


class _DropEpochs(dict[_SimulationTrack, set[int]]):
    """Per-simulation drop-epoch map accepting either a Simulation or its track."""

    def __init__(self, *args: object, **kwargs: set[int]) -> None:
        super().__init__()
        if args or kwargs:
            self.update(*args, **kwargs)

    @staticmethod
    def _normalize_key(key: "_SimulationTrack | Simulation") -> _SimulationTrack:
        return key if isinstance(key, _SimulationTrack) else _track_for(key)

    def __getitem__(self, key: "_SimulationTrack | Simulation") -> set[int]:
        return super().__getitem__(self._normalize_key(key))

    def __setitem__(
        self, key: "_SimulationTrack | Simulation", value: set[int]
    ) -> None:
        super().__setitem__(self._normalize_key(key), value)

    def __delitem__(self, key: "_SimulationTrack | Simulation") -> None:
        super().__delitem__(self._normalize_key(key))

    def __contains__(self, key: object) -> bool:
        if isinstance(key, _SimulationTrack):
            return super().__contains__(key)
        if isinstance(key, Simulation):
            return super().__contains__(_track_for(key))
        return False

    @overload
    def get(
        self, key: "_SimulationTrack | Simulation", default: None = None, /
    ) -> set[int] | None: ...

    @overload
    def get(
        self, key: "_SimulationTrack | Simulation", default: set[int], /
    ) -> set[int]: ...

    @overload
    def get(
        self, key: "_SimulationTrack | Simulation", default: _T, /
    ) -> set[int] | _T: ...

    def get(
        self,
        key: "_SimulationTrack | Simulation",
        default: object = None,
        /,
    ) -> object:
        return super().get(self._normalize_key(key), default)

    @overload
    def pop(self, key: "_SimulationTrack | Simulation", /) -> set[int]: ...

    @overload
    def pop(
        self, key: "_SimulationTrack | Simulation", default: set[int], /
    ) -> set[int]: ...

    @overload
    def pop(
        self, key: "_SimulationTrack | Simulation", default: _T, /
    ) -> set[int] | _T: ...

    def pop(
        self,
        key: "_SimulationTrack | Simulation",
        default: object = _MISSING,
        /,
    ) -> object:
        norm = self._normalize_key(key)
        if default is _MISSING:
            return super().pop(norm)
        return super().pop(norm, default)

    def setdefault(
        self,
        key: "_SimulationTrack | Simulation",
        default: set[int] | None = None,
    ) -> set[int]:
        return super().setdefault(
            self._normalize_key(key), set() if default is None else default
        )

    def update(self, *args: object, **kwargs: set[int]) -> None:
        if len(args) > 1:
            msg = f"update expected at most 1 argument, got {len(args)}"
            raise TypeError(msg)
        if kwargs:
            msg = "_DropEpochs keys must be Simulation or _SimulationTrack"
            raise TypeError(msg)
        if args:
            other = args[0]
            if isinstance(other, Mapping):
                for key, value in other.items():
                    self[key] = value
            elif isinstance(other, Iterable):
                for key, value in other:
                    self[key] = value
            else:
                msg = f"{type(other).__name__!r} object is not iterable"
                raise TypeError(msg)

    def __ior__(self, other: object, /) -> Self:
        self.update(other)
        return self


def _registration_current(registration: tuple) -> bool:
    parent_ref, name, branch_ref = registration
    parent = parent_ref()
    branch = branch_ref()
    branches = getattr(parent, "branches", None)
    return (
        parent is not None
        and branch is not None
        and _registry_holds(branches, name, branch)
    )


@dataclass
class _AttemptResult:
    """Read-only work reusable within one stale attempt, with its dependencies."""

    array: ArrayLike
    epoch: int
    inputs_set: int
    reads: tuple
    registrations: tuple
    activity_generation: int

    def is_current(self, simulation: "Simulation") -> bool:
        return (
            self.activity_generation == _unobserved_activity_generation
            and self.epoch == simulation._input_epoch
            and self.inputs_set == simulation._inputs_set
            and all(
                other_track.current_epoch() == epoch
                and other_track.current_inputs_set() == inputs_set
                for other_track, epoch, inputs_set in self.reads
            )
            and all(
                _registration_current(registration)
                for registration in self.registrations
            )
        )


class _Frame:
    """A calculation running in ``simulation``.

    ``start`` is the simulation's ``_input_epoch`` when the calculation (last)
    began, and ``reads`` holds, for each other simulation it got a value
    from, directly or through the calculations it called, that simulation's
    ``_input_epoch`` when the calculation that produced the value began. If
    any of those has changed since (a drop there), the value may come from a
    replaced one, and so may what the frame calculates from it, which is then
    not kept (:meth:`is_stale`).

    Used as a context manager: entering pushes the frame on
    ``_calculation_frames`` and lists it in the simulation's
    ``_open_frames``, so that a value read in a thread with no frame reaches
    the frames waiting for it (``_hand_to_waiting_ancestors``). Leaving,
    whatever way the calculation ends (a value, an early default, an error),
    tells the caller what it read (``_hand_to_caller``). A class with slots,
    not a generator or a dict: one runs for every calculation.
    """

    __slots__ = (
        "attempt_cache",
        "branch_identities",
        "carried_branches",
        "changes",
        "created_branches",
        "drop_epochs",
        "export_retained",
        "inputs_set",
        "outer",
        "plain_read_ok",
        "plain_weak_ok",
        "reads",
        "registrations",
        "registry",
        "retained_branches",
        "root_track",
        "simulation",
        "stale_parent",
        "standin_tracks",
        "start",
        "token",
        "uncached_fallbacks",
        "unobserved_activity",
        "untracked_changes",
    )

    def __init__(self, simulation: "Simulation", stale_parent: bool = False):
        self.simulation = simulation
        self.created_branches = {}
        self.carried_branches = {}
        self.retained_branches: dict[int, object] = {}
        self.export_retained: dict[int, object] = {}
        self.standin_tracks: dict[int, _SimulationTrack] = {}
        self.plain_read_ok: dict[
            int,
            tuple[
                _SimulationTrack,
                int,
                tuple[
                    tuple[
                        Callable[[], object | None],
                        Callable[[], object | None] | None,
                        str | None,
                        int,
                    ],
                    ...,
                ],
            ],
        ] = {}
        self.plain_weak_ok: dict[int, tuple[tuple[tuple[int, int], ...], int]] = {}
        self.root_track: _SimulationTrack | None = None
        self.stale_parent = stale_parent

    def restart(self) -> None:
        """Begin again, as when the calculation runs again."""
        prev_retained = self.retained_branches
        self.retained_branches = {}
        self.export_retained = {}
        self.plain_read_ok = {}
        self.plain_weak_ok = {}
        self.root_track = None
        _sync_track(self.simulation)
        self.start = self.simulation._input_epoch
        self.inputs_set = self.simulation._inputs_set
        self.reads = {}
        # Capture this calculation's named path before its formula can
        # replace a registration. Foreign callers inherit these exact links.
        self.registrations = _branch_registrations(self.simulation)
        _retain_frame_registrations(self, self.registrations)
        self.changes = []
        self.drop_epochs = _DropEpochs()
        self.untracked_changes = False
        self.unobserved_activity = False
        self.branch_identities = {}
        # Restricted children share this dictionary only until this attempt
        # restarts. Foreign results never enter persistent caches this way.
        self.attempt_cache = {}
        # Cache eligibility belongs to the requested value, not to every
        # formula sharing this frame. A retry may find a real source input.
        self.uncached_fallbacks = set()
        # Retain only creations whose original registration still names
        # the same object. Saved or replaced snapshots keep their identities.
        self.carried_branches = _registered_creations(
            self.carried_branches | self.created_branches
        )
        self.created_branches = {}
        for carried_track in self.carried_branches:
            carried = carried_track.sim_ref()
            if carried is not None and (
                id(carried) in prev_retained
                or _is_exotic_branch(carried, frame_sim=self.simulation)
            ):
                _retain_branch(self, carried)
        if (
            _safe_parent_of(self.simulation) is not None
            and any(
                f.simulation is not self.simulation for f in _calculation_frames.get()
            )
            and _is_exotic_branch(self.simulation, frame_sim=self.simulation)
        ):
            _retain_branch(self, self.simulation, export=True)

    def note_branch(self, track: _SimulationTrack) -> None:
        """A name path must refer to just one simulation within an attempt.

        A direct clone retains the branch's name and ancestors. Distinct
        clones at that path can take turns making identical stores without
        having reached the same state. Recreating one branch between attempts
        is still comparable, since this map resets on each restart.
        """
        path = _branch_path(track)
        previous = self.branch_identities.setdefault(path, track)
        if previous is not track:
            self.untracked_changes = True

    def transition_signature(self, result: ArrayLike) -> tuple | None:
        """A complete, comparable branch transition, or no convergence proof.

        Two identical transitions returning identical values reach a fixed
        point for deterministic formulas. Only foreign branches qualify:
        own-simulation changes still require the existing input-first rerun.
        Every stale read's intervening drops must have been observed in this
        context; a thread's unobserved writes cannot prove convergence.
        """
        # Include read-only clones too: the same logged mutation can target
        # a different clone on each attempt after inspecting several clones.
        for other_track in tuple(self.reads):
            self.note_branch(other_track)
        if (
            self.untracked_changes
            or not self.changes
            or self.start != self.simulation._input_epoch
            or self.inputs_set != self.simulation._inputs_set
        ):
            return None
        for other_track, epoch in tuple(self.reads.items()):
            changed = other_track.current_epoch() - epoch
            observed = self.drop_epochs.get(other_track, ())
            if changed < 0 or sum(number > epoch for number in observed) != changed:
                return None
        value = _value_signature(result)
        if value is None:
            return None
        # A saved branch snapshot can share a name with a later recreation.
        # Creations observed in this frame may keep their name path across
        # retries while still registered. Recheck here: a formula can replace
        # a registration after reading it, before the attempt ends.
        comparable_branches = (
            self.created_branches.keys()
            | _registered_creations(self.carried_branches).keys()
        )
        changes = tuple(
            (operation, _branch_path(other_track, comparable_branches), *details)
            for operation, other_track, *details in self.changes
        )
        reads = frozenset(
            _branch_path(other_track, comparable_branches) for other_track in self.reads
        )
        return changes, reads, value

    def settle_reads(self) -> None:
        """Keep dependencies, at their settled epochs, after a proven fixed point."""
        self.reads = {
            other_track: other_track.current_epoch() for other_track in self.reads
        }

    def is_stale(self) -> bool:
        """Whether what the frame calculates may come from a value since replaced."""
        if self.simulation._input_epoch != self.start:
            return True
        reads = self.reads
        # A snapshot: a thread handing a read to this frame may add one meanwhile.
        return bool(reads) and any(
            other_track.current_epoch() != epoch
            for other_track, epoch in tuple(reads.items())
        )

    def may_keep(self) -> bool:
        """Cache independent work after a stale caller without hiding foreign reads.

        A fresh nested frame can keep work using only its own simulation.
        Reads, mutations and branch creations must still reach the stale
        caller on its next attempt: caching them here could hide a later
        input change or skip a mutation when that caller retries.
        """
        return (
            not (
                self.stale_parent
                and (
                    self.reads
                    or self.changes
                    or self.untracked_changes
                    or self.created_branches
                    or self.unobserved_activity
                )
            )
            and not self.is_stale()
        )

    def remember(self, variable: str, period: Period, array: ArrayLike) -> None:
        """Reuse stable foreign reads without hiding reads or effects on retry."""
        if (
            not self.stale_parent
            or not self.reads
            or self.changes
            or self.untracked_changes
            or self.created_branches
            or self.unobserved_activity
            or self.is_stale()
            or any(
                not _registration_current(registration)
                for registration in self.registrations
            )
        ):
            return
        self.attempt_cache[(_track_for(self.simulation), variable, period)] = (
            _AttemptResult(
                array,
                self.start,
                self.inputs_set,
                tuple(
                    (other_track, epoch, other_track.current_inputs_set())
                    for other_track, epoch in self.reads.items()
                ),
                tuple(self.registrations),
                _unobserved_activity_generation,
            )
        )

    def recall(self, variable: str, period: Period) -> ArrayLike | None:
        """Validate a memoized result and pass its foreign reads to this frame."""
        key = (_track_for(self.simulation), variable, period)
        cached = self.attempt_cache.get(key)
        if cached is None:
            return None
        if not cached.is_current(self.simulation):
            del self.attempt_cache[key]
            return None
        for other_track, epoch, _ in cached.reads:
            self.reads.setdefault(other_track, epoch)
        self.registrations.update(cached.registrations)
        # This simulation's history cannot have been pruned without changing
        # its epoch, so it still records every source of the reused value.
        return cached.array

    def __enter__(self) -> "_Frame":
        simulation = self.simulation
        self.restart()
        self.outer = outer = _calculation_frames.get()
        if self.stale_parent:
            self.attempt_cache = outer[-1].attempt_cache
        self.token = _calculation_frames.set(outer + (self,))
        registry = simulation._open_frames
        if registry is None:
            # ``setdefault``: two threads starting here at once share one set.
            registry = simulation.__dict__.setdefault("_open_frames", set())
        registry.add(self)
        self.registry = registry
        with _ALL_OPEN_FRAMES_LOCK:
            _ALL_OPEN_FRAMES.add(self)
        if self.stale_parent:
            with _restricted_frames_lock:
                _restricted_frames.add(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        if self.stale_parent:
            with _restricted_frames_lock:
                _restricted_frames.discard(self)
        with _ALL_OPEN_FRAMES_LOCK:
            _ALL_OPEN_FRAMES.discard(self)
        self.registry.discard(self)
        _calculation_frames.reset(self.token)
        _hand_to_caller(self.outer, self)
        self.retained_branches.clear()
        self.export_retained.clear()
        self.standin_tracks.clear()
        return False


# How many ``record_dependencies`` blocks are open, in any simulation: while
# one is, a simulation that is not recorded tells the recorder of a formula
# that built it or calculated in it (``_note_unrecorded_simulation``).
_open_dependency_recordings = 0


def _note_unrecorded_simulation(simulation: "Simulation") -> None:
    """Tell the recorder of the formula running now, if it records, that the
    formula built ``simulation`` or calculated in it, and ``simulation`` is
    not recorded by that recorder (it is recorded by none, or by another).
    """
    caller = _formula_simulation.get()
    if caller is None or caller is simulation:
        return
    recorder = getattr(caller, "_dependency_recorder", None)
    if recorder is not None and (
        getattr(simulation, "_dependency_recorder", None) is not recorder
    ):
        recorder._note_outside_simulation()


def _simulation_and_branches(simulation: "Simulation") -> list["Simulation"]:
    """``simulation`` and every branch it holds, at any depth (the
    current-law copy is one), each once.
    """
    found = {}
    waiting = [simulation]
    while waiting:
        current = waiting.pop()
        if id(current) in found:
            continue
        found[id(current)] = current
        waiting.extend((current.__dict__.get("branches") or {}).values())
    return list(found.values())


def _frame_for(simulation: "Simulation", outermost: bool) -> _Frame | None:
    """A new frame for a calculation in ``simulation``, or ``None`` to share
    the frame it runs in.

    A calculation nested in another in the same simulation shares that one's
    frame while it can cache: the shared frame began no later and notes at
    least the same reads, each at the first epoch noted, so it is stale
    whenever the nested calculation's own would be, and the nested one keeps
    a result only when it would have anyway. The outermost calculation has its
    own, to run again from (``Simulation.calculate``). Once a shared frame
    cannot cache, independent nested work gets a fresh frame so it can still
    cache. Reads and mutations remain guarded (``_Frame.may_keep``).
    """
    if outermost:
        return _Frame(simulation)
    frames = _calculation_frames.get()
    if not frames or frames[-1].simulation is not simulation:
        return _Frame(simulation)
    if not frames[-1].may_keep():
        return _Frame(simulation, stale_parent=True)
    return None


def _hand_to_caller(outer: tuple, frame: _Frame) -> None:
    """Pass what a calculation read on to the frame that called it.

    The calculation's own simulation counts at its ``start``: if an input
    there changed while it ran, its caller's result is stale too. With no
    calling frame in this context (``outer`` empty), the reads go to the
    frames open in the simulation's ancestors (``_hand_to_waiting_ancestors``).
    """
    reads = frame.reads
    reads = tuple(reads.items()) if reads else ()
    simulation = frame.simulation
    if not outer:
        _hand_to_waiting_ancestors(
            simulation,
            frame.start,
            reads,
            tuple(frame.export_retained.values()),
        )
        return
    caller = outer[-1]
    caller.untracked_changes |= frame.untracked_changes
    caller.registrations.update(frame.registrations)
    if frame.retained_branches:
        caller.retained_branches.update(frame.retained_branches)
    if frame.export_retained:
        caller.export_retained.update(frame.export_retained)
    if caller.simulation is not simulation and _is_exotic_branch(
        simulation, frame_sim=caller.simulation
    ):
        _retain_branch(
            caller, simulation, export=True, known_parent=_safe_parent_of(simulation)
        )
    caller_track = _track_for(caller.simulation)
    sim_track = _track_for(simulation)
    caller_reads = caller.reads
    for other_track, epoch in reads:
        if other_track is not caller_track and other_track not in caller_reads:
            caller_reads[other_track] = epoch
    if sim_track is not caller_track and sim_track not in caller_reads:
        caller_reads[sim_track] = frame.start


def _record_waiting_ancestor_frame(
    open_frame: _Frame,
    ancestor_track: _SimulationTrack,
    sim_info: tuple["Simulation", _SimulationTrack, int],
    read_info: tuple[tuple, list["Simulation"], tuple],
) -> None:
    simulation, sim_track, start = sim_info
    reads, read_others, retained = read_info
    open_frame.untracked_changes = True
    open_reads = open_frame.reads
    for other_track, epoch in reads:
        if other_track is not ancestor_track:
            open_reads.setdefault(other_track, epoch)
    open_reads.setdefault(sim_track, start)
    if _is_exotic_branch(simulation, frame_sim=open_frame.simulation):
        _retain_branch(open_frame, simulation, export=True)
    for other in read_others:
        if _is_exotic_branch(other, frame_sim=open_frame.simulation):
            _retain_branch(open_frame, other, export=True)
    for item in retained:
        _retain_branch(open_frame, item, export=True)


def _hand_to_waiting_ancestors(
    simulation: "Simulation",
    start: int | None,
    reads: tuple,
    retained: tuple = (),
) -> None:
    """Note a value read in ``simulation`` with no calling frame in this context.

    That is a call from code outside any formula, or from a thread a formula
    started without copying its context: then a formula in one of the
    simulation's ancestors is waiting for the value, so every frame open in
    those ancestors notes the read, as it would had the formula called
    directly (as for the store history; see
    ``Simulation._share_store_history_with_caller``). A frame keeps the first
    epoch it notes for a simulation.
    """
    _note_unobserved_activity()
    ancestor = getattr(simulation, "parent_branch", None)
    sim_info: tuple[Simulation, _SimulationTrack, int] | None = None
    read_info: tuple[tuple, list[Simulation], tuple] | None = None
    while ancestor is not None:
        raw_open = getattr(ancestor, "_open_frames", None)
        open_frames: tuple[_Frame, ...] = tuple(raw_open) if raw_open else ()
        if open_frames:
            if sim_info is None or read_info is None:
                live_epoch = _as_int_counter(
                    getattr(simulation, "_input_epoch", 0 if start is None else start),
                    0 if start is None else start,
                )
                resolved_start = live_epoch if start is None else start
                sim_track = _track_for(simulation)
                sim_track.epoch = max(sim_track.epoch, live_epoch)
                sim_info = (simulation, sim_track, resolved_start)
                read_others = [
                    other
                    for other_track, _ in reads
                    if (other := other_track.sim_ref()) is not None
                ]
                read_info = (reads, read_others, retained)
            ancestor_track = _track_for(ancestor)
            for open_frame in open_frames:
                _record_waiting_ancestor_frame(
                    open_frame, ancestor_track, sim_info, read_info
                )
        ancestor = getattr(ancestor, "parent_branch", None)


def _value_signature(value: ArrayLike) -> tuple | None:
    """An immutable exact value comparison, including float signs and enum type.

    Object and string arrays have no supported convergence comparison. Bytes
    avoid both hash collisions and later mutation of a retained array view.
    """
    if np.ma.isMaskedArray(value):
        return None
    enum = value.possible_values if isinstance(value, EnumArray) else None
    array = np.asarray(value)
    if array.dtype.kind not in "biufcmM":
        return None
    return array.dtype.str, array.shape, enum, array.tobytes()


def _branch_registrations(simulation: "Simulation") -> set:
    """Named branch links present when a calculation starts or a value is read.

    A standalone clone need not occupy its source's registration, but its
    registered ancestors still constrain reuse through that named path.
    """
    registrations = set()
    while (parent := getattr(simulation, "parent_branch", None)) is not None:
        name = getattr(simulation, "branch_name", "default")
        branches = getattr(parent, "branches", None)
        if _registry_holds(branches, name, simulation):
            registrations.add((_safe_weakref(parent), name, _safe_weakref(simulation)))
        simulation = parent
    return registrations


def _gc_key_matches(key: object, name: str) -> bool:
    if key is name:
        return True
    if isinstance(key, str) and isinstance(name, str):
        same_text = str.__eq__(key, name) is True
        if (
            _static_class_attr(type(key), "__eq__") is str.__eq__
            and _static_class_attr(type(name), "__eq__") is str.__eq__
        ):
            return same_text
        if same_text:
            return bool(key == name)
    if hash(key) != hash(name):
        return False
    return bool(key == name)


def _gc_registered_as(branch_track: _SimulationTrack, name: str) -> bool:
    return branch_track.registered_in_parent or any(
        _gc_key_matches(key, name) for key in branch_track.gc_matched_keys
    )


def _registered_creations(branches: dict) -> dict:
    """Observed creations still registered under their original parent and name."""
    result = {}
    for branch_track, (parent_track, name) in branches.items():
        branch = branch_track.sim_ref()
        parent = parent_track.sim_ref()
        if branch is not None and parent is not None:
            parent_branches = getattr(parent, "branches", None)
            if (
                getattr(branch, "parent_branch", None) is parent
                and getattr(branch, "branch_name", None) == name
                and _registry_holds(parent_branches, name, branch)
            ):
                result[branch_track] = (parent_track, name)
        elif (
            branch is None
            and parent is None
            and branch_track.parent_track is parent_track
            and branch_track.branch_name == name
            and _gc_registered_as(branch_track, name)
        ):
            result[branch_track] = (parent_track, name)
    return result


def _branch_path(track: _SimulationTrack, created_branches: set | None = None) -> tuple:
    """Identify recreated ``get_branch`` branches, keeping direct clones distinct.

    A direct clone retains its source's name and parent but has independent
    inputs. It anchors a new path by identity, even if later registered under
    the source's name; only branches made by ``get_branch`` compare by name.
    """
    names = []
    cur = track
    seen = {cur}
    while True:
        sim = cur.sim_ref()
        if sim is not None:
            parent = getattr(sim, "parent_branch", None)
            if (
                parent is not None
                and parent is not sim
                and getattr(sim, "_fixed_point_branch", False)
                and (created_branches is None or cur in created_branches)
            ):
                next_track = _track_for(parent)
                if next_track in seen:
                    break
                names.append(sim.branch_name)
                seen.add(next_track)
                cur = next_track
                continue
        elif (
            cur.parent_track is not None
            and cur.fixed_point_branch
            and (created_branches is None or cur in created_branches)
        ):
            next_track = cur.parent_track
            if next_track in seen:
                break
            names.append(cur.branch_name)
            seen.add(next_track)
            cur = next_track
            continue
        break
    return cur, tuple(reversed(names))


def _note_input_change(
    simulation: "Simulation",
    operation: str,
    variable: str,
    period: Period | None,
    branch_name: str,
    value: ArrayLike | None = None,
) -> None:
    """Record actual stores and deletes in each frame observing this context."""
    frames = _calculation_frames.get()
    if not frames:
        _taint_waiting_frames(simulation)
        return
    # Deletes and raw holder writes need not change an input epoch. They can
    # still change what a foreign calculation reads during this attempt.
    for frame in frames:
        frame.attempt_cache.clear()
    signature = _value_signature(value) if operation == "set" else None
    if operation == "set" and signature is None:
        for frame in frames:
            frame.untracked_changes = True
        return
    for frame in frames:
        if _is_exotic_branch(simulation, frame_sim=frame.simulation):
            _retain_branch(frame, simulation, known_parent=_safe_parent_of(simulation))
    sim_track = _track_for(simulation)
    change = (
        operation,
        sim_track,
        branch_name,
        variable,
        period,
        signature,
    )
    for frame in frames:
        frame.note_branch(sim_track)
        if (
            simulation is frame.simulation
            or getattr(simulation, "parent_branch", None) is None
        ):
            frame.untracked_changes = True
        frame.changes.append(change)


def _taint_waiting_frames(simulation: "Simulation") -> None:
    """An unobserved mutation cannot certify a waiting calculation's fixed point.

    A thread without a formula context can write before the first read, so
    counting only drops since that read would miss its mutation entirely.
    The simulation and its ancestors may have frames waiting on that thread.
    """
    _note_unobserved_activity()
    while simulation is not None:
        open_frames: Any = getattr(simulation, "_open_frames", None)
        if open_frames is not None:
            for frame in tuple(open_frames):
                frame.untracked_changes = True
        simulation = getattr(simulation, "parent_branch", None)


class _CurrentLawSource:
    """Where a simulation's current-law values come from.

    ``compares`` says whether the simulation compares with current law (it
    was built with a reform, or a simulation was assigned to its
    ``baseline``). ``simulation`` is the simulation that calculates
    current-law values for it, once built or assigned, and ``owner`` the one
    it is built from. A simulation shares this record with the branches
    ``get_branch`` makes of it, as it shared its ``baseline`` before: a
    branch reads its parent's copy, built once from the parent's inputs.
    Assigning ``baseline`` gives the simulation a new record, so branches
    made before keep the old one. ``assigned`` marks a simulation assigned to
    ``baseline``, which core keeps as it was given and never makes read-only.
    """

    def __init__(
        self,
        owner: "Simulation",
        compares: bool,
        simulation: Optional["Simulation"] = None,
        assigned: bool = False,
    ):
        self.owner = owner
        self.compares = compares
        self.simulation = simulation
        self.assigned = assigned
        self.building = False

    def get(self, make_read_only: bool) -> "Simulation":
        """The current-law copy, built first if there is none yet.

        With ``make_read_only``, as for a declared call, a copy core built is
        made read-only (see ``Simulation.make_read_only``).
        """
        copy = self.simulation
        if copy is None:
            if self.building:
                raise RuntimeError(
                    "The current-law copy of this simulation was requested while "
                    "it was being built. _build_current_law_simulation must not "
                    "read current-law values or the baseline alias."
                )
            self.building = True
            try:
                copy = self.owner._build_current_law_simulation()
            finally:
                self.building = False
            # The copy is current law: it compares with nothing.
            copy.__dict__["_current_law"] = _CurrentLawSource(copy, compares=False)
            # It starts from the values supplied to the simulation it is
            # built from, as calculated values.
            self.owner._seed_current_law_copy(copy)
            self.simulation = copy
        if make_read_only and not self.assigned:
            copy.make_read_only()
        return copy

    def for_announced_branch(
        self, source: "Simulation", clone: "Simulation"
    ) -> "_CurrentLawSource":
        """The record for a clone of ``source`` announced as a branch.

        ``get_branch`` replaces it with ``source``'s own record once the
        clone is made, so its branches read ``source``'s copy. A caller that
        announces a clone as a branch only to share arrays (as
        policyengine-uk's subsample does) keeps this one: it does not refer to
        ``source``, and a copy that is a branch of ``source`` is not kept, so
        the clone builds its own from its own inputs when it needs one. A
        simulation assigned to ``baseline`` that is not a branch of
        ``source`` is shared, as ``clone`` shares it.
        """
        copy = self.simulation
        if copy is not None and getattr(copy, "parent_branch", None) is source:
            copy = None
        return _CurrentLawSource(
            clone,
            self.compares,
            simulation=copy,
            assigned=self.assigned and copy is not None,
        )

    def for_clone(
        self,
        source: "Simulation",
        clone: "Simulation",
        debug: bool,
        trace: bool,
    ) -> "_CurrentLawSource":
        """The record for a clone of ``source``, whose record this is.

        A copy not built yet is not shared: the clone builds its own from its
        own inputs when it needs one. A built copy that is a branch of
        ``source`` is copied for the clone, as a branch of the clone; any
        other (a simulation a country package built and assigned) is shared.
        """
        copy = self.simulation
        if copy is None or getattr(copy, "parent_branch", None) is not source:
            return _CurrentLawSource(
                clone, self.compares, simulation=copy, assigned=self.assigned
            )
        # A copy of the copy, not a new branch of the clone: the clone's
        # cached arrays include values calculated under ``source``'s policy,
        # which a new branch would read as its own.
        new_copy = copy.clone(debug=debug, trace=trace, clone_tax_benefit_system=False)
        new_copy.parent_branch = clone
        # A copy traced in its simulation (as the builder makes it) is traced
        # in the clone.
        if copy.tracer is source.tracer:
            new_copy.tracer = clone.tracer
        if source.branches.get(copy.branch_name) is copy:
            clone.branches[copy.branch_name] = new_copy
        return _CurrentLawSource(
            clone, self.compares, simulation=new_copy, assigned=self.assigned
        )


@dataclass(frozen=True)
class PreservedUserInput:
    variable_name: str
    branch_name: str
    period: Period
    value: object
    storage: str
    disk_key: str | None = None
    disk_file: str | None = None
    disk_enum: object = None


def _untraced(parameters_at_instant: object) -> object:
    """The parameter tree at an instant, without a tracing view around it.

    A country package can trace its own parameter root, so reading it gives a
    tracing view. Core's own checks read the tree through this, so that they
    are not recorded as reads of the variable's formula.
    """
    if isinstance(parameters_at_instant, TracingParameterNodeAtInstant):
        return parameters_at_instant.parameter_node_at_instant
    return parameters_at_instant


def _is_abolished(
    system: "TaxBenefitSystem", name: str, requested: Period | None
) -> bool:
    """Check the switch without recording it as a formula parameter."""
    try:
        # An ETERNITY variable can be requested without a date.
        if requested is None or system.parameters is None:
            return False
        gov = getattr(_untraced(system.parameters(requested.start)), "gov", None)
        if gov is not None and gov.abolitions[name]:
            return True
    except Exception:
        # A system can lack the parameter tree or this variable's switch.
        pass
    return False


def _converts_period(variable: Variable, requested: Period) -> bool:
    """Check whether a plain read converts between months and years."""
    return (variable.definition_period == MONTH and requested.unit == YEAR) or (
        variable.definition_period == YEAR and requested.unit == MONTH
    )


def _prepare_inputs(
    system: "TaxBenefitSystem",
    inputs: list[tuple[str, str | int | Period, ArrayLike]],
    sizes: int | dict[str, Population],
) -> list[tuple[str, Period, ArrayLike]]:
    """Check periods and flags before replacing populations or writing inputs."""
    prepared: list[tuple[str, Period, ArrayLike]] = []
    for name, date, raw in inputs:
        variable = system.get_variable(name, check_existence=True)
        when = _input_period(variable, date)
        value = raw
        if (
            variable.value_type is bool
            and not variable.is_neutralized
            and (variable.end is None or when.start.date <= variable.end)
        ):
            count = (
                sizes if isinstance(sizes, int) else sizes[variable.entity.key].count
            )
            if isinstance(sizes, int):
                # Flat situations can report the caller's original period key.
                value = np.asarray(
                    parse_boolean_input(variable, date, raw, [name, date])
                )
            else:
                value = variable.parse_boolean_input(raw)
            _check_input_length(variable, value, count, when)
        prepared.append((name, when, value))
    return prepared


def _has_untracked_custom_ancestor(obj: object) -> bool:
    cur: object = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cur_dict = _own_instance_dict(cur)
        existing = dict.get(cur_dict, _TRACK_ATTR) if cur_dict is not None else None
        if isinstance(existing, _SimulationTrack) and existing.matches(cur):
            return False
        if _has_custom_tracked_access(cur):
            return True
        next_parent = _safe_raw_attr(cur, "parent_branch")
        if next_parent is cur:
            return False
        cur = next_parent
    return False


def _safe_parent_track(child: object, parent: object) -> _SimulationTrack | None:
    if (
        not issubclass(type(parent), Simulation)
        or not isinstance(parent, Simulation)
        or parent is child
    ):
        return None
    parent_dict = _own_instance_dict(parent)
    existing = dict.get(parent_dict, _TRACK_ATTR) if parent_dict is not None else None
    if isinstance(existing, _SimulationTrack) and existing.matches(parent):
        return existing
    if _has_untracked_custom_ancestor(parent):
        return None
    return _track_for(parent)


class Simulation:
    """Represents a simulation, and handles the calculation logic"""

    default_tax_benefit_system: type["TaxBenefitSystem"] = None
    """The default tax-benefit system class to use if none is provided."""

    branch_name: str
    parent_branch: "Simulation | None"
    _fixed_point_branch: bool
    # Counters read on every calculation (see ``set_input``). Class defaults,
    # so a subclass that skips ``__init__`` reads them too; incrementing one
    # gives the simulation its own.
    _input_epoch: int = 0  # drops on this simulation
    _inputs_set: int = 0  # inputs stored through ``Holder.set_input``

    def _mirror_tracked_attr(self, name: str, value: object = _MISSING) -> None:
        sim_dict = _own_instance_dict(self)
        track = dict.get(sim_dict, _TRACK_ATTR) if sim_dict is not None else None
        if not (isinstance(track, _SimulationTrack) and track.matches(self)):
            return
        if value is _MISSING and _has_custom_attr_getter(self, name):
            return
        if name == "branch_name":
            raw = (
                _safe_raw_attr(self, "branch_name", "default")
                if value is _MISSING
                else value
            )
            track.branch_name = raw if isinstance(raw, str) else "default"
            track.registered_in_parent = False
        elif name == "parent_branch":
            parent = (
                _safe_raw_attr(self, "parent_branch") if value is _MISSING else value
            )
            track.parent_track = _safe_parent_track(self, parent)
            track.registered_in_parent = False
        elif name == "_fixed_point_branch":
            raw_fp = (
                _safe_raw_attr(self, "_fixed_point_branch", default=False)
                if value is _MISSING
                else value
            )
            track.fixed_point_branch = bool(raw_fp)
        elif name == "_input_epoch":
            raw_ep = (
                _safe_raw_attr(self, "_input_epoch", track.epoch)
                if value is _MISSING
                else value
            )
            track.epoch = _as_int_counter(raw_ep, track.epoch)
        elif name == "_inputs_set":
            raw_in = (
                _safe_raw_attr(self, "_inputs_set", track.inputs_set)
                if value is _MISSING
                else value
            )
            track.inputs_set = _as_int_counter(raw_in, track.inputs_set)

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        """Register each new simulation instance in the live weak-sim set."""
        super_new = super().__new__
        instance = (
            super_new(cls)
            if super_new is object.__new__
            else super_new(cls, *args, **kwargs)
        )
        _register_live_sim(instance)
        return instance

    def __setstate__(self, state: dict) -> None:
        """Restore copied/unpickled state and track non-dict branch registries."""
        super_setstate = getattr(super(), "__setstate__", None)
        if super_setstate is not None:
            super_setstate(state)
        elif isinstance(state, tuple) and len(state) == _PAIR_STATE_LEN:
            dict_state, slot_state = state
            if dict_state is not None:
                self.__dict__.update(dict_state)
            if slot_state is not None:
                for key, val in slot_state.items():
                    setattr(self, key, val)
        elif state is not None:
            self.__dict__.update(cast("Any", state))
        _register_live_sim(self)
        sim_dict = _own_instance_dict(self)
        if sim_dict is not None and dict.__contains__(sim_dict, "branches"):
            _cache_proxy_referent_from_value(dict.__getitem__(sim_dict, "branches"))

    def __setattr__(self, name: str, value: object) -> None:
        """Mirror branch metadata and counter updates to any attached track."""
        if name == "branches":
            _register_live_sim(self)
            _cache_proxy_referent_from_value(value)
            if type(value) is not dict:
                _bump_exotic_registry_epoch()
                _retain_non_dict_registry_branches(self)
            elif value:
                _bump_exotic_registry_epoch()
        super().__setattr__(name, value)
        if name in _TRACKED_SIM_ATTRS:
            Simulation._mirror_tracked_attr(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Mirror branch metadata and counter deletions to any attached track."""
        super().__delattr__(name)
        if name in _TRACKED_SIM_ATTRS:
            Simulation._mirror_tracked_attr(self, name)

    def __del__(self) -> None:
        """Snapshot live metadata and parent registration before GC clears refs."""
        resurrected = False
        try:
            if sys is None or sys.is_finalizing():
                return
            if _SimulationTrack is None or _snapshot_before_gc is None:
                return
            if (
                _ALL_OPEN_FRAMES
                and _is_in_sim_weak_registry(self)
                and _retain_weak_aliased_branch(self, finalizing=True)
            ):
                resurrected = True
                return
            sim_dict = _own_instance_dict(self)
            track = dict.get(sim_dict, _TRACK_ATTR) if sim_dict is not None else None
            if isinstance(track, _SimulationTrack):
                _snapshot_before_gc(self, track)
        finally:
            if not resurrected:
                super_del = getattr(super(), "__del__", None)
                if super_del is not None:
                    super_del()

    _calculations_in_flight: int = 0  # ``calculate``/``calculate_add`` running
    _calculations_started: int = 0  # ``_calculate`` calls begun
    _requested_variables: set | None = None
    _store_history: StoreHistory | None = None  # see ``_get_store_history``
    _open_frames: set | None = None  # the ``_Frame``s open here, any thread
    # Set while ``count_calculations`` runs; see ``_calculation_counts.py``.
    _calculation_counts: CalculationCounts | None = None
    # Set while ``record_dependencies`` runs; see ``tracers.dependency_recorder``.
    _dependency_recorder: Optional["DependencyRecorder"] = None

    default_tax_benefit_system_instance: "TaxBenefitSystem" = None
    """The default tax-benefit system instance to use if none is provided. This requires that the tax-benefit system is initialised when importing a country package. This will slow down the import, but may speed up individual simulations."""

    default_dataset: Dataset = None
    """The default dataset class to use if none is provided."""

    default_role: str = "member"
    """The default role to assign people to groups if none is provided."""

    default_input_period: str = None
    """The default period to use when inputting variables."""

    default_calculation_period: str = None
    """The default period to calculate for if none is provided."""

    datasets: list[Dataset] = []
    """The list of datasets available for this simulation."""

    _supplied_current_law: SuppliedCurrentLawValues | None = None
    """Stored current-law values supplied to this simulation, ready for its
    reads (see :meth:`supply_current_law_values`)."""

    is_over_dataset: bool = False
    """Whether this simulation is built over a dataset."""

    macro_cache_read: bool = False
    """Whether to read from the macro cache."""

    macro_cache_write: bool = False
    """Whether to write to the macro cache."""

    _macro_writes_stopped: ClassVar[bool] = False
    """Whether a calculation in this process has returned a spiral default.

    Results built on it can reach any simulation here, so none writes the
    macro cache again. Copies sent to another process don't carry this.
    """

    start_instant: Instant | None = None
    """The earliest data input instant of the simulation."""

    # Set by ``make_read_only``; see ``read_only``.
    _read_only: bool = False

    # The parameter tree's top node's ``children`` mapping, and the nodes
    # counting changes to the tree (see ``change_counting_nodes``) with their
    # counts, when ``make_read_only`` ran.
    _read_only_parameters: (
        tuple[dict[str, Any] | None, tuple[tuple[Any, int], ...]] | None
    ) = None

    @property
    def read_only(self) -> bool:
        """Whether the simulation refuses changes to its inputs, stored values
        and tax-benefit system. Only :meth:`make_read_only` sets it, and it is
        copied to nothing else: a clone or branch of a read-only simulation is
        not read-only.
        """
        return self._read_only

    # The temporary folder this simulation made for the values it stores on
    # disk, if it made one (see ``data_storage_dir``).
    _storage_directory: TemporaryStorageDirectory = None
    # The folder that one is made in; ``None`` for the default temporary
    # folder (see ``clone``).
    _storage_dir_parent: str = None
    # The process ``_data_storage_dir`` is for: the one that made the
    # simulation or the folder, or first stored a value on disk in it.
    _storage_dir_pid: int = None
    # The live temporary folder a simulation made that is or contains this
    # simulation's folder, or, until this one makes its folder, the folder
    # it will make it in: kept alive while this simulation is, since
    # removing it would remove this simulation's folder (see
    # ``_data_storage_dir``).
    _storage_dir_keeper: TemporaryStorageDirectory = None

    @property
    def _data_storage_dir(self) -> str | None:
        """The folder this simulation stores values on disk in, once it has
        one. Set it to choose the folder (see ``data_storage_dir``).
        """
        # Kept in the instance's ``__dict__`` under the same name, which
        # this property takes precedence over.
        return self.__dict__.get("_data_storage_dir")

    @_data_storage_dir.setter
    def _data_storage_dir(self, path: str | None) -> None:
        self.__dict__["_data_storage_dir"] = path
        # A folder in a temporary folder a simulation made (another
        # simulation's, given to this one, say) goes when that one is
        # removed, so this simulation keeps that one alive.
        self._storage_dir_keeper = (
            None if path is None else directory_containing(os.fspath(path))
        )

    @property
    def tax_benefit_system(self) -> "TaxBenefitSystem":
        """The tax-benefit system the simulation calculates with.

        Kept in the instance's ``__dict__`` under the same name, which this
        property takes precedence over, so ``clone`` copies it with the rest
        of the instance. Assigning it on a read-only simulation raises
        ``ReadOnlySimulationError`` (see :meth:`make_read_only`).
        """
        try:
            return self.__dict__["tax_benefit_system"]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute 'tax_benefit_system'"
            ) from None

    @tax_benefit_system.setter
    def tax_benefit_system(self, system: "TaxBenefitSystem") -> None:
        refuse_on_read_only(self, "Assigning tax_benefit_system")
        self.__dict__["tax_benefit_system"] = system
        recorder = self.__dict__.get("_dependency_recorder")
        if recorder is not None:
            recorder._system_assigned(self)

    @tax_benefit_system.deleter
    def tax_benefit_system(self) -> None:
        refuse_on_read_only(self, "Deleting tax_benefit_system")
        try:
            del self.__dict__["tax_benefit_system"]
        except KeyError:
            raise AttributeError("tax_benefit_system") from None

    def __init__(
        self,
        tax_benefit_system: "TaxBenefitSystem" = None,
        populations: dict[str, Population] = None,
        situation: dict = None,
        dataset: str | type[Dataset] = None,
        reform: Reform = None,
        trace: bool = False,
        default_input_period: str = None,
        default_calculation_period: str = None,
        current_law_values: CurrentLawValues | None = None,
    ):
        self.default_input_period = default_input_period or self.default_input_period
        self.default_calculation_period = (
            default_calculation_period or self.default_calculation_period
        )
        if tax_benefit_system is None:
            if self.default_tax_benefit_system_instance is not None and reform is None:
                tax_benefit_system = self.default_tax_benefit_system_instance
            else:
                tax_benefit_system = _call_step(
                    "Simulation.default_tax_benefit_system",
                    lambda: self.default_tax_benefit_system(reform=reform),
                )
            self.tax_benefit_system = tax_benefit_system

        self.reform = reform
        self.tax_benefit_system = tax_benefit_system
        self.branch_name = "default"
        self.dataset = dataset

        if dataset is None:
            if self.default_dataset is not None:
                dataset = self.default_dataset
        self.is_over_dataset = dataset is not None

        self.invalidated_caches = set()
        self._fast_cache: dict = {}
        # ``set_input`` records each (variable_name, branch_name, period) it
        # populates so ``_invalidate_all_caches`` can tell user-provided
        # source data apart from formula-computed caches. Without this the
        # post-``apply_reform`` cache wipe would also wipe the dataset the
        # simulation was loaded from. The record follows this simulation's
        # storage: each entry names one stored value (the period is the one
        # storage keys it under), ``delete_arrays`` drops the entries for the
        # values it deletes, and ``clone`` (so also ``get_branch``) gives the
        # copy its own record.
        self._user_input_keys: set[tuple[str, str, Period]] = set()
        # What this simulation's values may have been calculated from; each
        # branch starts with a copy (see ``set_input``).
        self._store_history = StoreHistory()
        self.debug: bool = False
        self.trace: bool = trace
        self.tracer: SimpleTracer = SimpleTracer() if not trace else FullTracer()
        self.opt_out_cache: bool = False
        # controls the spirals detection; check for performance impact if > 1
        self.max_spiral_loops: int = 10
        self.memory_config: MemoryConfig = None
        self._data_storage_dir: str = None
        self._storage_dir_pid = os.getpid()

        self.branches: dict[str, Simulation] = {}
        self.has_axes = False

        np.random.seed(0)

        self.__dict__["_initializing"] = True
        try:
            if situation is not None:
                if dataset is not None:
                    raise ValueError(
                        "You provided both a situation and a dataset. Only one input method is allowed."
                    )
                self.build_from_populations(
                    self.tax_benefit_system.instantiate_entities()
                )
                from policyengine_core.simulations.simulation_builder import (
                    SimulationBuilder,
                )  # Import here to avoid circular dependency

                builder = SimulationBuilder()
                builder.default_period = self.default_input_period
                builder.build_from_dict(self.tax_benefit_system, situation, self)
                self.has_axes = builder.has_axes

            if populations is not None:
                self.build_from_populations(populations)

            if dataset is not None:
                if isinstance(dataset, str):
                    if "hf://" in dataset:
                        owner, repo, filename, version = parse_hf_url(dataset)
                        dataset = download_huggingface_dataset(
                            repo=f"{owner}/{repo}",
                            repo_filename=filename,
                            version=version,
                        )
                    elif "gs://" in dataset:
                        bucket, file_path, version = parse_gs_url(dataset)
                        dataset = download_gcs_file(
                            bucket=bucket,
                            file_path=file_path,
                            version=version,
                        )
                    datasets_by_name = {
                        dataset.name: dataset for dataset in self.datasets
                    }
                    if dataset in datasets_by_name:
                        dataset = datasets_by_name.get(dataset)
                    elif Path(dataset).exists():
                        dataset = Dataset.from_file(dataset, self.default_input_period)
                if isinstance(dataset, type):
                    self.dataset: Dataset = dataset(require=True)
                elif isinstance(dataset, pd.DataFrame):
                    self.dataset = Dataset.from_dataframe(
                        dataset, self.default_input_period
                    )
                else:
                    self.dataset = dataset
                self.build_from_dataset()
        finally:
            self.__dict__.pop("_initializing", None)

        self.tax_benefit_system.simulation = self

        if self.reform is not None:
            self.tax_benefit_system.apply_reform_set(self.reform)

        # Backwards compatibility methods
        self.calc = self.calculate
        self.df = self.calculate_dataframe

        recorded_input_names = {
            name for name, _branch_name, _period in self._user_input_keys
        }
        if populations is not None:
            # Populations passed in may already hold values this simulation
            # did not record.
            recorded_input_names.update(
                name
                for population in self.populations.values()
                for name, holder in population._holders.items()
                if len(holder.get_known_periods()) > 0
            )
        # A reform may have moved a recorded variable to another entity, leaving
        # its value in a holder this simulation no longer reads.
        self.input_variables = [
            name
            for name, variable in self.tax_benefit_system.variables.items()
            if name in recorded_input_names
            and name in self.populations[variable.entity.key]._holders
        ]

        self.situation_input = situation
        if self.situation_input is not None:
            original_input = json.loads(json.dumps(self.situation_input))
            if original_input.get("axes") is not None:
                original_input["axes"] = {}
            # Hash the situation input to a random number, so situations with axes behave the
            # same ways as the same situations without axes. ``sort_keys=True``
            # keeps the hash stable across equivalent inputs built from differently
            # ordered dicts, and ``_stable_hash_to_seed`` keeps it stable across
            # Python processes (built-in ``hash`` is randomized per process).
            hashed_input = _stable_hash_to_seed(
                json.dumps(original_input, sort_keys=True)
            )
            np.random.seed(hashed_input)

        # A reform simulation compares with current law. The simulation that
        # calculates its current-law values is built when first needed (see
        # ``current_law_simulation``), from the inputs held then.
        self._current_law = _CurrentLawSource(self, compares=reform is not None)

        self.parent_branch = None

        # Stored current-law values, checked against the population just
        # built (see ``supply_current_law_values``).
        if current_law_values is not None:
            self.supply_current_law_values(current_law_values)

        if _open_dependency_recordings:
            _note_unrecorded_simulation(self)

    def make_read_only(self) -> None:
        """Make this simulation refuse every change to its inputs, stored
        values and tax-benefit system.

        It still calculates a value it does not hold yet, and keeps it. From
        here on:

        - ``set_input`` and ``delete_arrays`` (on the simulation or one of its
          holders), ``drop_computed_arrays``, ``invalidate_cache_entry``,
          ``apply_reform``, ``subsample``, ``build_from_dataset``,
          ``build_from_populations`` and assigning or deleting
          ``tax_benefit_system`` raise ``ReadOnlySimulationError`` and change
          nothing. As a registered branch, it keeps what it holds when its
          parent applies a reform; its own branches are cleared as usual.
        - Every array it stores is non-writable: those it holds now, those it
          calculates, and those its disk storage reads back. Writing into one
          in place, as a formula that modifies an array it read would, raises
          numpy's ``ValueError``. The flag is set on the array object itself,
          so it holds for anything else holding the same object: an array
          given to ``set_input`` that was stored as it was given, or another
          simulation's array that a formula returned as it was. An array it
          still shares with the simulation it was branched from is copied
          first.
        - Its parameter tree's change counts are recorded, on the nodes
          that count the tree's changes (see ``change_counting_nodes``:
          normally the tree's top node, or the original a shallow copy of it
          shares children with). Its next calculation, including one answered
          from what it holds, raises ``ReadOnlySimulationError`` once a count
          has moved (an update anywhere in the tree, made through any
          simulation or system that shares it) or its system has another
          tree. A clone of part of the tree is a tree of its own.
        - ``get_branch`` with a name it has not registered returns a new
          branch every time and keeps it out of ``branches``, so nothing done
          through the branch stays in this simulation. The branch is part of
          the simulation, reads its values, and is not read-only: it takes
          inputs and keeps branches of its own. A second ``get_branch`` with
          the same name, including one made when core runs a calculation
          again after an input change, gets another new branch, without what
          was set on the first.

        Calling it again changes nothing, and keeps the first record of the
        parameters. Nothing else is made read-only: not a clone, and not a
        branch registered before this call (a reform simulation's current-law
        copy built before it, or one a formula made in an earlier
        calculation), which ``get_branch`` still returns as it is. A
        current-law copy built after this call is registered as
        ``baseline``, unlike the other branches it makes (see
        :meth:`current_law_simulation`). Assigning ``baseline`` raises
        ``ReadOnlySimulationError``. A pickled or deep-copied
        read-only simulation stays read-only, but a value it keeps only in its
        fast cache (a variable its memory configuration does not store)
        comes back writable.

        Not detected:

        - formula changes made in place on its tax-benefit system object
          (``neutralize_variable``, ``update_variable``, ``add_variable``), by
          a branch that shares the system (``get_branch`` without
          ``clone_system``) or anything else holding it;
        - parameter edits that record no change: assigning ``values_list`` or
          a ``ParameterAtInstant``'s value, or ``add_child``, outside
          ``TaxBenefitSystem.modify_parameters``;
        - writes made through a holder's low-level ``_set`` or
          ``put_in_cache``, or straight into its storage, which still store
          (non-writable) values, replacing what is stored;
        - the populations' structure arrays (IDs, memberships and roles),
          which stay writable: clones and branches share them;
        - writes through a view of a stored array taken before this call, or
          into an array object a formula returned as a view of another
          simulation's writable array.
        """
        if self.read_only:
            return
        parameters = self.tax_benefit_system.parameters
        self._read_only_parameters = (
            getattr(parameters, "children", None),
            tuple(
                (counting_node, getattr(counting_node, "_change_count", 0))
                for counting_node in change_counting_nodes(parameters)
            ),
        )
        self._read_only = True
        for population in getattr(self, "populations", {}).values():
            for holder in population._holders.values():
                holder._make_read_only()
        for array in (getattr(self, "_fast_cache", None) or {}).values():
            make_non_writable(array)

    def _refuse_if_parameters_changed(self) -> None:
        """Raise ``ReadOnlySimulationError`` if the parameters a read-only
        simulation recorded have changed since (see :meth:`make_read_only`).

        The tree is the same while its top node holds the same ``children``
        mapping: a shallow copy of the top node (policyengine-us makes one
        for each traced simulation) holds the original's, while a clone or
        another tree holds its own.
        """
        recorded_children, recorded_change_counts = self._read_only_parameters
        parameters = self.tax_benefit_system.parameters
        if getattr(parameters, "children", None) is not recorded_children:
            raise ReadOnlySimulationError(
                "The tax-benefit system of this read-only simulation has a "
                "different parameter tree from the one it had when "
                "make_read_only() was called, so the values it holds may no "
                "longer match its parameters."
            )
        for counting_node, recorded_change_count in recorded_change_counts:
            if getattr(counting_node, "_change_count", 0) != recorded_change_count:
                raise ReadOnlySimulationError(
                    "A parameter of this read-only simulation changed after "
                    "make_read_only() was called, so the values it holds may "
                    "no longer match its parameters."
                )

    def _current_law_source(self) -> _CurrentLawSource:
        """This simulation's record of where its current-law values come from.

        A simulation that core's ``__init__`` did not build (a country
        package may build its own) gets one when first asked: it compares
        with current law only once a simulation is assigned to ``baseline``.
        """
        source = self.__dict__.get("_current_law")
        if source is None:
            # A simulation saved by a core that kept ``baseline`` as an
            # instance attribute, which the ``baseline`` property now hides.
            saved_baseline = self.__dict__.pop("baseline", None)
            source = _CurrentLawSource(
                self,
                compares=saved_baseline is not None,
                simulation=saved_baseline,
                assigned=saved_baseline is not None,
            )
            self.__dict__["_current_law"] = source
        return source

    def _report_current_law_call(
        self,
        call: str,
        variable: str | None = None,
        period: Period | None = None,
    ) -> None:
        """Report a declared current-law call to this simulation's tracer.

        A tracer without ``record_current_law_call`` (one written before core
        reported these calls) is not told.
        """
        record = getattr(getattr(self, "tracer", None), "record_current_law_call", None)
        if record is None:
            return
        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        record(call, variable, period, getattr(self, "branch_name", "default"))

    @property
    def compares_with_current_law(self) -> bool:
        """Whether this simulation compares with current law.

        True for a simulation built with a reform, and for its branches;
        False without a reform, and for the current-law copy itself.
        Assigning ``baseline`` changes it: a simulation makes it true, and
        ``None`` false. A declared call: it is reported to the simulation's
        tracer, and it never builds the current-law copy.
        """
        self._report_current_law_call("compares_with_current_law")
        return self._current_law_source().compares

    @property
    def current_law_system(self) -> "TaxBenefitSystem":
        """The tax-benefit system of current law, without building a copy.

        For a simulation that compares with current law, the system its
        current-law copy calculates with: the copy's, once built or assigned,
        and before that the ``default_tax_benefit_system_instance`` of the
        simulation it will be built from. Otherwise this simulation's own
        system. A declared call, reported to the simulation's tracer.
        """
        self._report_current_law_call("current_law_system")
        return self._current_law_system()

    def _current_law_system(self) -> "TaxBenefitSystem":
        source = self._current_law_source()
        if not source.compares:
            return self.tax_benefit_system
        if source.simulation is not None:
            return source.simulation.tax_benefit_system
        return source.owner.default_tax_benefit_system_instance

    def current_law_simulation(self) -> "Simulation":
        """The simulation that calculates this simulation's current-law values.

        For a simulation that compares with current law, the current-law
        copy, built on the first call (by :meth:`_build_current_law_simulation`)
        from the inputs the simulation holds then, and registered in
        ``branches`` as ``baseline``, on a read-only simulation too (unlike
        its other branches). A branch gets its parent's. A copy core built is
        made read-only (see :meth:`make_read_only`); a simulation assigned to
        ``baseline`` is returned as it was given.
        Without a comparison, this simulation itself. A declared call,
        reported to the simulation's tracer.
        """
        self._report_current_law_call("current_law_simulation")
        source = self._current_law_source()
        if not source.compares:
            return self
        return source.get(make_read_only=True)

    def supply_current_law_values(self, values: CurrentLawValues) -> None:
        """Use stored current-law values for this simulation's declared reads.

        ``values`` (a ``CurrentLawValues``; see
        ``policyengine_core.simulations.current_law_values``) are what a
        simulation run without a reform calculated over the same population.
        ``Simulation(..., current_law_values=values)`` calls this once its
        population is built. A caller that builds the population after
        construction, or a simulation that does not run core's constructor,
        calls it once the population is in place.

        Core checks one thing: each entity's ID array must equal the one saved
        with the values, element by element, with the same entities on both
        sides. To build arrays it can read, it also maps each Enum value to
        the variable's Enum class in the current-law system by member name,
        and checks each array's length against its variable's entity. Any of
        these failing raises ``CurrentLawValuesMismatchError``, naming the
        entity or the variable, and leaves the simulation as it was. Every
        other check on where the values came from (current law, dataset,
        year, model version and settings) belongs to the caller.

        While the simulation compares with current law,
        ``Population.current_law`` (called without options) and
        :meth:`supplied_current_law_value` return a supplied value, not
        writable, without building the current-law copy, except where the
        simulation holds an input for that variable and period when the
        values are supplied (current law then starts from that input, as a
        copy built from those inputs does).
        A copy core builds
        starts from the supplied values as calculated values, so its branches
        do too; a simulation assigned to ``baseline`` is kept as it was given.
        A period or option not supplied is calculated by the copy. Supplied
        values are never inputs, so no uprating or carry-over starts from
        them.

        They describe current law for the inputs the simulation holds when
        they are supplied. Branches made with ``get_branch`` read them, as
        they read the simulation's copy. A clone made before the copy is built
        does not keep them: it builds its own copy from its own inputs, as a
        clone does without them. A clone made once the copy exists keeps a
        copy of that copy and the values. An input set afterwards on the
        simulation (other than for a supplied variable and period), or on its
        copy through the deprecated ``baseline`` alias, is not reflected in
        them. A deep copy or pickle of the simulation keeps them, with its
        inputs. :meth:`subsample` and :meth:`build_from_populations` drop them
        and log a warning on the
        ``policyengine_core.simulations.current_law_values`` logger, as does a
        read or a copy built after the population changed some other way.

        Supplying values again replaces them for this simulation and the
        branches made afterwards. Raises ``ValueError`` on a simulation that
        reads another simulation's current-law copy (a branch, or a clone of
        one: supply them to the simulation the branch was made from) and once
        the copy core
        builds exists, since it has calculated without them, and
        ``ReadOnlySimulationError`` on a read-only simulation.
        """
        refuse_on_read_only(self, "supply_current_law_values")
        current_law = self._current_law_source()
        if current_law.owner is not self:
            raise ValueError(
                "This simulation reads the current-law copy of the simulation "
                "it was branched from (it is a branch, or a clone of one); "
                "supply current-law values to that simulation."
            )
        if current_law.simulation is not None and not current_law.assigned:
            raise ValueError(
                "Current-law values must be supplied before the simulation's "
                "current-law copy is built, and this simulation has built it."
            )
        check_population(self, values)
        system = self._current_law_system()
        supplied = prepare_supplied_values(values, system)
        # Where this simulation holds an input, current law starts from it, as
        # a copy built from these inputs does: such a value is not used.
        # Decided here, once, so every read in the run agrees, as they do
        # without supplied values, whatever inputs are set later.
        for variable_name, key in list(supplied.arrays):
            variable = system.variables.get(variable_name)
            if variable is not None and self._holds_input_for(
                variable, key.to_period()
            ):
                del supplied.arrays[(variable_name, key)]
        self.__dict__["_supplied_current_law"] = supplied

    def supplied_current_law_value(
        self, variable_name: str, period: Period | str | None = None
    ) -> ArrayLike | None:
        """The supplied current-law value of ``variable_name``, or ``None``.

        For helpers that have a cheaper way to proceed than calculating
        current law: it never builds the current-law copy. ``None`` when the
        simulation does not compare with current law, when no values were
        supplied (see :meth:`supply_current_law_values`), when they hold
        nothing for that period, or when the simulation held an input for the
        variable and period when they were supplied. The array is not
        writable. The variable must
        declare ``current_law_read = True``, as for ``Population.current_law``.
        A declared call, reported to the simulation's tracer.
        """
        variable = self._declared_current_law_variable(
            variable_name, "supplied_current_law_value"
        )
        self.populations[variable.entity.key].check_period_validity(
            variable_name, period
        )
        self._report_current_law_call(
            "supplied_current_law_value", variable_name, period
        )
        if not self._current_law_source().compares:
            return None
        return self._supplied_current_law_array(variable, period)

    def _supplied_current_law_array(
        self, variable: Variable, period: Period | str | None
    ) -> ArrayLike | None:
        """The supplied value for a declared read, or ``None`` to calculate it."""
        supplied = self._supplied_current_law
        if supplied is None:
            return None
        array = supplied.get(variable, period)
        if array is None:
            return None
        population = self.populations.get(variable.entity.key)
        if population is None or population.count != len(array):
            # The population changed some way that did not drop them.
            self._drop_supplied_current_law(
                "the simulation's population no longer matches them"
            )
            return None
        return array

    def _holds_input_for(self, variable: Variable, period: Period | str | None) -> bool:
        if variable.name not in self.tax_benefit_system.variables:
            return False
        if variable.definition_period == ETERNITY:
            period = periods.period(ETERNITY)
        else:
            period = periods.period(period)
        holder = self.get_holder(variable.name)
        return period in holder.get_input_periods(self.branch_name)

    def _drop_supplied_current_law(self, reason: str) -> None:
        """Stop using supplied current-law values, and log why."""
        supplied = self._supplied_current_law
        if supplied is None:
            return
        self.__dict__["_supplied_current_law"] = None
        source_run_id = supplied.values.source_run_id
        current_law_values_logger.warning(
            "Dropped the current-law values supplied from simulation run %s, "
            "because %s; the current-law copy calculates them when a read needs "
            "them.",
            "(no id given)" if source_run_id is None else source_run_id,
            reason,
        )

    def _declared_current_law_variable(self, variable_name: str, call: str) -> Variable:
        """``variable_name`` in the current-law system, if it declares reads.

        Raises ``UndeclaredCurrentLawReadError`` naming ``call`` otherwise.
        """
        from policyengine_core.errors import UndeclaredCurrentLawReadError

        variable = self._current_law_system().get_variable(
            variable_name, check_existence=True
        )
        if not variable.current_law_read:
            raise UndeclaredCurrentLawReadError(
                f'The variable "{variable_name}" does not declare '
                "current_law_read = True, so formulas may not read its "
                f"current-law value with {call}(). Declare it on the variable."
            )
        return variable

    def _seed_current_law_copy(self, copy: "Simulation") -> None:
        """Store the supplied values in a current-law copy just built.

        Each is stored as a calculated value (as a formula's result is), so it
        is never an input, and uprating and carry-over never start from it.
        """
        supplied = self._supplied_current_law
        if supplied is None:
            return
        variables = copy.tax_benefit_system.variables
        seeds = [
            (variables[variable_name], key, array)
            for (variable_name, key), array in supplied.arrays.items()
            if variable_name in variables
        ]
        if any(
            len(array) != copy.populations[variable.entity.key].count
            for variable, key, array in seeds
        ):
            # The population changed some way that did not drop them.
            self._drop_supplied_current_law(
                "the simulation's population no longer matches them"
            )
            return
        for variable, key, array in seeds:
            variable_name = variable.name
            # A copy of the array: the copy is writable until a declared call
            # makes it read-only (see ``baseline``), and its values with it.
            copy.get_holder(variable_name).put_in_cache(
                array.copy(), key.to_period(), copy.branch_name, derived=True
            )

    @property
    def baseline(self) -> Optional["Simulation"]:
        """Deprecated alias: use the declared current-law calls instead.

        The current-law copy for a simulation that compares with current law
        (see :meth:`current_law_simulation`), otherwise ``None``. Reading it
        builds the copy if there is none, and does not make it read-only, so
        code that sets inputs on the baseline keeps working; the first
        declared call makes it read-only. Assigning a simulation makes it the
        copy, kept as it is given, and the simulation then compares with
        current law; assigning ``None`` stops the comparison. Assigning it on
        a read-only simulation raises ``ReadOnlySimulationError``. Each read is
        reported to the tracer as a ``baseline`` call. Formulas should use
        ``Population.current_law``, ``compares_with_current_law``,
        ``current_law_system`` and ``current_law_simulation``; the alias is
        due to be removed once country packages read current law only through
        them.
        """
        self._report_current_law_call("baseline")
        source = self._current_law_source()
        if not source.compares:
            return None
        try:
            return source.get(make_read_only=False)
        except AttributeError as error:
            # Raised from a property, it would make ``getattr(simulation,
            # "baseline", None)`` return ``None`` as if there were no copy.
            raise RuntimeError(
                f"Building the current-law copy of this simulation failed: {error}"
            ) from error

    @baseline.setter
    def baseline(self, simulation: Optional["Simulation"]) -> None:
        # It would change the values a read-only simulation's formulas read.
        refuse_on_read_only(self, "Assigning baseline")
        # A simulation saved by an earlier core keeps ``baseline`` in its
        # instance dictionary, which clones and pickles would still carry.
        self.__dict__.pop("baseline", None)
        self.__dict__["_current_law"] = _CurrentLawSource(
            self,
            compares=simulation is not None,
            simulation=simulation,
            assigned=simulation is not None,
        )

    def _make_current_law_branch(self, system: "TaxBenefitSystem") -> "Simulation":
        """A new branch named ``baseline`` that calculates under ``system``.

        Registered in ``branches`` under the name, also on a read-only
        simulation, whose other branches are not (see :meth:`make_read_only`):
        the current-law copy is part of the simulation. Traced in this
        simulation, with holders bound to ``system``, its own list of input
        variables, and no comparison with current law of its own.
        """
        current_law = self._current_law_source()
        # A new branch, not the copy the record may hold (see ``get_branch``).
        building = current_law.building
        current_law.building = True
        try:
            branch = self.get_branch("baseline")
        finally:
            current_law.building = building
        if self.read_only:
            self.branches["baseline"] = branch
        branch.__dict__["_current_law"] = _CurrentLawSource(branch, compares=False)
        # The copy is current law: values supplied for its reads are not its.
        branch.__dict__["_supplied_current_law"] = None
        branch.trace = self.trace
        branch.tracer = self.tracer
        branch.tax_benefit_system = system
        # The branch was built under this simulation's (reform) system: its
        # populations looked variables up there, and its holders kept the
        # reform's variables, so a variable the reform neutralized read as
        # the default in the branch too.
        branch._bind_to_tax_benefit_system()
        # The branch shares this simulation's list of input variables, and
        # the binding keeps a list it drops nothing from. The branch runs
        # under another system, so it keeps its own list.
        branch.input_variables = list(branch.input_variables)
        return branch

    @_timed_step()
    def _build_current_law_simulation(self) -> "Simulation":
        """Build the simulation that calculates this one's current-law values.

        Called the first time a simulation that compares with current law
        needs current-law values (see :meth:`current_law_simulation`), which
        may be in the middle of a calculation, and by :meth:`subsample` to
        build a copy it built again from the new sample. Country packages may
        override it to give the copy their own state; an override must not
        read current-law values or ``baseline`` itself.

        The copy is a branch of this simulation named ``baseline``, traced in
        this simulation, under the class's
        ``default_tax_benefit_system_instance``. It keeps the inputs this
        simulation holds now and none of the values it has calculated, which
        were calculated under the reform: so an input set on this simulation
        before the copy is built reaches the copy, and one set afterwards
        does not.
        """
        # A branch registered under the name, by code that ran before the copy
        # was needed, may hold the reform's values; the copy replaces it.
        self.branches.pop("baseline", None)
        copy = self._make_current_law_branch(self.default_tax_benefit_system_instance)
        # The branch started from everything this simulation holds, including
        # what it calculated under the reform. Keep only the inputs, and read
        # macro-cache files as this simulation does.
        macro_cache_read = self.macro_cache_read
        copy.drop_computed_arrays()
        copy.macro_cache_read = macro_cache_read
        # Nor has the copy requested what this simulation requested, which
        # ``requires_computation_after`` reads, or anything to delete once a
        # calculation ends, as a spiral in this simulation queues.
        copy._requested_variables = set()
        copy.invalidated_caches = set()
        return copy

    def apply_reform(self, reform: tuple | Reform):
        refuse_on_read_only(self, "apply_reform")
        if isinstance(reform, tuple):
            for subreform in reform:
                self.apply_reform(subreform)
        else:
            if isinstance(reform, dict):
                reform = Reform.from_dict(reform)
            reform.apply(self.tax_benefit_system)
        # Refresh holders before input replay looks them up in the new system.
        self._bind_to_tax_benefit_system()
        # Invalidate every cached value so the simulation recomputes under
        # the new tax-benefit system. Previously ``apply_reform`` left
        # ``_fast_cache``, in-memory holder storage, and on-disk holder
        # storage populated with pre-reform values, so the next
        # ``calculate`` call returned stale values (bug H3).
        self._invalidate_all_caches()

    def _invalidate_all_caches(self) -> None:
        """Purge cached formula output, preserving user-provided inputs.

        Called after ``apply_reform`` and any other operation that changes
        the tax-benefit system underneath an already-calculated simulation.

        Still-present supplied inputs are preserved from the tiers that
        hold them, so a structural reform applied after dataset load
        doesn't silently discard the dataset. A cache write replacing an
        input does not make that cached value a supplied input. Everything
        else (formula outputs, cached short-path results, on-disk caches) is
        wiped so the next ``calculate`` recomputes under the new
        tax-benefit system.

        A read-only simulation (see ``make_read_only``) keeps what it holds,
        and only its branches are cleared: it is reached here only as a
        branch of a simulation applying a reform, and if the reform changed
        its parameters, its next calculation raises instead.
        """
        if self.read_only:
            for branch in self.branches.values():
                branch._invalidate_all_caches()
            return
        self.invalidated_caches = set()
        # Snapshot user-provided inputs before wiping so they can be
        # replayed into the fresh storage. Use the storage API instead of
        # hand-building keys, since ETERNITY variables canonicalize every
        # period to the single ETERNITY storage key.
        preserved: list[PreservedUserInput] = []
        user_input_keys = getattr(self, "_user_input_keys", None) or set()
        for variable_name, branch_name, period in user_input_keys:
            holder = self.get_holder(variable_name)
            holder._seed_input_storage(period, branch_name)
            locations = holder._user_input_storage[(branch_name, str(period))][1]
            # Carry-over marks also include external cache writes. Replay
            # only tiers that still hold the recorded, supplied input.
            stored_value = (
                holder._memory_storage.get(period, branch_name)
                if "memory" in locations
                and not holder._memory_storage.is_derived(period, branch_name)
                else None
            )
            if stored_value is not None:
                preserved.append(
                    PreservedUserInput(
                        variable_name=variable_name,
                        branch_name=branch_name,
                        period=period,
                        value=stored_value,
                        storage="memory",
                    )
                )
                continue
            if (
                "disk" in locations
                and holder._disk_storage is not None
                and not holder._disk_storage.is_derived(period, branch_name)
            ):
                disk_period = (
                    periods.period(periods.ETERNITY)
                    if holder._disk_storage.is_eternal
                    else periods.period(period)
                )
                disk_key = f"{branch_name}_{disk_period}"
                disk_file = holder._disk_storage._files.get(disk_key)
                if disk_file is not None:
                    preserved.append(
                        PreservedUserInput(
                            variable_name=variable_name,
                            branch_name=branch_name,
                            period=period,
                            value=None,
                            storage="disk",
                            disk_key=disk_key,
                            disk_file=disk_file,
                            disk_enum=holder._disk_storage._enums.get(disk_file),
                        )
                    )
        self._user_input_keys = {
            (user_input.variable_name, user_input.branch_name, user_input.period)
            for user_input in preserved
        }
        # Iterate only over holders that already exist on each population —
        # lazy-creating a holder for every variable in the tax-benefit
        # system (thousands in policyengine-us) inflated the cost of
        # ``apply_reform`` from milliseconds to seconds and broke the
        # YAML full-suite on downstream repos. Untouched variables have
        # no holder and therefore nothing to wipe.
        for population in self.populations.values():
            for holder in population._holders.values():
                holder._memory_storage._arrays = {}
                holder._memory_storage._unmark_dropped_keys()
                holder._memory_storage._stop_sharing_dropped_keys()
                holder._memory_storage._forget_dropped_numbers()
                disk_storage = holder._disk_storage
                if disk_storage is not None:
                    disk_storage._files = {}
                    disk_storage._derived = set()
                    disk_storage._forget_dropped_keys()
                if hasattr(holder, "_user_input_storage"):
                    holder._user_input_storage = {}
        for frame in _calculation_frames.get():
            frame.untracked_changes = True
        self._drop_computed()
        # Replay preserved user inputs so ``calculate`` still sees them.
        for user_input in preserved:
            holder = self.get_holder(user_input.variable_name)
            if user_input.storage == "disk" and holder._disk_storage is not None:
                holder._disk_storage._files[user_input.disk_key] = user_input.disk_file
                holder._disk_storage._sequence_numbers[user_input.disk_key] = (
                    next_sequence_number()
                )
                if user_input.disk_enum is not None:
                    holder._disk_storage._enums[user_input.disk_file] = (
                        user_input.disk_enum
                    )
            else:
                holder._memory_storage.put(
                    user_input.value,
                    user_input.period,
                    user_input.branch_name,
                )
            holder._record_input_storage(
                user_input.period, user_input.branch_name, user_input.storage
            )
        for population in self.populations.values():
            for holder in population._holders.values():
                holder._record_inputs(None)
        for branch in self.branches.values():
            branch._invalidate_all_caches()

    def build_from_populations(self, populations: dict[str, Population]) -> None:
        """This method of initialisation requires the populations to be pre-initialised.

        Args:
            populations (Dict[str, Population]): A dictionary of populations, indexed by entity key.

        """
        refuse_on_read_only(self, "build_from_populations")
        # Values supplied for the population being replaced do not describe
        # the new one.
        self._drop_supplied_current_law("the simulation's population was rebuilt")
        self.populations = populations
        self.link_to_entities_instances()
        self.create_shortcuts()

        self.populations = populations
        self.persons: Population = self.populations[
            self.tax_benefit_system.person_entity.key
        ]
        self.link_to_entities_instances()
        self.create_shortcuts()

    def build_from_dataset(self) -> None:
        """Build a simulation from a dataset.

        Entity-specific role columns take precedence over a generic ``role``
        column, including period-suffixed entity role columns in flat files.
        Without either, each person receives the literal ``default_role``
        key. Only flattened-role keys match: unmatched and compound keys remain
        unrecognized rather than selecting a first role or subrole.

        A recognized implicit default with a finite role maximum must fit every
        group's membership count. Otherwise an explicit role column is required.
        Explicit dataset role columns do not validate role capacity.
        ``default_role=None`` requires a role column.
        """
        refuse_on_read_only(self, "build_from_dataset")
        from policyengine_core.simulations.simulation_builder import (
            SimulationBuilder,
        )  # Import here to avoid circular dependency

        builder = SimulationBuilder()
        builder.populations = self.tax_benefit_system.instantiate_entities()

        try:
            data = self.dataset.load()
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"The dataset file {self.dataset.name} could not be found. "
                "Make sure you have downloaded or built it using the `policyengine-core data` command."
            ) from e

        preserve_group_ids = (
            isinstance(data, pd.DataFrame)
            and data.attrs.get(_PRESERVE_GROUP_IDS) is True
        )
        if self.dataset.data_format == Dataset.FLAT_FILE:
            data_copy = {col: data[col].values for col in data.copy().columns}
            data = {col: data[col].values for col in data.columns}

        person_entity = self.tax_benefit_system.person_entity
        entity_id_field = f"{person_entity.key}_id"
        structural_columns = set()

        def get_eternity_array(name):
            if self.dataset.data_format == Dataset.FLAT_FILE:
                # Look for any column with variablename__timeperiod
                for col in data:
                    if col.split("__")[0] == name:
                        structural_columns.add(col)
                        return data[col]
            structural_columns.add(name)
            if self.dataset.data_format == Dataset.TIME_PERIOD_ARRAYS:
                return data[name][list(data[name].keys())[0]]
            return data[name]

        if self.dataset.data_format != Dataset.FLAT_FILE:
            assert entity_id_field in data, (
                f"Missing {entity_id_field} column in the dataset. Each person entity must have an ID array defined for ETERNITY."
            )
        elif entity_id_field not in data:
            data[entity_id_field] = np.arange(len(get_eternity_array("person_id")))

        entity_ids = get_eternity_array(entity_id_field)
        builder.declare_person_entity(person_entity.key, entity_ids)

        for group_entity in self.tax_benefit_system.group_entities:
            entity_id_field = f"{group_entity.key}_id"
            person_membership_id_field = f"{person_entity.key}_{group_entity.key}_id"
            if self.dataset.data_format != Dataset.FLAT_FILE:
                assert entity_id_field in data, (
                    f"Missing {entity_id_field} column in the dataset. Each group entity must have an ID array defined for ETERNITY."
                )
                entity_ids = get_eternity_array(entity_id_field)
                assert person_membership_id_field in data, (
                    f"Missing {person_membership_id_field} column in the dataset. Each group entity must have a person membership array defined for ETERNITY."
                )
                person_membership_ids = get_eternity_array(person_membership_id_field)
            else:
                # A flat file has one row per person, so it declares each
                # group only through its members' rows: their membership
                # column or, failing that, the group's ID column repeated on
                # each member's row. Ordinary flat files number groups from
                # zero. A sample already has group IDs to keep.
                membership_field = next(
                    (
                        field
                        for field in (person_membership_id_field, entity_id_field)
                        if any(column.split("__")[0] == field for column in data)
                    ),
                    person_membership_id_field,
                )
                membership_values = get_eternity_array(membership_field)
                if pd.isna(membership_values).any():
                    # np.unique would merge every missing membership into one
                    # group.
                    raise ValueError(
                        f"{int(pd.isna(membership_values).sum())} person(s) "
                        f"have no {membership_field} in the dataset."
                    )
                distinct_ids, person_membership_ids = np.unique(
                    membership_values, return_inverse=True
                )
                if preserve_group_ids:
                    entity_ids = distinct_ids
                    person_membership_ids = membership_values
                else:
                    entity_ids = np.arange(len(distinct_ids))

            builder.declare_entity(group_entity.key, entity_ids)

            person_role_field = f"{person_entity.key}_{group_entity.key}_role"
            if any(column.split("__")[0] == person_role_field for column in data):
                person_roles = get_eternity_array(person_role_field)
            elif "role" in data:
                person_roles = get_eternity_array("role")
            elif self.default_role is not None:
                default_role = next(
                    (
                        role
                        for role in group_entity.flattened_roles
                        if role.key == self.default_role
                    ),
                    None,
                )
                if default_role is not None and default_role.max is not None:
                    membership_counts = np.unique(
                        person_membership_ids, return_counts=True
                    )[1]
                    if np.any(membership_counts > default_role.max):
                        raise ValueError(
                            f"Cannot assign default role {self.default_role!r} "
                            f"to every person in {group_entity.key}: at most "
                            f"{default_role.max} member(s) per group may hold it; "
                            f"provide an explicit {person_role_field} column."
                        )
                # Preserve master's one literal default key per declared person.
                person_roles = np.full(
                    builder.populations[person_entity.key].count, self.default_role
                )
            else:
                raise ValueError(
                    f"Missing {person_role_field} column in the dataset. Each group entity must have a person role array defined for ETERNITY."
                )
            builder.join_with_persons(
                builder.populations[group_entity.key],
                person_membership_ids,
                person_roles,
            )

        if self.dataset.data_format == Dataset.FLAT_FILE:
            # Ensure we're back to all person-level data.
            data = data_copy

        inputs = []
        unknown_columns = []
        if self.dataset.data_format != Dataset.FLAT_FILE:
            for variable in data:
                if variable in self.tax_benefit_system.variables:
                    if self.dataset.data_format == Dataset.TIME_PERIOD_ARRAYS:
                        inputs.extend(
                            (variable, date, data[variable][date])
                            for date in data[variable]
                        )
                    else:
                        inputs.append(
                            (variable, self.dataset.time_period, data[variable])
                        )
                else:
                    unknown_columns.append(variable)
        else:
            for variable in data:
                if "__" in variable:
                    variable_name, time_period = variable.split("__")
                else:
                    variable_name = variable
                    time_period = self.dataset.time_period or self.default_input_period

                if variable_name not in self.tax_benefit_system.variables:
                    unknown_columns.append(variable)
                    continue

                variable_meta = self.tax_benefit_system.get_variable(variable_name)
                entity = variable_meta.entity
                population = builder.populations[entity.key]

                # A flat file has one row per person, so a group variable's
                # column holds each member's copy: take the first member's.
                # (Treating a column as already per group whenever its length
                # matched the group count put values in row order, not group
                # order, when every group had one person.)
                # With no person rows there are no groups or first members;
                # pass the empty column through without member extraction.
                if not population.entity.is_person and population.count > 0:
                    population: GroupPopulation
                    entity_level_data = population.value_from_first_person(
                        data[variable]
                    )
                else:
                    entity_level_data = data[variable]

                inputs.append((variable_name, time_period, entity_level_data))

        prepared = _prepare_inputs(self.tax_benefit_system, inputs, builder.populations)
        self.build_from_populations(builder.populations)
        # As written, like build_from_variables: an override may read it.
        for (name, given, _), (_, _, values) in zip(inputs, prepared, strict=True):
            self.set_input(name, given, values)

        # A structural column can be used even without a matching variable.
        unknown_columns = [
            col for col in unknown_columns if col not in structural_columns
        ]
        if unknown_columns:
            # A skipped column usually means the dataset was built for a
            # different model version (e.g. an input variable was renamed or
            # removed), and its data is silently lost — say so instead of
            # loading as if nothing happened.
            shown = ", ".join(sorted(unknown_columns)[:10])
            if len(unknown_columns) > 10:
                shown += f", … ({len(unknown_columns) - 10} more)"
            logging.warning(
                f"The dataset contains {len(unknown_columns)} column(s) that "
                f"do not match any variable in the tax-benefit system and "
                f"were ignored: {shown}"
            )

        self.default_calculation_period = (
            self.dataset.time_period or self.default_calculation_period
        )

        self.tax_benefit_system.data_modified = False

    @property
    def trace(self) -> bool:
        return self._trace

    @trace.setter
    def trace(self, trace: SimpleTracer) -> None:
        recorder = self.__dict__.get("_dependency_recorder")
        if recorder is not None:
            # Recording needs tracing: while ``record_dependencies`` runs, the
            # simulation keeps its recording tracer whatever is assigned (see
            # there).
            self._trace = True
            self.tracer = recorder._tracer_for(self)
            return
        self._trace = trace
        if trace:
            self.tracer = FullTracer()
        else:
            self.tracer = SimpleTracer()

    def link_to_entities_instances(self) -> None:
        for _key, entity_instance in self.populations.items():
            entity_instance.simulation = self

    def _bind_to_tax_benefit_system(self) -> None:
        """Make this simulation's populations and holders use its own system.

        For a simulation given another system after its populations were
        built: a reform simulation's current-law copy is a branch under the
        reform's system that is then given the baseline's
        (see ``_build_current_law_simulation``). Each population
        takes that system's entity, so it looks variables up there, and each
        holder takes that system's variable, so a variable the reform
        neutralized or redefined is the baseline's again. Holders, recorded
        inputs and ``input_variables`` entries are dropped for variables the
        system does not have (ones the reform added), and for variables whose
        holder was built for the reform's definition in a way a new variable
        cannot change: in another entity's population, or with storage for
        (or not for) an ``ETERNITY`` variable.

        After an in-place reform, compatible holders keep their storage and
        recorded inputs. Each existing branch binds to its own system, so
        shared-system branches follow the reform and a baseline keeps its
        baseline variables. This replaces ``input_variables`` and the
        recorded inputs only when it drops an entry, so a list that a clone or
        branch shares stays shared; the code that builds a baseline branch
        gives it a list of its own. Between reforms, ``Population.get_holder``
        keeps compatible holders on the current definitions.
        """
        if self.read_only:
            # Binding can drop holders, and with them what a read-only
            # simulation holds (see ``make_read_only``). Its branches are
            # bound as usual.
            for branch in self.branches.values():
                branch._bind_to_tax_benefit_system()
            return
        system = self.tax_benefit_system
        if system is None:
            # A reform simulation of a class with no default system instance
            # gets a baseline without a system; there is nothing to bind to.
            return
        entities = {
            entity.key: entity
            for entity in [system.person_entity, *system.group_entities]
        }
        variables = system.variables
        dropped = set()
        for population in self.populations.values():
            population.entity = entities[population.entity.key]
            for name, holder in list(population._holders.items()):
                variable = variables.get(name)
                if (
                    variable is None
                    or variable.entity.key != population.entity.key
                    or (variable.definition_period == ETERNITY)
                    != holder._memory_storage.is_eternal
                ):
                    del population._holders[name]
                    dropped.add(name)
                else:
                    holder.variable = variable

        def kept(name):
            # A reform may supply a new entity's input before we drop the old holder.
            return name in variables and (
                name not in dropped
                or name in self.populations[variables[name].entity.key]._holders
            )

        # Replace a record only when it loses a name, and never edit it in
        # place: a clone or branch may share its parent's, and callers may
        # hold it.
        user_input_keys = getattr(self, "_user_input_keys", None)
        if user_input_keys is not None and not all(
            kept(key[0]) for key in user_input_keys
        ):
            self._user_input_keys = {key for key in user_input_keys if kept(key[0])}
        input_variables = getattr(self, "input_variables", None)
        if input_variables is not None and not all(
            kept(name) for name in input_variables
        ):
            self.input_variables = [name for name in input_variables if kept(name)]
        for branch in self.branches.values():
            branch._bind_to_tax_benefit_system()

    def create_shortcuts(self) -> None:
        for _key, population in self.populations.items():
            # create shortcut simulation.person and simulation.household (for instance)
            setattr(self, population.entity.key, population)

    @property
    def data_storage_dir(self) -> str:
        """Folder in which this simulation stores values on disk when memory is
        short (see ``MemoryConfig``).

        Set ``_data_storage_dir`` to choose the folder: it is created on first
        use if it does not exist. Nothing removes it,
        unless it is in a temporary folder a simulation made, which this
        simulation then keeps alive, and which removes it with everything else
        in it once nothing keeps it. Otherwise this is a new temporary folder,
        removed once this simulation, every disk storage in the folder (those
        its clones and branches copied included), every simulation given a
        folder in it and every temporary folder made in it are
        garbage-collected in this process, or at interpreter exit, except the
        subfolders of disk storages that preserve theirs. In a process forked
        from the one the folder is for, this is a new folder for that process,
        made inside that one. See the ``storage_directory`` module for what
        this guarantees.
        """
        pid = os.getpid()
        if self._data_storage_dir is not None and self._storage_dir_pid not in (
            None,
            pid,
        ):
            # Forked from the process the folder is for. Disk storages each
            # process made for a variable in one folder would write the same
            # files, and each would remove the other's when collected, so
            # this process stores new values in a folder of its own. It goes
            # inside the folder it inherited, so if the other process made
            # that one, it removes this one with it, however this process
            # ends. The disk storages this process has copies of still read
            # the other's files (see ``OnDiskStorage._path_to_write``).
            inherited = self._data_storage_dir
            self._data_storage_dir = None
            self._storage_directory = None
            if os.path.isdir(inherited):
                self._storage_dir_parent = inherited
        if self._data_storage_dir is None:
            if self._storage_dir_parent is not None:
                os.makedirs(self._storage_dir_parent, exist_ok=True)
            self._storage_directory = TemporaryStorageDirectory(
                self._storage_dir_parent
            )
            self._data_storage_dir = self._storage_directory.path
        elif not self._made_data_storage_dir():
            os.makedirs(self._data_storage_dir, exist_ok=True)
        self._storage_dir_pid = pid
        return self._data_storage_dir

    def _made_data_storage_dir(self) -> bool:
        """Whether this simulation made the folder it stores values on disk in."""
        return (
            self._storage_directory is not None
            and self._storage_directory.path == self._data_storage_dir
        )

    # ----- Calculation methods ----- #

    def calculate(
        self,
        variable_name: str,
        period: Period = None,
        map_to: str = None,
        decode_enums: bool = False,
    ) -> ArrayLike:
        """Calculate ``variable_name`` for ``period``.

        Args:
            variable_name (str): The name of the variable to calculate.
            period (Period): The period to calculate the variable for.
            map_to (str): The name of the variable to map the result to. If None, the result is returned as is.
            decode_enums (bool): If True, the result is decoded from an array of integers to an array of strings.

        Returns:
            ArrayLike: The calculated variable.

        """
        if self.read_only:
            self._refuse_if_parameters_changed()

        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        elif period is None and self.default_calculation_period is not None:
            period = periods.period(self.default_calculation_period)

        # ``getattr``: country packages' tests run this body on stand-ins
        # that do not inherit ``Simulation``'s class attributes.
        counts = getattr(self, "_calculation_counts", None)
        traced = getattr(self, "trace", False)
        # Fast path: skip tracer, random seed and all _calculate() machinery for
        # already-computed values. map_to and decode_enums are NOT cached here —
        # they are post-processing steps that vary per call site.
        if map_to is None and not decode_enums and not traced:
            _fast_key = (variable_name, period)
            _fast_cache = getattr(self, "_fast_cache", None)
            if _fast_cache is not None:
                _cached = _fast_cache.get(_fast_key)
                if counts is not None:
                    counts._count_cache(self, COMPUTED_VALUES, _cached is not None)
                if _cached is not None:
                    if _open_dependency_recordings:
                        # Served without calculating: still a use of this
                        # simulation by the formula running, if it records.
                        _note_unrecorded_simulation(self)
                    self._share_store_history_with_caller()
                    frames = _calculation_frames.get()
                    if not frames:
                        _hand_to_waiting_ancestors(self, None, ())
                    elif frames[-1].simulation is not self:
                        frame = frames[-1]
                        live_epoch = self._input_epoch
                        cached_track = _fast_cached_read_still_valid(frame, self)
                        if cached_track is not None:
                            next_epoch = (
                                live_epoch
                                if type(live_epoch) is int
                                else _as_int_counter(live_epoch, cached_track.epoch)
                            )
                            cached_track.epoch = max(cached_track.epoch, next_epoch)
                            return _cached
                        self_dict = _plain_sim_dict(self)
                        raw_track = (
                            dict.get(self_dict, _TRACK_ATTR)
                            if self_dict is not None
                            else None
                        )
                        sim_track = (
                            raw_track
                            if type(raw_track) is _SimulationTrack
                            and raw_track.sim_ref() is self
                            else _track_for(self)
                        )
                        sim_track.epoch = max(
                            sim_track.epoch,
                            _as_int_counter(live_epoch, sim_track.epoch),
                        )
                        frame.reads.setdefault(sim_track, live_epoch)
                        if not _fast_record_plain_cached_read(
                            frame, self, sim_track, self_dict
                        ):
                            regs = _branch_registrations(self)
                            frame.registrations.update(regs)
                            _retain_frame_registrations(frame, regs)
                            if _is_exotic_branch(self, frame_sim=frame.simulation):
                                _retain_branch(
                                    frame,
                                    self,
                                    export=True,
                                    known_parent=_safe_parent_of(self),
                                )
                    return _cached

        # A recorded simulation is always traced (see ``record_dependencies``).
        recorder = getattr(self, "_dependency_recorder", None) if traced else None
        if _open_dependency_recordings:
            _note_unrecorded_simulation(self)

        self.tracer.record_calculation_start(variable_name, period, self.branch_name)

        # No per-variable RNG seeding: formulas may not use randomness at all
        # (enforced statically at variable registration by
        # check_formula_determinism), so there is nothing to make reproducible
        # here.

        # Formulas running in this simulation may hold values they read in
        # local variables; a drop meanwhile must not forget what they came
        # from (see ``_drop_computed``).
        # Only the outermost calculation in this simulation runs again after
        # an input change here: running it again runs the inner ones too.
        outermost = not self._calculations_in_flight
        self._calculations_in_flight += 1
        frame = _frame_for(self, outermost)
        if frame is not None:
            frame.__enter__()
        counted = None
        recording = None
        try:
            if recorder is not None:
                recording = recorder._open(self, variable_name, period)
            if counts is not None:
                counted = counts._start_calculation(self)
            result = self._calculate(variable_name, period)
            previous_transition = None
            for _ in range(_RERUNS_AFTER_INPUT_CHANGE if outermost else 0):
                if not frame.is_stale():
                    break
                transition = frame.transition_signature(result)
                if transition is not None and transition == previous_transition:
                    frame.settle_reads()
                    if (variable_name, period) in frame.uncached_fallbacks:
                        break
                    # This run repeated the complete input transition and its
                    # result. Preserve holder input/blacklist rules and the
                    # existing fast-cache guard when keeping the fixed point.
                    keep_state = self._calculation_start()
                    holder = self.get_holder(variable_name)
                    result = self._cache_result(holder, result, period, keep_state)
                    if self._may_keep(keep_state):
                        if hasattr(self, "_fast_cache"):
                            self._fast_cache[(variable_name, period)] = result
                        if (
                            not _converts_period(holder.variable, period)
                            and self.check_macro_cache(variable_name, str(period))
                            and self._may_write_macro(variable_name)
                        ):
                            macro = SimulationMacroCache(self.tax_benefit_system)
                            macro.set_cache_path(
                                self.dataset.file_path.parent,
                                self.dataset.name,
                                variable_name,
                                str(period),
                                self.branch_name,
                            )
                            macro.set_cache_value(macro.get_cache_path(), result)
                    break
                previous_transition = transition
                # An input set while it ran (by a formula, say), here or in a
                # simulation it read from, dropped values, so the result was
                # not kept (``_cache_result``). Calculate it again from the new
                # inputs, until a run changes none, and keep that result, as a
                # simulation given those inputs first would.
                frame.restart()
                result = self._calculate(variable_name, period)
            # Satisfies ``requires_computation_after`` from now on, even if a
            # branch input later drops the values.
            requested = self._requested_variables
            if requested is None:
                requested = self._get_requested_variables()
            requested.add(variable_name)
            if isinstance(result, EnumArray) and decode_enums:
                result = result.decode_to_str()
            self.tracer.record_calculation_result(result)
            if map_to is not None:
                source_entity = self.tax_benefit_system.get_variable(
                    variable_name
                ).entity.key
                result = self.map_result(result, source_entity, map_to)
            return result
        finally:
            try:
                # Also when the calculation fails: whether it fails can depend
                # on what it read, and a calling formula may catch the error.
                self._share_store_history_with_caller()
            finally:
                try:
                    self._calculations_in_flight -= 1
                    if frame is not None:
                        frame.__exit__(None, None, None)
                    if recording is not None:
                        recorder._close(recording)
                    self.tracer.record_calculation_end()
                    self.purge_cache_of_invalid_values()
                finally:
                    # Last, so an error here skips none of the cleanup above.
                    if counted is not None:
                        counts._end_calculation(counted, variable_name, period)

    def map_result(
        self,
        values: ArrayLike,
        source_entity: str,
        target_entity: str,
        how: str = None,
    ):
        """Maps values from one entity to another.

        Args:
            arr (np.array): The values in their original position.
            source_entity (str): The source entity key.
            target_entity (str): The target entity key.
            how (str, optional): A function to use when mapping. Defaults to None.

        Raises:
            ValueError: If an invalid (dis)aggregation function is passed.

        Returns:
            np.array: The mapped values.

        """
        entity_pop = self.populations[source_entity]
        target_pop = self.populations[target_entity]
        if (
            source_entity == "person"
            and target_entity in self.tax_benefit_system.group_entity_keys
        ):
            if how and how not in (
                "sum",
                "any",
                "min",
                "max",
                "all",
                "value_from_first_person",
            ):
                raise ValueError("Not a valid function.")
            return target_pop.__getattribute__(how or "sum")(values)
        if (
            source_entity in self.tax_benefit_system.group_entity_keys
            and target_entity == "person"
        ):
            if not how:
                return entity_pop.project(values)
            if how == "mean":
                return entity_pop.project(values / entity_pop.nb_persons())
        elif source_entity == target_entity:
            return values
        else:
            return self.map_result(
                self.map_result(
                    values,
                    source_entity,
                    self.tax_benefit_system.person_entity.key,
                    how="mean",
                ),
                "person",
                target_entity,
                how="sum",
            )

    def calculate_dataframe(
        self,
        variable_names: list[str],
        period: Period = None,
        map_to: str = None,
    ) -> pd.DataFrame:
        """Calculate ``variable_names`` for ``period``.

        Args:
            variable_names (List[str]): A list of variable names to calculate.
            period (Period): The period to calculate for.

        Returns:
            pd.DataFrame: A dataframe containing the calculated variables.

        """
        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        elif period is None and self.default_calculation_period is not None:
            period = periods.period(self.default_calculation_period)

        # Check each variable exists
        for variable_name in variable_names:
            if variable_name not in self.tax_benefit_system.variables:
                raise ValueError(f"Variable {variable_name} does not exist.")
        df = pd.DataFrame()
        entities = [
            self.tax_benefit_system.get_variable(variable_name).entity.key
            for variable_name in variable_names
        ]
        # Check that all variables are from the same entity. If not, map values to the entity of the first variable.
        entity = map_to or entities[0]
        if not all(entity == e for e in entities):
            map_to = entity
        for variable_name in variable_names:
            df[variable_name] = self.calculate(variable_name, period, map_to)
        return df

    def _calculate(self, variable_name: str, period: Period = None) -> ArrayLike:
        """Calculate the variable ``variable_name`` for the period ``period``, using the variable formula if it exists.

        Args:
            variable_name (str): The name of the variable to calculate.
            period (Period): The period to calculate the variable for.

        Returns:
            ArrayLike: The calculated variable.

        """
        # A wrapper would add a Python frame to every calculation.
        recorder = getattr(self, "_dependency_recorder", None)
        recording_frame = (
            recorder._open(
                self, variable_name, period, own_key=True, abolition_switch=True
            )
            if recorder is not None
            else None
        )
        try:
            if variable_name not in self.tax_benefit_system.variables:
                raise ValueError(f"Variable {variable_name} does not exist.")
            counts = getattr(self, "_calculation_counts", None)  # see ``calculate``
            input_state = self._calculation_start()
            frames = _calculation_frames.get()
            self._set_fallback_cache_status(variable_name, period, uncached=False)
            # Lets a custom ``set_input`` handler tell whether it calculated.
            self._calculations_started = self._calculations_started + 1
            population = self.get_variable_population(variable_name)
            holder = population.get_holder(variable_name)
            variable = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            )

            if variable.is_neutralized:
                return holder.default_array()

            # An exact input belongs to the requested period. A derived sum or
            # share already reflects the switches of its source periods.
            converting = _converts_period(variable, period)
            if not converting and _is_abolished(
                self.tax_benefit_system, variable_name, period
            ):
                return holder.default_array()

            cached_array = holder.get_array(period, self.branch_name)
            if counts is not None:
                counts._count_cache(self, STORED_VALUES, cached_array is not None)
            if cached_array is not None:
                if (
                    converting
                    and not holder.is_derived(period, self.branch_name)
                    and _is_abolished(self.tax_benefit_system, variable_name, period)
                ):
                    return holder.default_array()
                return cached_array

            if frames and frames[-1].simulation is self:
                cached_array = frames[-1].recall(variable_name, period)
                if counts is not None:
                    counts._count_cache(self, RETRY_RESULTS, cached_array is not None)
                if cached_array is not None:
                    return cached_array

            # Only source calculations check prerequisites and use the macro
            # cache. Its key omits the history of the automatic abolition switch.
            if converting:
                if variable.quantity_type == QuantityType.STOCK:
                    source = (
                        period.get_subperiods(MONTH)[-1]
                        if period.unit == YEAR
                        else period.this_year
                    )
                    values = self._calculate(variable_name, source)
                    self._set_fallback_cache_status(
                        variable_name,
                        period,
                        uncached=self._fallback_is_uncached(variable_name, source),
                    )
                elif period.unit == YEAR:
                    values = self.calculate_add(variable_name, period)
                else:
                    values = self.calculate_divide(variable_name, period)

                # A source formula can supply the requested period itself.
                stored_input = self._input_set_meanwhile(holder, period, input_state[2])
                if stored_input is not None:
                    self._set_fallback_cache_status(
                        variable_name, period, uncached=False
                    )
                    return stored_input
                return values

            # Check if cache can be used, if available, check if path exists
            is_cache_available = self.check_macro_cache(variable_name, str(period))
            if is_cache_available:
                smc = SimulationMacroCache(self.tax_benefit_system)
                smc.set_cache_path(
                    self.dataset.file_path.parent,
                    self.dataset.name,
                    variable_name,
                    str(period),
                    self.branch_name,
                )
                cache_path = smc.get_cache_path()
                if cache_path.exists():
                    if (
                        not self.macro_cache_read
                        or self.tax_benefit_system.data_modified
                    ):
                        value = None
                    else:
                        value = smc.get_cache_value(cache_path)

                    if value is not None:
                        # Served without being stored: record it, so values
                        # calculated from it count as later (see ``set_input``).
                        # What it was calculated from was never calculated here,
                        # so values from here on may depend on any input.
                        sequence_number = next_sequence_number()
                        holder._record_store(period, sequence_number)
                        self._get_store_history().record_unknown_sources(
                            sequence_number
                        )
                        if self.read_only:
                            # As a value read back from disk storage is.
                            make_non_writable(value)
                        return value

            if variable.requires_computation_after is not None:
                variables_in_stack = [node.get("name") for node in self.tracer.stack]
                variable_in_stack = (
                    variable.requires_computation_after in variables_in_stack
                )
                required_holder = self.get_holder(variable.requires_computation_after)
                if _open_dependency_recordings:
                    from policyengine_core.tracers.dependency_recorder import (
                        order_only_check,
                    )

                    # Decides only whether to raise, not the value calculated.
                    with order_only_check():
                        required_is_known_periods = required_holder.get_known_periods()
                else:
                    required_is_known_periods = required_holder.get_known_periods()
                # A branch input may have dropped the prerequisite's values; it
                # was still requested.
                required_was_requested = (
                    variable.requires_computation_after
                    in self._get_requested_variables()
                )
                if (
                    (not variable_in_stack)
                    and (not len(required_is_known_periods) > 0)
                    and not required_was_requested
                ):
                    raise ValueError(
                        f"Variable {variable_name} requires {variable.requires_computation_after} to be requested first. That variable is known in: {required_is_known_periods}. The full stack is: {variables_in_stack}. {variable_in_stack, len(required_is_known_periods) > 0}"
                    )

            self._check_period_consistency(period, variable)

            if variable.defined_for is not None:
                # Registration rejects a non-numeric defined_for variable (see
                # ``TaxBenefitSystem._check_defined_for``). This catches one set,
                # or a variable replaced, afterwards. It reads the variable's
                # type, not the values: mapped to a group entity, an Enum's
                # indices are summed into numbers, and str or date values fail
                # inside the mapping.
                defined_for_variable = self.tax_benefit_system.get_variable(
                    variable.defined_for
                )
                if defined_for_variable is not None:
                    variable.check_defined_for_variable(defined_for_variable)
                mask = (
                    self.calculate(
                        variable.defined_for, period, map_to=variable.entity.key
                    )
                    > 0
                )
                if np.all(~mask):
                    array = holder.default_array()
                    array = self._cast_formula_result(array, variable)
                    return self._cache_result(holder, array, period, input_state)

            array = None

            # First, try to run a formula
            try:
                self._check_for_cycle(variable.name, period)
                token = _formula_simulation.set(self)
                formula_run = None
                try:
                    if counts is not None:
                        formula_run = counts._start_formula(self, variable, period)
                    array = self._run_formula(variable, population, period)
                finally:
                    try:
                        _formula_simulation.reset(token)
                    finally:
                        if formula_run is not None:
                            counts._end_formula(formula_run, variable_name, period)

                # If no result, carry/uprate an input or use the default value.
                if array is None:
                    cross_period_fallback = variable.uprating is not None or (
                        self.tax_benefit_system.auto_carry_over_input_variables
                        and variable.calculate_output is None
                    )
                    if cross_period_fallback:
                        # The value is uprated or carried over from another
                        # period, or defaults for lack of one: an input set later
                        # for another period of the variable can change it.
                        self._get_store_history().record_derived(
                            variable_name, next_sequence_number()
                        )
                    # Check if the variable has a previously defined value.
                    # Only periods this branch can read count: a value stored
                    # only under a branch this one cannot read must not change
                    # what it calculates or caches (below, a later stored period
                    # leaves the default uncached).
                    known_periods = holder.get_known_periods(self.branch_name)
                    earlier_known_periods = [
                        known_period
                        for known_period in known_periods
                        if known_period.unit == variable.definition_period
                        and known_period.start < period.start
                    ]
                    # Uprate only from an input this branch reads (see
                    # ``Holder.get_input_periods``). Every value this simulation
                    # calculated is marked derived when cached, and uprating from
                    # one would make the result depend on which periods were
                    # calculated first: an integer truncated, or a float32
                    # rounded, at an intermediate period would compound, and a
                    # value masked by ``defined_for``, a default, or a value
                    # carried from another unit, cached there, would replace the
                    # input. A period stored only under a branch this one cannot
                    # read would read back as ``None``.
                    earlier_input_periods = []
                    if variable.uprating is not None:
                        input_periods = set(holder.get_input_periods(self.branch_name))
                        earlier_input_periods = [
                            known_period
                            for known_period in earlier_known_periods
                            if known_period in input_periods
                        ]
                    if earlier_input_periods:
                        # Registration rejects these; an ``uprating`` assigned
                        # past the setter gets the same message here.
                        variable.check_uprating_value_type()
                        # Take the latest period from the filtered list itself.
                        # Indexing ``known_periods`` with a position in the
                        # filtered list picked the wrong period whenever a later
                        # one was stored first. Two inputs can start on the same
                        # day: a yearly variable stores a ``year:2012:2`` input as
                        # given, beside one for ``2012``. Break that tie as
                        # auto-carry-over does (the one that ends last), so the
                        # source never depends on which was stored first. The
                        # factor below runs from the source's start either way.
                        latest_known_period = max(
                            earlier_input_periods,
                            key=lambda p: _latest_input_key(
                                p, variable.definition_period
                            ),
                        )
                        try:
                            uprating_parameter = get_parameter(
                                self.tax_benefit_system.parameters,
                                variable.uprating,
                            )
                        except:
                            raise ValueError(
                                f"Could not find uprating parameter {variable.uprating} when trying to uprate {variable_name}."
                            )
                        value_in_last_period = _uprating_index_value(
                            uprating_parameter, latest_known_period.start
                        )
                        value_in_this_period = _uprating_index_value(
                            uprating_parameter, period.start
                        )
                        if self.trace:
                            self._record_parameter_read(
                                uprating_parameter.name,
                                latest_known_period.start,
                                value_in_last_period,
                            )
                            self._record_parameter_read(
                                uprating_parameter.name,
                                period.start,
                                value_in_this_period,
                            )
                        if (
                            value_in_last_period is None
                            or value_in_this_period is None
                            or value_in_last_period == 0
                        ):
                            uprating_factor = 1
                        else:
                            uprating_factor = (
                                value_in_this_period / value_in_last_period
                            )

                        array = (
                            holder.get_array(latest_known_period, self.branch_name)
                            * uprating_factor
                        )
                    elif (
                        self.tax_benefit_system.auto_carry_over_input_variables
                        and variable.calculate_output is None
                        and len(known_periods) > 0
                    ):
                        # Carry over the latest input: of the stored periods that
                        # start no later than ``period``, the one that starts last
                        # (on a tie, the one that ends last, then the larger unit;
                        # see ``_latest_input_key``), preferring periods at the
                        # variable's own definition-period unit and using another
                        # unit only when there is none, as for an input to a
                        # variable with no ``set_input`` helper.
                        #
                        # Only inputs carry. Every value this simulation
                        # calculated is marked derived when cached (formula
                        # results, carried, uprated and default values, a twelfth
                        # cached by ``calculate_divide``, a sum cached by
                        # ``calculate_add``), and carrying one would make the
                        # result depend on what was calculated first: a later
                        # period's carried value would hide an earlier input, and
                        # a value already masked by ``defined_for``, or given by a
                        # formula that has since ended, would carry forward.
                        # A later input does not carry backwards.
                        last_known_period = max(
                            (
                                input_period
                                for input_period in holder.get_input_periods(
                                    self.branch_name
                                )
                                if input_period.start <= period.start
                            ),
                            key=lambda p: _latest_input_key(
                                p, variable.definition_period
                            ),
                            default=None,
                        )
                        if last_known_period is not None:
                            # Pass branch_name through so auto-carry-over respects
                            # the active branch instead of reaching for the
                            # "default" branch's cache (bug H2).
                            array = holder.get_array(
                                last_known_period, self.branch_name
                            )
                        elif any(
                            known_period.start > period.start
                            for known_period in known_periods
                        ):
                            # No input to carry, but a later period is stored: as
                            # before, return the default without caching it. A
                            # cached default would change what a formula testing
                            # whether a value is stored sees. (The uprating path
                            # above skips derived periods, so it would not uprate
                            # from one.)
                            return self._uncached_fallback(holder, period, input_state)
                    if array is None:
                        if (
                            cross_period_fallback
                            and getattr(self, "parent_branch", None) is None
                        ):
                            # Root inputs do not invalidate dependent values.
                            # Leave this fallback out of every cache so a later
                            # input for an earlier period takes effect. An input
                            # set by the formula for this period still wins.
                            return self._uncached_fallback(holder, period, input_state)
                        array = holder.default_array()

                if variable.defined_for is not None:
                    array = np.where(mask, array, variable.default_value)
                    if variable.value_type == Enum:
                        array = np.array(
                            [
                                item.index if isinstance(item, Enum) else item
                                for item in array
                            ]
                        )
                        array = EnumArray(array, variable.possible_values)

                array = self._cast_formula_result(array, variable)
                array = self._cache_result(holder, array, period, input_state)

            except SpiralError:
                Simulation._macro_writes_stopped = True
                array = holder.default_array()
                # Not stored, but what reads it is (see ``set_input``).
                holder._record_store(period, next_sequence_number())
            except RecursionError:
                if isinstance(self.tracer, FullTracer):
                    self.tracer.print_computation_log()
                stack = self.tracer.stack
                stack_formatted = "\n".join(
                    [
                        f"  - {node.get('name')} {node.get('period')}, {node.get('branch_name')}"
                        for node in stack
                    ]
                )
                raise Exception(
                    f"RecursionError while calculating {variable_name} for period {period}. The full computation stack is:\n{stack_formatted}"
                )

            # Neither cache keeps a result an input change may have made obsolete
            # (see ``_cache_result``).
            unchanged = self._may_keep(input_state)
            if (
                is_cache_available
                and unchanged
                and self._may_write_macro(variable_name)
            ):
                smc.set_cache_value(cache_path, array)

            if hasattr(self, "_fast_cache") and unchanged:
                if self.read_only:
                    # The default a spiral returns is kept here, not stored.
                    make_non_writable(array)
                self._fast_cache[(variable_name, period)] = array

            return array
        finally:
            if recording_frame is not None and recorder is not None:
                recorder._close(recording_frame)

    def _may_keep(self, input_state: tuple[int, int, int]) -> bool:
        """Whether a result calculated since ``input_state`` may be kept (see ``_cache_result``)."""
        if input_state[0] != self._input_epoch or input_state[1] != self._inputs_set:
            return False
        frames = _calculation_frames.get()
        return not frames or frames[-1].may_keep()

    def _calculation_start(self) -> tuple[int, int, int]:
        """When a calculation begins: how many drops ran here (``_input_epoch``)
        and inputs were set here (``_inputs_set``), and a sequence number.
        """
        return self._input_epoch, self._inputs_set, next_sequence_number()

    def _uncached_fallback(
        self, holder: Holder, period: Period, input_state: tuple[int, int, int]
    ) -> ArrayLike:
        """Return a default that must stay uncached even after convergence."""
        stored_input = self._input_set_meanwhile(holder, period, input_state[2])
        if stored_input is not None:
            return stored_input
        self._set_fallback_cache_status(holder.variable.name, period, uncached=True)
        return holder.default_array()

    def _set_fallback_cache_status(
        self, variable_name: str, period: Period, *, uncached: bool
    ) -> None:
        # A conversion helper or a stale caller can have its own frame. Keep
        # the returned value's eligibility visible after a nested frame exits,
        # including when a retry replaces a fallback with a real result.
        key = (variable_name, period)
        for frame in _calculation_frames.get():
            if frame.simulation is self:
                if uncached:
                    frame.uncached_fallbacks.add(key)
                else:
                    frame.uncached_fallbacks.discard(key)

    def _fallback_is_uncached(self, variable_name: str, period: Period) -> bool:
        key = (variable_name, period)
        return any(
            frame.simulation is self and key in frame.uncached_fallbacks
            for frame in _calculation_frames.get()
        )

    def _input_set_meanwhile(
        self, holder: Holder, period: Period, started_at: int
    ) -> ArrayLike | None:
        """Return an input supplied during this calculation or an earlier conversion.

        ADD and DIVIDE ignore pre-existing inputs, but a source formula
        can supply the requested period itself. Remember that store so it
        still wins when the source is cached, until another input replaces it.
        """
        stored_on = holder._branch_storing(period, self.branch_name)
        if stored_on is None or not holder._is_input(period, stored_on):
            return None
        stored_at = holder._stored_sequence_number(period, stored_on) or 0
        converting = _converts_period(holder.variable, period)
        if converting:
            if not holder._conversion_input_wins(
                period, stored_on, supplied=stored_at > started_at
            ):
                return None
        elif stored_at <= started_at:
            return None
        # Record the winning input even when abolition replaces it with the default.
        stored_input = holder.get_array(period, self.branch_name)
        if converting and _is_abolished(
            self.tax_benefit_system, holder.variable.name, period
        ):
            return holder.default_array()
        return stored_input

    def _cache_result(
        self,
        holder: Holder,
        array: ArrayLike,
        period: Period,
        input_state: tuple[int, int, int],
    ) -> ArrayLike:
        """Cache a calculated value, and return the value to use for it.

        ``input_state`` is :meth:`_calculation_start` when the calculation began.
        If an input for the same period was set meanwhile (by the formula
        itself, say), that input is the value, as it would be had it been set
        first. A calculation that was running when an input set on this
        simulation dropped values may have read the replaced value, so its
        result is returned but not kept (see ``_drop_computed``).

        In a read-only simulation the value returned is non-writable, as what
        is stored is: the caller, and the fast cache, may hold this array
        rather than the stored one (storing can convert it).
        """
        if self.read_only:
            make_non_writable(array)
        epoch, inputs_set, started_at = input_state
        if inputs_set != self._inputs_set:
            stored_input = self._input_set_meanwhile(holder, period, started_at)
            if stored_input is not None:
                return stored_input
        frames = _calculation_frames.get()
        may_keep = not frames or frames[-1].may_keep()
        if epoch == self._input_epoch and may_keep:
            holder.put_in_cache(array, period, self.branch_name, derived=True)
        else:
            # Not kept, but whatever reads it is stored after it all the same.
            holder._record_store(period, next_sequence_number())
            if (
                frames
                and frames[-1].simulation is self
                and epoch == self._input_epoch
                and inputs_set == self._inputs_set
            ):
                frames[-1].remember(holder.variable.name, period, array)
        return array

    def _may_write_macro(self, name: str) -> bool:
        # Any pending invalidation blocks the variable: one period can be
        # written several ways, so comparing periods would miss some.
        return not Simulation._macro_writes_stopped and not any(
            var == name for var, _ in getattr(self, "invalidated_caches", None) or ()
        )

    def purge_cache_of_invalid_values(self) -> None:
        # Wait for the outermost calculate() to finish before purging the cache.
        if self.tracer.stack:
            return
        _fast_cache = getattr(self, "_fast_cache", None)
        invalidated_caches = getattr(self, "invalidated_caches", None)
        if invalidated_caches is None:
            return
        for _name, _period in invalidated_caches:
            holder = self.get_holder(_name)
            # Core holders purge the default cache and any visible input that
            # won the conversion, even in read-only simulations. Other holders
            # may only provide delete_arrays.
            purge = getattr(holder, "_purge_invalidated", None)
            if purge is None:
                purge = holder.delete_arrays
            purge(_period)
            if _fast_cache is not None:
                _fast_cache.pop((_name, _period), None)
        self.invalidated_caches = set()

    def calculate_add(
        self,
        variable_name: str,
        period: Period = None,
        decode_enums: bool = False,
    ) -> ArrayLike:
        recorder = getattr(self, "_dependency_recorder", None)
        recording_frame = (
            recorder._open(
                self, variable_name, period, own_key=False, abolition_switch=False
            )
            if recorder is not None
            else None
        )
        try:
            variable = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            )

            if period is not None and not isinstance(period, Period):
                period = periods.period(period)

            # Check that the requested period matches definition_period
            if periods.unit_weight(variable.definition_period) > periods.unit_weight(
                period.unit
            ):
                raise ValueError(
                    f"Unable to compute variable '{variable.name}' for period {period}: '{variable.name}' can only be computed for {variable.definition_period}-long periods. You can use the DIVIDE option to get an estimate of {variable.name} by dividing the yearly value by 12, or change the requested period to 'period.this_year'."
                )

            if variable.definition_period not in [
                periods.DAY,
                periods.MONTH,
                periods.YEAR,
            ]:
                raise ValueError(
                    f"Unable to sum constant variable '{variable.name}' over period {period}: only variables defined daily, monthly, or yearly can be summed over time."
                )

            sub_periods = list(period.get_subperiods(variable.definition_period))

            def total() -> ArrayLike:
                running: np.ndarray | int = 0
                widen = variable.dtype == np.float32
                uncached = False
                for sub_period in sub_periods:
                    term = self.calculate(variable_name, sub_period)
                    widen &= (
                        type(term) is np.ndarray or isinstance(term, np.ma.MaskedArray)
                    ) and term.dtype == np.float32
                    # Promote float32 from the first addition without changing
                    # the input array or losing a mask on a later term.
                    start = (
                        np.float64(0) if widen and isinstance(running, int) else running
                    )
                    running = start + np.asanyarray(term)
                    # Preserve each returned term's status: a later term can
                    # recalculate an earlier period without changing this sum.
                    uncached |= self._fallback_is_uncached(variable_name, sub_period)
                self._set_fallback_cache_status(
                    variable_name, period, uncached=uncached
                )
                return (
                    running.astype(variable.dtype)
                    if widen and isinstance(running, np.ndarray)
                    else running
                )

            # As in ``calculate``: only an outermost sum runs again, and while it
            # sums it is in flight, so its terms do not run again on their own
            # (and a drop meanwhile keeps the records of what they read).
            outermost = not self._calculations_in_flight
            self._calculations_in_flight += 1
            frame = _frame_for(self, outermost)
            try:
                with frame if frame is not None else nullcontext():
                    input_state = self._calculation_start()
                    started_at = input_state[2]
                    result = total()
                    previous_transition = None
                    for _ in range(_RERUNS_AFTER_INPUT_CHANGE if outermost else 0):
                        if not frame.is_stale():
                            break
                        transition = frame.transition_signature(result)
                        if transition is not None and transition == previous_transition:
                            frame.settle_reads()
                            break
                        previous_transition = transition
                        # An input changed while summing: earlier terms may be
                        # obsolete (see ``calculate``). Sum again.
                        frame.restart()
                        input_state = self._calculation_start()
                        result = total()
                    return self._cache_option_result(
                        variable, period, result, input_state, started_at=started_at
                    )
            finally:
                self._calculations_in_flight -= 1
        finally:
            if recording_frame is not None and recorder is not None:
                recorder._close(recording_frame)

    def calculate_divide(
        self,
        variable_name: str,
        period: Period = None,
        decode_enums: bool = False,
    ) -> ArrayLike:
        recorder = getattr(self, "_dependency_recorder", None)
        recording_frame = (
            recorder._open(
                self, variable_name, period, own_key=False, abolition_switch=False
            )
            if recorder is not None
            else None
        )
        try:
            variable = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            )

            if period is not None and not isinstance(period, Period):
                period = periods.period(period)

            # Check that the requested period matches definition_period
            if variable.definition_period != periods.YEAR:
                raise ValueError(
                    f"Unable to divide the value of '{variable_name}' over time on period {period}: only variables defined yearly can be divided over time."
                )

            if period.size != 1:
                raise ValueError(
                    "DIVIDE option can only be used for a one-year or a one-month requested period"
                )

            if period.unit == periods.MONTH:
                frame = _frame_for(self, outermost=False)
                with frame if frame is not None else nullcontext():
                    input_state = self._calculation_start()
                    computation_period = period.this_year
                    result = (
                        self.calculate(variable_name, period=computation_period) / 12.0
                    )
                    self._set_fallback_cache_status(
                        variable_name,
                        period,
                        uncached=self._fallback_is_uncached(
                            variable_name, computation_period
                        ),
                    )
                    return self._cache_option_result(
                        variable, period, result, input_state
                    )
            elif period.unit == periods.YEAR:
                return self.calculate(variable_name, period)

            raise ValueError(
                f"Unable to divide the value of '{variable_name}' to match period {period}."
            )
        finally:
            if recording_frame is not None and recorder is not None:
                recorder._close(recording_frame)

    def _cache_option_result(
        self,
        variable: Variable,
        period: Period,
        result: ArrayLike,
        input_state: tuple[int, int, int],
        *,
        started_at: int | None = None,
    ) -> ArrayLike:
        """Cache an ADD or DIVIDE result at ``period`` if a plain read would return it.

        A value cached at ``period`` is what every later ``calculate`` of the
        variable at ``period`` returns. ``_calculate`` computes a FLOW
        variable over a period of another unit with these same options (a
        monthly variable over a year with ``calculate_add``, a yearly one over
        a month with ``calculate_divide``), so their result is the plain value
        there and is cached. Anywhere else it is not:

        - A STOCK variable's plain value over a year is its last month's, and
          over a month the year's, not the sum or the twelfth.
        - Over several periods of the variable's own unit, a plain read
          raises instead.
        - A day variable's plain read over a month or a year does not sum.
        - Over a single period of its own unit, the sum is the value
          ``calculate`` has already stored.

        Caching there would make a later plain read depend on whether the
        option ran first. Nor is an option result cached when storing it would
        change it (the twelfth of an integer or a count of true months is
        stored as the variable's own type, so a later read would return the
        truncated value where the first returned the exact one).

        The result is cached as derived, so auto-carry-over and uprating
        never take it for an input, and ``put_in_cache`` keeps an input a
        plain read finds at ``period`` (in this branch, an ancestor or
        ``default``) instead of storing it. It does replace a value
        calculated there before, which may predate a change to the inputs.
        Whether the value read is an input comes from the storage's mark for
        the first visible value, which every write sets. The simulation's
        supplied-input record follows inputs across storage tiers for replay
        and export; it can name a disk input hidden by a derived memory value,
        and raw holder inputs need not be registered there. Accepted cache
        writes never register the aggregate as a supplied input.

        ``started_at`` preserves the full sum's input window across retries;
        ``input_state`` controls cache eligibility for the final attempt.
        """
        holder = self.get_holder(variable.name)
        # Resolve formula-time inputs before any cache rejection: returning
        # an uncached fallback (or a result of another dtype) must not hide
        # an input supplied for the requested period during conversion.
        stored_input = self._input_set_meanwhile(
            holder, period, input_state[2] if started_at is None else started_at
        )
        if stored_input is not None:
            self._set_fallback_cache_status(variable.name, period, uncached=False)
            return stored_input
        if variable.quantity_type == QuantityType.STOCK or self._fallback_is_uncached(
            variable.name, period
        ):
            return result
        if (
            not _converts_period(variable, period)
            or np.asarray(result).dtype != variable.dtype
        ):
            return result
        return self._cache_result(holder, result, period, input_state)

    def calculate_output(self, variable_name: str, period: Period = None) -> ArrayLike:
        """Calculate the value of a variable using the ``calculate_output`` attribute of the variable."""
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )

        if variable.calculate_output is None:
            return self.calculate(variable_name, period)

        return variable.calculate_output(self, variable_name, period)

    def _record_parameter_read(
        self, name: str, instant: Instant, value: object
    ) -> None:
        """Record a parameter core read for the variable being calculated.

        ``adds``, ``subtracts`` and uprating read the parameter tree directly,
        not through the view a formula receives. They call this only when the
        simulation is traced, so an untraced calculation neither calls it nor
        reads the parameter's name: a country package's tests can build a
        stand-in simulation that copies only some of core's methods.
        """
        if self.trace:
            self.tracer.record_parameter_access(
                name, str(instant), self.branch_name, value
            )

    def _run_formula(
        self, variable: str, population: Population, period: Period
    ) -> ArrayLike:
        """Find the ``variable`` formula for the given ``period`` if it exists, and apply it to ``population``."""
        formula = variable.get_formula(period)
        if self.trace and (formula is not None or variable.adds or variable.subtracts):
            self.tracer.record_formula_run()
        if formula is None:
            values = None
            if variable.adds is not None and len(variable.adds) > 0:
                if isinstance(variable.adds, str):
                    try:
                        adds_parameter = get_parameter(
                            self.tax_benefit_system.parameters,
                            variable.adds,
                        )
                    except:
                        raise ValueError(
                            f"In the variable '{variable.name}', the 'adds' attribute is a string '{variable.adds}' that does not match any parameter."
                        )
                    adds_list = adds_parameter(period.start)
                    if self.trace:
                        self._record_parameter_read(
                            adds_parameter.name, period.start, adds_list
                        )
                else:
                    adds_list = variable.adds
                values = 0
                for added_variable in adds_list:
                    if added_variable in self.tax_benefit_system.variables:
                        values = values + self.calculate(
                            added_variable, period, map_to=variable.entity.key
                        )
                    else:
                        try:
                            parameter = get_parameter(
                                self.tax_benefit_system.parameters,
                                added_variable,
                            )
                            added_value = parameter(period.start)
                            if self.trace:
                                self._record_parameter_read(
                                    parameter.name, period.start, added_value
                                )
                            values = values + added_value
                        except:
                            raise ValueError(
                                f"In the variable '{variable.name}', the 'adds' attribute is a list that contains a string '{added_variable}' that does not match any variable or parameter."
                            )
            if variable.subtracts is not None and len(variable.subtracts) > 0:
                if isinstance(variable.subtracts, str):
                    try:
                        subtracts_parameter = get_parameter(
                            self.tax_benefit_system.parameters,
                            variable.subtracts,
                        )
                    except:
                        raise ValueError(
                            f"In the variable '{variable.name}', the 'subtracts' attribute is a string '{variable.subtracts}' that does not match any parameter."
                        )
                    subtracts_list = subtracts_parameter(period.start)
                    if self.trace:
                        self._record_parameter_read(
                            subtracts_parameter.name,
                            period.start,
                            subtracts_list,
                        )
                else:
                    subtracts_list = variable.subtracts
                if values is None:
                    values = 0
                for subtracted_variable in subtracts_list:
                    if subtracted_variable in self.tax_benefit_system.variables:
                        values = values - self.calculate(
                            subtracted_variable,
                            period,
                            map_to=variable.entity.key,
                        )
                    else:
                        try:
                            parameter = get_parameter(
                                self.tax_benefit_system.parameters,
                                subtracted_variable,
                            )
                            subtracted_value = parameter(period.start)
                            if self.trace:
                                self._record_parameter_read(
                                    parameter.name,
                                    period.start,
                                    subtracted_value,
                                )
                            values = values - subtracted_value
                        except:
                            raise ValueError(
                                f"In the variable '{variable.name}', the 'subtracts' attribute is a list that contains a string '{subtracted_variable}' that does not match any variable or parameter."
                            )
            return values

        parameters_at = self.tax_benefit_system.parameters
        if self.trace:
            # Trace through a view of the parameter tree that belongs to this
            # call. Switching tracing on in the tree itself would leave the
            # shared tax-benefit system traced for every simulation, branch
            # and clone that uses it afterwards, with this simulation's tracer
            # and branch name cached in the tree's nodes at each instant.
            parameters_at = TracingParameterNode(
                parameters_at, self.tracer, self.branch_name
            )

        # A rules-engine formula must be a pure, deterministic function of its
        # inputs. Randomness is forbidden statically at variable registration
        # (check_formula_determinism), so no runtime guard is needed here.
        if formula.__code__.co_argcount == 2:
            array = formula(population, period)
        else:
            array = formula(population, period, parameters_at)

        return array

    def _check_period_consistency(self, period: Period, variable: Variable) -> None:
        """Check that a period matches the variable definition_period"""
        if variable.definition_period == periods.ETERNITY:
            return  # For variables which values are constant in time, all periods are accepted

        if variable.definition_period == periods.MONTH and period.unit != periods.MONTH:
            raise ValueError(
                f"Unable to compute variable '{variable.name}' for period {period}: '{variable.name}' must be computed for a whole month. You can use the ADD option to sum '{variable.name}' over the requested period, or change the requested period to 'period.first_month'."
            )

        if variable.definition_period == periods.YEAR and period.unit != periods.YEAR:
            raise ValueError(
                f"Unable to compute variable '{variable.name}' for period {period}: '{variable.name}' must be computed for a whole year. You can use the DIVIDE option to get an estimate of {variable.name} by dividing the yearly value by 12, or change the requested period to 'period.this_year'."
            )

        if period.size != 1:
            raise ValueError(
                "Unable to compute variable '{0}' for period {1}: '{0}' must be computed for a whole {2}. You can use the ADD option to sum '{0}' over the requested period.".format(
                    variable.name,
                    period,
                    (
                        "month"
                        if variable.definition_period == periods.MONTH
                        else "year"
                    ),
                )
            )

    def _cast_formula_result(self, value: Any, variable: str) -> ArrayLike:
        if variable.value_type == Enum and not isinstance(value, EnumArray):
            return variable.possible_values.encode(value)

        if not isinstance(value, np.ndarray):
            population = self.get_variable_population(variable.name)
            value = population.filled_array(value)

        if value.dtype != variable.dtype:
            return value.astype(variable.dtype)

        return value

    # ----- Handle circular dependencies in a calculation ----- #

    def _check_for_cycle(self, variable: str, period: Period) -> None:
        """Raise an exception in the case of a circular definition, where evaluating a variable for
        a given period loops around to evaluating the same variable/period pair. Also guards, as
        a heuristic, against "quasicircles", where the evaluation of a variable at a period involves
        the same variable at a different period.
        """
        # The last frame is the current calculation, so it should be ignored from cycle detection
        previous_periods = [
            frame["period"]
            for frame in self.tracer.stack[:-1]
            if frame["name"] == variable and frame["branch_name"] == self.branch_name
        ]
        if period in previous_periods:
            found_last_frame = False
            i = -2
            while not found_last_frame:
                frame = self.tracer.stack[i]
                if (
                    frame["name"] == variable
                    and frame["branch_name"] == self.branch_name
                ):
                    found_last_frame = True
                i -= 1
            raise CycleError(
                f"Circular definition detected on formula {variable}@{period}. The circle is:\n\nNormal computation tree:\n"
                + "\n".join(
                    f"  {frame['name']}@{frame['period']} (branch {frame['branch_name']})"
                    for frame in self.tracer.stack[:i]
                )
                + "\n\nCycle start:\n"
                + "\n".join(
                    f"  >> {frame['name']}@{frame['period']} (branch {frame['branch_name']})"
                    for frame in self.tracer.stack[i:]
                )
            )
        spiral = len(previous_periods) >= self.max_spiral_loops
        if spiral:
            self.invalidate_spiral_variables(variable)
            message = f"Quasicircular definition detected on formula {variable}@{period} involving {self.tracer.stack}"
            raise SpiralError(message, variable)

    def invalidate_cache_entry(self, variable: str, period: Period) -> None:
        """Delete the value of ``variable`` for ``period`` once the running
        calculation ends (see :meth:`purge_cache_of_invalid_values`).

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`). Core's own handling of a spiral, which is
        part of a calculation, still invalidates values there.
        """
        refuse_on_read_only(self, "invalidate_cache_entry")
        self._invalidate_cache_entry(variable, period)

    def _invalidate_cache_entry(self, variable: str, period: Period) -> None:
        invalidated_caches = getattr(self, "invalidated_caches", None)
        if invalidated_caches is None:
            self.invalidated_caches = {(variable, period)}
            return
        invalidated_caches.add((variable, period))

    def invalidate_spiral_variables(self, variable: str) -> None:
        # Visit the stack, from the bottom (most recent) up; we know that we'll find
        # the variable implicated in the spiral (max_spiral_loops+1) times; we keep the
        # intermediate values computed (to avoid impacting performance) but we mark them
        # for deletion from the cache once the calculation ends.
        count = 0
        for frame in reversed(self.tracer.stack):
            self._invalidate_cache_entry(frame["name"], frame["period"])
            if frame["name"] == variable:
                count += 1
                if count > self.max_spiral_loops:
                    break

    # ----- Methods to access stored values ----- #

    def get_array(self, variable_name: str, period: Period) -> ArrayLike:
        """Return the value of ``variable_name`` for ``period``, if this value is alreay in the cache (if it has been set as an input or previously calculated).

        Unlike :meth:`.calculate`, this method *does not* trigger calculations and *does not* use any formula.
        """
        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        return self.get_holder(variable_name).get_array(period, self.branch_name)

    def get_holder(self, variable_name: str) -> Holder:
        """Get the :obj:`.Holder` associated with the variable ``variable_name`` for the simulation"""
        return self.get_variable_population(variable_name).get_holder(variable_name)

    def get_memory_usage(self, variables: list[str] = None) -> dict:
        """Get data about the memory the simulation and its branches keep in use.

        Each block of memory is counted once, in the ``total_nb_bytes`` of the
        first holder whose values refer to it, in this order: this
        simulation's holders (population by population, each in the order its
        holders were made), then its fast cache, then each branch in
        ``branches``, the same way, branches of a branch after it. Each later
        holder reports the block in ``shared_nb_bytes``. So an array a branch
        shares with this simulation is counted here, and a branch's
        ``total_nb_bytes`` is the memory it adds. Memory that only the fast
        cache holds for a variable is added to that holder's
        ``total_nb_bytes`` and ``fast_cache_nb_bytes`` (see
        :meth:`Holder.get_memory_usage`). Values held only on disk are not
        counted.

        Returns ``total_nb_bytes``, the memory the values stored in this
        simulation's and its branches' holders and fast caches keep in use;
        ``by_variable``, each holder's figures; and ``by_branch``, each
        branch's own result, by branch name. The current-law copy core builds
        is the branch ``baseline``. A simulation assigned to ``baseline`` is
        counted only if it is also registered in ``branches``. A simulation
        registered under several names is reported under the first. Not
        counted: values held only on disk, the populations' own arrays (IDs,
        memberships and roles), current-law values supplied with
        :meth:`supply_current_law_values`, and the arrays a tracer keeps.

        With ``variables``, only those holders are reported, here and in
        every branch, and ``total_nb_bytes`` is the sum of theirs. Each
        holder's figures are the ones reported without ``variables``.
        """
        return self._memory_usage(_ByteCounter(), variables, set())

    def _memory_usage(
        self,
        counter: _ByteCounter,
        variables: list[str] | None,
        reported: set[int],
    ) -> dict:
        """:meth:`get_memory_usage`, counting with ``counter``. ``reported``
        holds the ``id`` of each simulation reported so far in the call.
        """
        reported.add(id(self))
        by_variable = {}
        for population in self.populations.values():
            by_variable.update(population._memory_usage(counter))
        # Fast-cache arrays of a variable with no holder here (left from
        # before the populations were replaced through
        # ``build_from_populations``, for example) are counted in the total
        # alone.
        unheld_nb_bytes = 0
        for variable_name, arrays in _fast_cache_arrays(self).items():
            usage = by_variable.get(variable_name)
            if usage is None:
                unheld_nb_bytes += counter.count_new(arrays)
            else:
                _add_fast_cache_bytes(usage, counter, arrays)
        by_branch = {}
        for branch_name, branch in self.branches.items():
            if id(branch) not in reported:
                by_branch[branch_name] = branch._memory_usage(
                    counter, variables, reported
                )
        if variables is not None:
            by_variable = {
                variable_name: usage
                for variable_name, usage in by_variable.items()
                if variable_name in variables
            }
            unheld_nb_bytes = 0
        total_nb_bytes = (
            sum(usage["total_nb_bytes"] for usage in by_variable.values())
            + sum(usage["total_nb_bytes"] for usage in by_branch.values())
            + unheld_nb_bytes
        )
        return dict(
            total_nb_bytes=total_nb_bytes,
            by_variable=by_variable,
            by_branch=by_branch,
        )

    # ----- Misc ----- #

    def delete_arrays(self, variable: str, period: Period = None) -> None:
        """Delete a variable's values visible to this simulation branch.

        The calling branch, each ancestor branch, and the default branch are
        purged from this simulation's private holder storage. Other branch
        names and the parent simulation's holder storage remain unchanged.
        Deleted inputs stop counting as inputs: a value calculated later for
        the same period is a formula result, which ``apply_reform`` discards
        and ``to_input_dataframe`` does not export.

        :param variable: the variable whose cached values should be deleted
        :param period: the period to delete, or all periods when omitted

        Example:
        >>> from policyengine_core.country_template import CountryTaxBenefitSystem
        >>> simulation = Simulation(CountryTaxBenefitSystem())
        >>> simulation.set_input('age', '2018-04', [12, 14])
        >>> simulation.set_input('age', '2018-05', [13, 14])
        >>> simulation.get_array('age', '2018-05')
        array([13, 14], dtype=int32)
        >>> simulation.delete_arrays('age', '2018-05')
        >>> simulation.get_array('age', '2018-04')
        array([12, 14], dtype=int32)
        >>> simulation.get_array('age', '2018-05') is None
        True
        >>> simulation.set_input('age', '2018-05', [13, 14])
        >>> simulation.delete_arrays('age')
        >>> simulation.get_array('age', '2018-04') is None
        True
        >>> simulation.get_array('age', '2018-05') is None
        True

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`).

        """
        refuse_on_read_only(self, "delete_arrays")
        holder = self.get_holder(variable)
        for branch_name in self._get_visible_branch_names():
            holder.delete_arrays(period, branch_name)
        _fast_cache = getattr(self, "_fast_cache", None)
        if period is None:
            if _fast_cache is not None:
                self._fast_cache = {
                    k: v for k, v in _fast_cache.items() if k[0] != variable
                }
        else:
            if not isinstance(period, Period):
                period = periods.period(period)
            if _fast_cache is not None:
                _fast_cache.pop((variable, period), None)

    def drop_computed_arrays(self) -> int:
        """Delete every value this simulation holds except inputs.

        Inputs are the values stored through ``set_input``: the dataset or
        situation the simulation was built from, inputs set on it and, for a
        branch, inputs set on the simulations it was created from before it
        was created. Values a custom ``set_input`` handler calculates are not
        inputs. Every other value is calculated again when next requested,
        and the simulation stops reading macro-cache files.

        Use this on a branch whose tax-benefit system or parameters differ
        from its parent's, whose values the branch would otherwise inherit;
        ``set_input`` on a branch drops what depends on the input by itself.
        Branches already created from this simulation keep their values.

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`).

        Returns:
            int: The number of arrays deleted.

        """
        refuse_on_read_only(self, "drop_computed_arrays")
        # Recalculate rather than read macro-cache files written before.
        self.macro_cache_read = False
        for frame in _calculation_frames.get():
            frame.untracked_changes = True
        return self._drop_computed()

    def get_known_periods(self, variable: str) -> list[Period]:
        """Get a list variable's known period, i.e. the periods where a value has been initialized and

        :param variable: the variable to be set

        Example:
        >>> from policyengine_core.country_template import CountryTaxBenefitSystem
        >>> simulation = Simulation(CountryTaxBenefitSystem())
        >>> simulation.set_input('age', '2018-04', [12, 14])
        >>> simulation.set_input('age', '2018-05', [13, 14])
        >>> simulation.get_known_periods('age')
        [Period((u'month', Instant((2018, 5, 1)), 1)), Period((u'month', Instant((2018, 4, 1)), 1))]

        """
        return self.get_holder(variable).get_known_periods()

    def set_input(self, variable_name: str, period: Period, value: ArrayLike) -> None:
        """Set a variable's value for a given period

        :param variable: the variable to be set
        :param value: the input value for the variable
        :param period: the period for which the value is setted

        Example:
        >>> from policyengine_core.country_template import CountryTaxBenefitSystem
        >>> simulation = Simulation(CountryTaxBenefitSystem())
        >>> simulation.set_input('age', '2018-04', [12, 14])
        >>> simulation.get_array('age', '2018-04')
        array([12, 14], dtype=int32)

        If a ``set_input`` property has been set for the variable, this method may accept inputs for periods not matching the ``definition_period`` of the variable. To read more about this, check the `documentation <https://openfisca.org/doc/coding-the-legislation/35_periods.html#automatically-process-variable-inputs-defined-for-periods-not-matching-the-definitionperiod>`_.

        On a branch (see :meth:`get_branch`), the input also drops what the
        branch holds that may have been calculated from the value it
        replaces, so what the branch calculates next uses the input, as a
        simulation given the input before calculating anything would. Every
        value is stored after everything it was calculated from, and each
        simulation records the first stores its values may have been
        calculated from (see :mod:`policyengine_core.data_storage.store_history`):
        its own, its parent's when it was created, and those of simulations
        its formulas calculated in. The branch drops each value it holds,
        other than an input, stored at or after the earliest recorded store of
        ``variable_name`` for a period that shares a day with ``period``, or
        the earliest recorded value of ``variable_name`` uprated or carried
        over from another period (or given the default for want of one), or
        the first value that may depend on anything (restored from a dump,
        or calculated from a macro-cache read). If there is none of these,
        nothing it holds depends on the value and nothing is dropped. That is the case when a formula creates the branch while
        still calculating the variable it overrides, unless another branch
        it created for the same comparison already returned a value
        calculated from the variable; then only what came back from there,
        and what was calculated after, is dropped.

        Once an input is set on it, the branch stops reading macro-cache
        files, which are keyed by branch name and period but not by inputs.
        Each drop counts as an input change of the branch. A calculation
        that may have read a value from before the change, running in the
        branch or in any simulation that got a value from it, is not kept;
        the outermost such calculation in each simulation runs again until it
        reads nothing changed since (at most ten times; after that its result
        is returned but not kept), and an input stored for the very period it
        calculates after it began is its result. Setting an input to the
        value the branch already reads for that period, as an input, drops
        nothing unless it replaces an input that took precedence over an
        ADD or DIVIDE result during conversion.

        What this does not track: a branch given a different tax-benefit
        system or parameters (call :meth:`drop_computed_arrays` on it);
        formulas that write into an array they read instead of returning a
        new one; formulas that test whether a value is stored
        (``get_known_periods``, ``get_array``) or read another simulation's
        storage directly, rather than calculating; a simulation other than
        the formula's own branches calculated from a thread the formula
        starts without copying its context; and branches a formula keeps
        between calls, which hold what their parent held when they were
        created. On any simulation, input helpers remove overlapping
        calculated values of the variable they write. Dependency invalidation
        runs only on branches; branches already created from the branch keep
        their values; and a value another simulation calculated from the
        branch and kept stays when the branch's input changes after that
        calculation ended.

        Boolean inputs accept true, false, 1 and 0 as strings or bytes, ignoring
        case and surrounding whitespace. Other text raises ``ValueError``.
        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`); a branch of it takes inputs.

        """
        refuse_on_read_only(self, "set_input")
        period = periods.period(period)
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )
        if (variable.end is not None) and (period.start.date > variable.end):
            return
        self.get_holder(variable_name).set_input(period, value, self.branch_name)
        if self.start_instant is None or self.start_instant > period.start:
            self.start_instant = period.start
        _fast_cache = getattr(self, "_fast_cache", None)
        if _fast_cache is not None:
            _fast_cache.pop((variable_name, period), None)

    def _get_store_history(self) -> StoreHistory:
        history = self._store_history
        if history is None:
            history = self._store_history = StoreHistory()
        return history

    def _get_requested_variables(self) -> set:
        requested = self._requested_variables
        if requested is None:
            requested = self._requested_variables = set()
        return requested

    def _share_store_history_with_caller(self) -> None:
        """Merge this simulation's store history into that of a formula calling it."""
        caller = _formula_simulation.get()
        if caller is not None:
            if caller is not self:
                caller._get_store_history().merge(self._get_store_history())
            return
        # No formula is visible here: the call comes from code outside any
        # formula, or from a thread a formula started without copying its
        # context. In the second case a formula in one of this simulation's
        # ancestors is waiting for the result, so give it to every ancestor
        # with a calculation running (more records only make drops broader).
        ancestor = getattr(self, "parent_branch", None)
        while ancestor is not None:
            if ancestor._calculations_in_flight:
                ancestor._get_store_history().merge(self._get_store_history())
            ancestor = getattr(ancestor, "parent_branch", None)

    def _drop_values_that_may_depend_on(
        self, variable_name: str, period: Period
    ) -> int:
        """On a branch, drop what may depend on ``variable_name`` at ``period``.

        Called before an input for ``variable_name`` at ``period`` is stored;
        see :meth:`set_input`. Returns the number of arrays dropped.
        """
        if getattr(self, "parent_branch", None) is None:
            return 0
        # (``Holder.set_input`` has already stopped macro-cache reads here.)
        since = self._get_store_history().earliest_dependency(
            variable_name, periods.period(period)
        )
        if self.get_holder(variable_name)._has_unnumbered_values():
            # Written into storage directly, so neither numbered nor recorded:
            # anything may have been calculated from it.
            since = 0
        if since is None:
            return 0
        return self._drop_computed(since)

    def _drop_computed(self, since: int | None = None) -> int:
        """Drop every non-input value numbered ``since`` or later (all, without it)."""
        dropped = 0
        for population in self.populations.values():
            for holder in population._holders.values():
                dropped += holder._drop_computed(since)
        # The fast cache can also hold values a holder does not keep.
        self._fast_cache = {}
        # A calculation that got a value from here before the drop, running
        # here or in another simulation, may hold it or what it calculated
        # from it: none of them keeps its result (``_Frame.is_stale``), and
        # the outermost one in each simulation runs again (``calculate``).
        new_epoch = self._input_epoch + 1
        self._input_epoch = new_epoch
        self_track = _track_for(self)
        self_track.epoch = _as_int_counter(new_epoch, self_track.epoch)
        frames = _calculation_frames.get()
        if not frames:
            _taint_waiting_frames(self)
        else:
            for frame in frames:
                if _is_exotic_branch(self, frame_sim=frame.simulation):
                    _retain_branch(frame, self)
                frame.drop_epochs.setdefault(self_track, set()).add(new_epoch)
        if self._calculations_in_flight:
            # A formula running here may still hold values calculated from
            # what the records describe: keep the records.
            return dropped
        # Nothing the simulation still holds was calculated from what the
        # records numbered ``since`` or later describe, except the inputs it
        # keeps, which are recorded again.
        self._get_store_history().prune(since)
        for population in self.populations.values():
            for holder in population._holders.values():
                holder._record_inputs(since)
        return dropped

    def get_variable_population(self, variable_name: str) -> Population:
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )
        return self.populations[variable.entity.key]

    def get_population(self, plural: str = None) -> Population:
        return next(
            (
                population
                for population in self.populations.values()
                if population.entity.plural == plural
            ),
            None,
        )

    def get_entity(self, plural: str = None) -> Entity:
        population = self.get_population(plural)
        return population and population.entity

    def describe_entities(self) -> dict:
        return {
            population.entity.plural: population.ids
            for population in self.populations.values()
        }

    def clone(
        self,
        debug: bool = False,
        trace: bool = False,
        clone_tax_benefit_system: bool = True,
    ) -> "Simulation":
        """Copy the simulation just enough to be able to run the copy without modifying the original simulation.

        The copy records its own cache invalidations (``invalidated_caches``,
        starting from this simulation's pending ones). A simulation that
        compares with current law gives the copy its own current-law copy
        only if it has built one (see :meth:`current_law_simulation`): if
        that is a branch of this simulation, the copy gets a copy of that
        branch as its own, a branch of the copy under the same name, with the
        same tax-benefit system, traced in the copy if it is traced in this
        simulation, and not read-only until a declared call reaches it. A
        copy not built yet is built by the copy from its own inputs when it
        needs one, so an input set on the copy reaches it. Any other
        current-law simulation is shared: a branch's is its parent's, and a
        simulation a country package built and assigned to ``baseline`` is
        shared unless the package copies it in its own ``clone``.

        Every cached array is copied, except in the first ``clone`` of this
        simulation made while ``get_branch`` is creating a branch of it: that
        copy shares the arrays until it reads them (see :meth:`get_branch`).
        A subclass's ``clone`` that calls this one through ``super().clone``
        takes part in that the same way. A subclass ``clone`` that first
        clones the same simulation directly gets the sharing in that direct
        clone instead, and its branch is a full copy.

        The copy's method aliases (``calc``, ``df``, and any other bound
        method of this simulation kept on the instance) are bound to the
        copy. With ``clone_tax_benefit_system``, the copy of the system names
        the copy as its simulation and the copy's populations use its
        entities, so nothing in the copy refers back to this simulation
        through them. Without it, the copy shares this simulation's system,
        which still names this simulation.
        """
        # A simulation saved by an earlier core keeps ``baseline`` in its
        # instance dictionary; turn it into this simulation's record first, so
        # the copy below does not carry the bare attribute.
        current_law = self._current_law_source()
        request = _branch_clone.get()
        share_arrays = (
            request is not None and request.pending and request.simulation is self
        )
        if share_arrays:
            request.pending = False
        if not _has_untracked_custom_ancestor(self):
            _track_for(self)
        new = commons.empty_clone(self)
        new_dict = new.__dict__

        for key, value in tuple(self.__dict__.items()):
            if key not in (
                "debug",
                "trace",
                "tracer",
                "branches",
                "_fast_cache",
                # A copy of a read-only simulation is not read-only.
                "_read_only",
                "_read_only_parameters",
                # A copy is not counted: it would add to this simulation's
                # figures under the same branch name. ``get_branch`` passes
                # them on to a branch, under the branch's name.
                "_calculation_counts",
                # Nor recorded: ``get_branch`` gives a branch the recorder.
                "_dependency_recorder",
                # Each simulation has its own identity/counter track.
                _TRACK_ATTR,
            ):
                new_dict[key] = value
        # Aliases of this simulation's methods (``calc`` and ``df``, and any a
        # subclass adds) are bound methods of this simulation, which the copy
        # above carried over as they were: the clone's ``calc`` calculated on
        # this simulation, and kept it alive. Bind each to the clone.
        for key, value in new_dict.items():
            if isinstance(value, types.MethodType) and value.__self__ is self:
                new_dict[key] = types.MethodType(value.__func__, new)
        new._fast_cache = {}
        # The clone stores what it puts on disk in a folder of its own, made
        # when first needed, never in this simulation's. Disk storages the
        # two each made for a variable in one folder would write the same
        # files (the clone keeps the branch name), and each would remove the
        # other's files when collected. The disk storages the clone copies
        # from this simulation's holders do read this simulation's files:
        # they keep its folder until they are collected (see
        # ``OnDiskStorage.clone``). A clone of a simulation given a folder
        # makes its own inside that one, and so does one made in a process
        # forked from the one this simulation's folder is for (see
        # ``data_storage_dir``). Until it makes its own, it keeps the
        # temporary folder it will make it in, if a simulation made that one.
        if self._data_storage_dir is not None and (
            not self._made_data_storage_dir()
            or self._storage_dir_pid not in (None, os.getpid())
        ):
            new._storage_dir_parent = self._data_storage_dir
        new._data_storage_dir = None
        new._storage_directory = None
        if new._storage_dir_parent is not None:
            new._storage_dir_keeper = directory_containing(new._storage_dir_parent)
        # Each simulation records its own inputs. A shared record let an
        # input set on one replay, in the other's ``apply_reform``, whatever
        # the other had calculated for that period, as an input.
        if hasattr(self, "_user_input_keys"):
            new._user_input_keys = set(self._user_input_keys)
        # Each records its own invalidations, too. With one set, a spiral in
        # one (in a branch, say) made the other delete, at its next purge,
        # its own cached values for those variables and periods, inputs
        # among them. Invalidations this simulation has not purged yet carry
        # over: the clone's cached arrays start as copies of its arrays.
        if getattr(self, "invalidated_caches", None) is not None:
            new.invalidated_caches = set(self.invalidated_caches)

        # Only pass ``share_arrays`` when sharing, so a population or holder
        # ``clone`` override with the earlier signature still deep-copies.
        sharing = {"share_arrays": True} if share_arrays else {}
        new.persons = self.persons.clone(new, **sharing)
        setattr(new, new.persons.entity.key, new.persons)
        new.populations = {new.persons.entity.key: new.persons}
        new.branches = {}

        for entity in self.tax_benefit_system.group_entities:
            population = self.populations[entity.key].clone(new, new.persons, **sharing)
            new.populations[entity.key] = population
            setattr(
                new, entity.key, population
            )  # create shortcut simulation.household (for instance)
        if clone_tax_benefit_system:
            system = self.tax_benefit_system.clone()
            new.tax_benefit_system = system
            # The copy of the system is the clone's alone. It names the clone
            # as its simulation, as a new simulation's system does, and the
            # clone's populations use its entities, so they look variables up
            # in it. They had kept this simulation's system: a variable a
            # reform added to the clone's was not found, and the clone kept
            # this simulation alive through it.
            system.simulation = new
            entities = {
                entity.key: entity
                for entity in [system.person_entity, *system.group_entities]
            }
            for population in new.populations.values():
                population.entity = entities[population.entity.key]
        else:
            new.tax_benefit_system = self.tax_benefit_system
        new.debug = debug
        new.trace = trace
        # The copy holds what this simulation holds, so it starts from what
        # those values may have been calculated from, and diverges from there.
        new._store_history = self._get_store_history().copy()
        new._requested_variables = set(self._get_requested_variables())
        # Calculations running in this simulation are not running in the copy.
        new._calculations_in_flight = 0
        new._open_frames = set()
        epoch = _as_int_counter(_safe_raw_attr(self, "_input_epoch", 0), 0)
        inputs_set = _as_int_counter(_safe_raw_attr(self, "_inputs_set", 0), 0)
        if (epoch or inputs_set) and not _has_untracked_custom_ancestor(new):
            new_track = _track_for(new)
            new_track.epoch = epoch
            new_track.inputs_set = inputs_set
        # A direct clone can retain its source's branch name and parent while
        # taking different inputs. ``get_branch`` marks the returned branch
        # after assigning its ancestry, for comparable recreated branches.
        new._fixed_point_branch = False
        new.__dict__["_fixed_point_branch"] = False
        # A ``set_input`` running on this simulation is not running on the copy.
        new._user_input_contexts = []

        # A branch shares its parent's record of where its current-law
        # values come from: formulas that run in a branch read the parent's
        # current-law copy. ``get_branch`` gives the branch that record once
        # the clone is made. Until then, every clone of this simulation made
        # while it is announced as a branch's (not only the one that shares
        # its arrays; a subclass ``clone`` may clone it directly first, and a
        # country package may announce a clone only to share arrays; see
        # ``_BranchClone``) gets a record of its own that does not refer to
        # this simulation.
        branching = request is not None and request.simulation is self
        if branching:
            new.__dict__["_current_law"] = current_law.for_announced_branch(self, new)
        elif current_law.owner is self:
            # This simulation's own record. A shared copy filled this
            # simulation's caches with the clone's current-law calculations
            # and took inputs set through either, ``subsample`` of the clone
            # left the copy at the old size, and the clone kept this
            # simulation alive through the copy's ``parent_branch``. A record
            # this simulation shares with its parent stays shared.
            new.__dict__["_current_law"] = current_law.for_clone(
                self, new, debug, trace
            )
        new_current_law = new.__dict__["_current_law"]
        if new_current_law is not current_law and new_current_law.simulation is None:
            # The clone builds its own copy from its own inputs when it needs
            # one, so an input set on the clone reaches it; values supplied for
            # this simulation's inputs would not. ``get_branch`` gives a branch
            # this simulation's values back.
            new.__dict__["_supplied_current_law"] = None

        if _open_dependency_recordings and not branching:
            _note_unrecorded_simulation(new)
        return new

    def get_branch(
        self, name: str = "branch", clone_system: bool = False
    ) -> "Simulation":
        """Create a clone of this simulation, whose calculations are traced in the original.

        The branch starts from the values this simulation has cached when the
        branch is created. It does not copy them up front: each of the
        branch's holders gets its own index of this simulation's arrays, and
        copies an array the first time the branch reads it. A numpy array the
        branch never reads is never copied (masked arrays, and values that
        are not numpy arrays, are copied when the branch is created).

        What the branch stores (``set_input``, calculations, deletions) goes
        into its own index only, and what it reads is its own copy, so
        nothing done through the branch changes this simulation's values.
        What this simulation stores after branching stays out of the branch.

        The one difference from copying every array up front: code that
        writes in place into one of this simulation's cached arrays
        (``array[mask] = 0`` or ``array += 1``, instead of storing a new
        array with ``set_input``) after branching also changes the value the
        branch reads, if the branch has not read that array yet.

        As with the rest of a simulation, a branch is not safe to read from
        several threads at once: two first reads of the same array can each
        make a copy.

        A new branch starts with the values this simulation holds; asked for
        a name it already has, this returns that branch as it is. An input
        set on the branch drops those that may have been calculated from the
        value it replaces (see :meth:`set_input`). A branch whose
        tax-benefit system or parameters are changed should call
        :meth:`drop_computed_arrays` before calculating.

        On a read-only simulation (see :meth:`make_read_only`), a name it has
        not registered gives a new branch every time, which is not kept in
        ``branches``: nothing done through it stays in this simulation. The
        branch is not read-only. A name registered before ``make_read_only``
        gives that branch, as it is.

        On a simulation built with a reform (not on its branches, which get a
        new branch under the name), ``"baseline"`` gives its current-law copy
        while that copy is not built yet, building it (see
        :meth:`current_law_simulation`). A built copy is registered under the
        name, on a read-only simulation too, so the name gives it as any
        registered branch; code that removed it from ``branches`` gets a new
        branch.

        Args:
            name (str, optional): Name of the branch. Defaults to "branch".
            clone_system (bool, optional): Whether to clone the tax-benefit system. Use this if you're changing policy parameters. Defaults to False.

        Returns:
            Simulation: The cloned simulation.

        Raises:
            ValueError: A new branch name contains ``:``.

        """
        if name == self.branch_name:
            return self
        if name == "baseline" and name not in self.branches:
            current_law = self._current_law_source()
            if (
                current_law.owner is self
                and current_law.compares
                and current_law.simulation is None
                and not current_law.building
            ):
                # Construction used to register the current-law copy under
                # this name, and code reached it here. Code that removed a
                # registered copy gets a new branch, as before.
                return current_law.get(make_read_only=False)
        if name in self.branches:
            branch = self.branches[name]
            frames = _calculation_frames.get()
            if frames:
                _track_for(branch, known_parent=self)
                frames[-1].registrations.add(
                    (_safe_weakref(self), name, _safe_weakref(branch))
                )
                if _should_retain_branch_in_frame(self, branch) or _is_exotic_branch(
                    branch, frame_sim=frames[-1].simulation
                ):
                    _retain_branch(frames[-1], branch, known_parent=self)
            return branch
        check_branch_name(name)
        request = _BranchClone(self)
        token = _branch_clone.set(request)
        try:
            branch = self.clone(clone_tax_benefit_system=clone_system)
        finally:
            request.pending = False
            _branch_clone.reset(token)
        # The branch reads this simulation's current-law copy (see ``clone``),
        # and the values supplied for it.
        current_law = self._current_law_source()
        branch.__dict__["_current_law"] = current_law
        branch.__dict__["_supplied_current_law"] = self._supplied_current_law
        if not self.read_only:
            self.branches[name] = branch
        branch.branch_name = name
        branch.parent_branch = self
        branch._fixed_point_branch = True
        _record_branch_creation(_calculation_frames.get(), self, name, branch)
        recorder = getattr(self, "_dependency_recorder", None)
        if recorder is not None:
            # Before ``trace``, whose setter then keeps the recorder.
            branch.__dict__["_dependency_recorder"] = recorder
        if self.trace:
            branch.trace = True
            branch.tracer = self.tracer
        if recorder is not None:
            recorder._branch_created(
                self,
                branch,
                clone_system,
                current_law_copy=name == "baseline"
                and getattr(current_law, "building", False),
            )
        counts = getattr(self, "_calculation_counts", None)
        if counts is not None:
            branch.__dict__["_calculation_counts"] = counts
        return branch

    @contextmanager
    def count_calculations(
        self, peak_memory: bool = False
    ) -> Iterator[CalculationCounts]:
        """Count calculations, formula times and cache lookups for the length
        of a ``with`` block::

            with simulation.count_calculations() as counts:
                simulation.calculate("household_net_income", 2026)
            report = counts.to_dict()

        Counted are this simulation, its branches (those it holds when the
        block starts, and those :meth:`get_branch` makes during it, including
        the current-law copy, a branch named ``baseline``), each under its
        branch name and the names of the simulations it was branched from,
        so that branches of one name made from different simulations are
        kept apart. A simulation a country package assigns to ``baseline``
        is counted if it is also held in ``branches`` (as one made with
        :meth:`get_branch` is) when the block starts, or made by
        :meth:`get_branch` during the block. A copy made with :meth:`clone`
        and a pickled or deep-copied simulation are not counted; a shallow
        copy (``copy.copy``) shares the counter, as it shares the
        simulation's other attributes. A block opened on a branch does not
        count the current-law copy the branch reads, which is a branch of
        the simulation it was made from: open the block there to count it.
        A calculation or formula run still running in another thread when
        the block ends adds nothing once it has ended (cache lookups it made
        before then stay counted). Tracing need not be on, and no array is
        kept. Outside a block each counted place costs one check of an
        attribute.

        ``counts.to_dict()`` gives two lists of records, during the block or
        after it:

        - ``formulas``, one per variable, period and branch, with
          ``variable``, ``period``, ``branch`` (its name) and
          ``parent_branches`` (the names of the simulations it was branched
          from, outermost first, ``[]`` for one not branched from another):
          ``calculations`` (calls of :meth:`calculate` not answered by the
          cache of computed values; a calculation that :meth:`calculate`
          runs again after an input change counts once here, and each run
          of its formula counts in ``formula_runs``),
          ``calculation_seconds`` (their time from start to return,
          including the calculations they run and storing the result),
          ``formula_runs`` (runs of a formula, or of ``adds`` and
          ``subtracts``) and ``formula_seconds`` (the time inside those
          runs, without the counted calculations they run in the same
          thread). With
          ``peak_memory``, also ``peak_bytes``: the highest memory
          allocated during a run above what was allocated when it started,
          including the calculations it runs, measured with ``tracemalloc``,
          the highest over the record's runs.
        - ``caches``, one per cache and branch, with ``branch``,
          ``parent_branches``, ``hits`` and ``misses``: ``computed_values``
          (checked first by :meth:`calculate`), ``stored_values`` (the values a holder
          stores), ``retry_results`` (results a calculation that runs again
          may reuse), ``parameter_node_at_date`` and
          ``system_parameters_at_date`` (parameter values at a date, of a
          parameter node and of the whole tax-benefit system, counted for
          the innermost counted calculation running in the thread that reads
          them), and the period-parsing caches ``instant_from_string``,
          ``parse_simple_period`` and ``period_from_string``, which serve the
          whole process (``branch`` and ``parent_branches`` are ``None``;
          their figures are the change in ``functools.lru_cache``'s
          ``cache_info()`` during the block, from every thread, and can be
          too low if a cache is cleared during the block).

        Times come from ``time.perf_counter_ns``. Peak memory slows every
        allocation while it is counted, starts ``tracemalloc`` if it is not
        running (and stops it at the end), and calls
        ``tracemalloc.reset_peak``, so it changes the peak another reader
        of ``tracemalloc`` sees. Formula times and peak memory assume
        formulas run in one thread at a time: a calculation another thread
        runs meanwhile is not taken out of a formula's time, and its
        allocations count in a formula's peak.

        Args:
            peak_memory (bool, optional): Whether to count the peak memory
                of each formula run. Defaults to False.

        Yields:
            CalculationCounts: The figures, filled while the block runs.

        Raises:
            RuntimeError: This simulation, or one of its branches, is
                already counted by an open block.

        """
        counted = _simulation_and_branches(self)
        for simulation in counted:
            open_counts = simulation.__dict__.get("_calculation_counts")
            if open_counts is not None and not open_counts._finished:
                raise RuntimeError(
                    "This simulation, or one of its branches, is already "
                    "counted by an open count_calculations block."
                )
        counts = CalculationCounts(peak_memory)
        counts._start()
        try:
            for simulation in counted:
                simulation.__dict__["_calculation_counts"] = counts
            yield counts
        finally:
            counts._finish()
            for simulation in _simulation_and_branches(self) + counted:
                if simulation.__dict__.get("_calculation_counts") is counts:
                    simulation.__dict__.pop("_calculation_counts", None)

    @contextmanager
    def record_dependencies(self) -> Iterator["DependencyRecorder"]:
        """Record what each value stored during a ``with`` block was
        calculated from::

            with simulation.record_dependencies() as recorder:
                simulation.calculate("household_net_income", 2026)
            record = recorder.record()
            record.save("dependencies.json.gz")

        Recorded are this simulation and its branches: those it holds when
        the block starts, and those :meth:`get_branch` makes during it,
        including the current-law copy (a branch named ``baseline``). For
        each value they store, ``recorder.record()`` (a
        :class:`~policyengine_core.simulations.dependency_record.DependencyRecord`)
        has a key (the branch path of the simulation that stored it, the
        variable and the period) with the keys and parameter paths it was
        calculated from, the declared current-law calls its formula made,
        and the other facts listed on
        :class:`~policyengine_core.simulations.dependency_record.KeyRecord`.
        No array is kept. A read inside :func:`order_only_check` is recorded
        as deciding only the order of calculations.

        For the length of the block each recorded simulation is traced
        (``trace`` is true), and its tracer is a
        :class:`~policyengine_core.tracers.dependency_recorder.RecordingTracer`
        that passes parameter reads to the recorder. Simulations that share a
        tracer outside the block share one inside it, and a branch made
        during the block shares one with the simulation it was branched from
        exactly when it would outside the block, so cycle and spiral checks
        see what they see in an unrecorded run. A recording tracer keeps no
        trees of calculations: computation logs and the tools that read them
        do not work on a recorded simulation. Assigning ``trace`` during the
        block keeps the recording tracer. Afterwards each simulation has the
        ``trace`` and tracer it had when the block started; a branch made
        during the block has those of the simulation it was branched from,
        sharing its tracer where it shared during the block. A ``FullTracer``
        a simulation had is not told of the calculations made during the
        block. The recorder keeps no simulation alive.

        A branch whose name is also that of an ancestor it reads values from
        (``("default", "a", "b", "a")``) stores them under the same name, so
        its reads of the ancestor's values are filed under its own path.

        Calculations are assumed to run in one thread at a time, as for any
        tracer.

        Raises:
            RuntimeError: This simulation, or one of its branches, is already
                recorded by an open block.

        """
        from policyengine_core.tracers.dependency_recorder import (
            DependencyRecorder,
            _start_recording,
            _stop_recording,
        )

        global _open_dependency_recordings
        recorded = _simulation_and_branches(self)
        for simulation in recorded:
            if simulation.__dict__.get("_dependency_recorder") is not None:
                raise RuntimeError(
                    "This simulation, or one of its branches, is already "
                    "recorded by an open record_dependencies block."
                )
        recorder = DependencyRecorder()
        _start_recording(recorder)
        _open_dependency_recordings += 1
        try:
            for simulation in recorded:
                recorder._note_recorded(
                    simulation, bool(simulation.trace), simulation.tracer
                )
                simulation.__dict__["_dependency_recorder"] = recorder
                # The setter gives it the recording tracer standing in for
                # the tracer it had.
                simulation.trace = True
            yield recorder
        finally:
            _open_dependency_recordings -= 1
            _stop_recording(recorder)
            # The tracer each recording tracer is replaced by: the first
            # simulation that had it decides, and the others share it.
            replaced_by = {}
            # In the order recording reached them: a branch made during the
            # block comes after the simulation it was branched from.
            for simulation, trace, tracer in recorder._recorded_simulations():
                if simulation.__dict__.get("_dependency_recorder") is not recorder:
                    continue
                during = simulation.__dict__.get("tracer")
                del simulation.__dict__["_dependency_recorder"]
                simulation.trace = trace
                if tracer is not None:
                    simulation.tracer = tracer
                elif id(during) in replaced_by:
                    simulation.tracer = replaced_by[id(during)][1]
                replaced_by.setdefault(id(during), (during, simulation.tracer))
            recorder._forget_simulations()

    @contextmanager
    def temporary_branch(
        self, name: str = "branch", clone_system: bool = False
    ) -> Iterator["Simulation"]:
        """Give a new branch for the length of a ``with`` block.

        For a formula that needs a changed copy of this simulation (raised
        inputs, for example) and should leave nothing behind::

            with simulation.temporary_branch("raised_earnings") as branch:
                branch.set_input("earnings", period, raised_earnings)
                raised = branch.calculate("net_income", period)

        The branch is made by :meth:`get_branch`, so it is part of this
        simulation as any other branch is. A simulation that keeps its
        branches holds it in ``branches`` only while the block runs: when the
        block ends, normally or by raising, the branch is removed, unless
        the block already removed it or put another branch under its name,
        which then stays. If making the branch fails, nothing is left under
        its name. A read-only simulation (see :meth:`make_read_only`)
        never keeps it, so there is nothing to remove, and each block gets a
        new branch.

        Without ``clone_system`` the branch shares this simulation's
        tax-benefit system, so a change to the system or its parameters made
        through the branch (``neutralize_variable``, a parameter update)
        changes this simulation too, and stays after the block. Pass
        ``clone_system=True`` for such changes, and call
        :meth:`drop_computed_arrays` on the branch before calculating, as
        with :meth:`get_branch`.

        A name this simulation already holds in ``branches``, or its own
        ``branch_name``, raises ``ValueError`` before anything changes:
        :meth:`get_branch` would return that branch, or this simulation
        itself, which the block would then change and remove. As with
        :meth:`get_branch`, a new branch name cannot contain a colon (``:``).
        You can use an ancestor's name if it meets these conditions.

        Args:
            name (str, optional): Name of the branch. Defaults to "branch".
            clone_system (bool, optional): Whether the branch gets its own
                copy of the tax-benefit system, as in :meth:`get_branch`.
                Defaults to False.

        Yields:
            Simulation: The new branch.

        Raises:
            ValueError: ``name`` contains a colon, matches this simulation's
                branch name, or names a branch this simulation holds.

        """
        if name == self.branch_name:
            raise ValueError(
                f"A temporary branch can't be named {name!r}: that is this "
                "simulation's own branch name, so get_branch would return "
                "the simulation itself."
            )
        if name in self.branches:
            raise ValueError(
                f"A temporary branch can't be named {name!r}: this simulation "
                "already holds a branch with that name, which the block would "
                "change and remove."
            )
        try:
            branch = self.get_branch(name, clone_system=clone_system)
        except BaseException:
            # The name was free before this call, so a branch now under it
            # was registered by this call (by core, before an override of
            # get_branch raised).
            self.branches.pop(name, None)
            raise
        try:
            yield branch
        finally:
            try:
                if not _has_untracked_custom_ancestor(branch):
                    _track_for(branch)
            finally:
                # Remove only the branch this block was given: the block may have
                # replaced it, and a read-only simulation never kept it.
                try:
                    if _is_in_sim_weak_registry(branch):
                        _retain_weak_aliased_branch(branch)
                finally:
                    if self.branches.get(name) is branch:
                        del self.branches[name]
                        _release_temporary_branch(self, branch)

    def derivative(
        self, variable: str, wrt: str, period: Period = None, delta: float = 1
    ) -> ArrayLike:
        """Compute the derivative of a variable w.r.t another variable.

        Args:
            variable (str): The variable to differentiate.
            wrt (str): The variable to differentiate with respect to.
            period (Period): The period for which to compute the derivative.
            delta (float): The scalar step size. Integer-valued inputs require a
                whole number.

        A simulation that compares with current law compares the changed
        copy with the current law of its own inputs: the current-law copy is
        built first if there is none, so the copy of this simulation gets a
        copy of it, without the change.

        Returns:
            ArrayLike: The derivative.

        Raises:
            TypeError: If the target variable is Boolean or an Enum, even
                when aggregating it over the period would give a number.

        """
        target = self.tax_benefit_system.get_variable(variable)
        if target is not None and target.value_type in (bool, Enum):
            message = (
                f"Cannot compute a derivative of categorical variable {variable!r}. "
                "Use a numeric target instead."
            )
            raise TypeError(message)

        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        elif period is None and self.default_calculation_period is not None:
            period = periods.period(self.default_calculation_period)

        wrt_variable = self.tax_benefit_system.get_variable(wrt)
        if wrt_variable is None:
            message = f"Variable {wrt} does not exist."
            raise ValueError(message)
        if wrt_variable.value_type is int and not _is_whole_derivative_step(delta):
            message = f"Derivative with respect to {wrt!r} requires an integer delta"
            raise ValueError(message)

        current_law = self._current_law_source()
        if current_law.compares and current_law.owner is self:
            # Otherwise the clone, which builds its own copy when it needs
            # one, would build it from the changed input.
            current_law.get(make_read_only=False)
        alt_sim = self.clone()
        alt_sim.drop_computed_arrays()
        alt_sim.set_input(wrt, period, self.calculate(wrt, period) + delta)
        original_value = self.calculate(variable, period)
        new_value = alt_sim.calculate(variable, period)
        difference = new_value - original_value
        return difference / delta

    def sample_person(self) -> dict:
        """Sample a person from the simulation. Returns a situation JSON with their inputs (including their containing entities).

        Returns:
            dict: A dictionary containing the person's values.

        """
        person_count = self.persons.count
        index = np.random.randint(person_count)
        return self.extract_person(index)

    def extract_person(
        self,
        index: int = 0,
        exclude_entities: tuple = ("state",),
    ) -> dict:
        """Extract a person from the simulation. Returns a situation JSON with their inputs (including their containing entities).

        Args:
            index (int): The index of the person to extract.

        Returns:
            dict: A dictionary containing the person's values.

        """
        situation = {}
        people_indices = []
        people_indices_by_entity = {}

        for population in self.populations.values():
            entity = population.entity
            if not population.entity.is_person and entity.key not in exclude_entities:
                situation[entity.plural] = {
                    entity.key: {
                        "members": [],
                    },
                }
                group_index = population.members_entity_id[index]
                other_people_indices = [
                    index
                    for index in range(len(population.members_entity_id))
                    if population.members_entity_id[index] == group_index
                ]

                people_indices.extend(other_people_indices)
                people_indices = list(set(people_indices))
                people_indices_by_entity[entity.key] = other_people_indices
                for variable in self.input_variables:
                    if (
                        self.tax_benefit_system.get_variable(variable).entity.key
                        == entity.key
                    ):
                        known_periods = self.get_holder(variable).get_known_periods()
                        if len(known_periods) > 0:
                            first_known_period = known_periods[0]
                            value = self.calculate(variable, first_known_period)[
                                group_index
                            ]
                            situation[entity.plural][entity.key][variable] = {
                                str(known_periods[0]): value
                            }

        person = self.populations["person"].entity
        situation[person.plural] = {}
        for person_index in people_indices:
            person_name = f"{person.key}_{person_index + 1}"
            for entity_key in people_indices_by_entity:
                entity = self.populations[entity_key].entity
                if person_index in people_indices_by_entity[entity.key]:
                    situation[entity.plural][entity.key]["members"].append(person_name)
            situation[person.plural][person_name] = {}
            for variable in self.input_variables:
                if (
                    self.tax_benefit_system.get_variable(variable).entity.key
                    == person.key
                ):
                    known_periods = self.get_holder(variable).get_known_periods()
                    if len(known_periods) > 0:
                        first_known_period = known_periods[0]
                        value = self.calculate(variable, first_known_period)[
                            person_index
                        ]
                        situation[person.plural][person_name][variable] = {
                            str(known_periods[0]): value
                        }

        return json.loads(json.dumps(situation, cls=NpEncoder))

    def check_macro_cache(self, variable_name: str, period: str) -> bool:
        """Check if the variable is able to have cached value"""
        if not self.macro_cache_read:
            return False

        # Dataset should always exist, but just in case
        if not hasattr(self, "dataset"):
            return False

        # If no dataset, no need to cache
        if self.dataset is None:
            return False

        # If using a flat file dataset, we're unable to cache
        if self.dataset.data_format == Dataset.FLAT_FILE:
            return False

        if not self.is_over_dataset:
            return False

        variable = self.tax_benefit_system.get_variable(variable_name)
        parameter_deps = variable.exhaustive_parameter_dependencies

        if parameter_deps is None:
            return False

        for parameter in parameter_deps:
            param = get_parameter(self.tax_benefit_system.parameters, parameter)
            if param.modified:
                return False

        return True

    def get_input_variables(self, include_computed_variables: bool = True) -> list[str]:
        """Return variable names stored as inputs on this simulation.

        Args:
            include_computed_variables: When ``True``, return the legacy
                runtime list of variables with stored values. When ``False``,
                return only structurally input variables that were populated
                through ``set_input`` on the current branch.

        Returns:
            List[str]: Stored input variable names.

        """
        if include_computed_variables:
            return list(self.input_variables)

        return [
            variable_name
            for variable_name in self.tax_benefit_system.variables
            if len(
                self._get_exportable_input_periods(
                    variable_name,
                    include_computed_variables=False,
                )
            )
            > 0
        ]

    @property
    def true_input_variables(self) -> list[str]:
        """Stored variables that are safe to reload as source inputs."""
        return self.get_input_variables(include_computed_variables=False)

    def _is_exportable_input_variable(self, variable_name: str) -> bool:
        variable = self.tax_benefit_system.get_variable(variable_name)
        return variable is not None and variable.is_input_variable()

    def _get_visible_branch_names(self) -> list[str]:
        branch_names = [getattr(self, "branch_name", "default")]
        parent = getattr(self, "parent_branch", None)
        while parent is not None:
            branch_names.append(parent.branch_name)
            parent = getattr(parent, "parent_branch", None)
        branch_names.append("default")
        return list(dict.fromkeys(branch_names))

    def _get_exportable_input_periods(
        self,
        variable_name: str,
        include_computed_variables: bool,
    ) -> list[Period]:
        if include_computed_variables:
            return self.get_holder(variable_name).get_known_periods()

        if not self._is_exportable_input_variable(variable_name):
            return []

        return self._get_set_input_periods(variable_name)

    def _get_set_input_periods(self, variable_name: str) -> list[Period]:
        """Periods of ``variable_name`` whose stored value the simulation was given.

        Use the holder's per-tier input record, including for variables with
        formulas. Storage's carry-over marks also include cache writes, which
        must not become source inputs when a simulation is rebuilt.
        """
        user_input_periods = {
            period
            for input_variable_name, branch_name, period in getattr(
                self, "_user_input_keys", set()
            )
            if input_variable_name == variable_name
            and branch_name in self._get_visible_branch_names()
            and self.get_holder(variable_name)._stores_user_input(period, branch_name)
        }
        return sorted(user_input_periods, key=str)

    def _get_recorded_input_array(self, variable_name: str, period: Period):
        """Read a surviving supplied value from the tier that still records it.

        Match input replay's branch and tier precedence. A cache in memory
        can shadow a recorded disk input, so ``calculate`` is not an input
        export operation even when the period remains in the input record.
        """
        holder = self.get_holder(variable_name)
        input_keys = getattr(self, "_user_input_keys", set())
        for branch_name in self._get_visible_branch_names():
            if (variable_name, branch_name, period) not in input_keys:
                continue
            for storage_name, storage in (
                ("memory", holder._memory_storage),
                ("disk", holder._disk_storage),
            ):
                if holder._stores_user_input(period, branch_name, storage_name):
                    return storage.get(period, branch_name)
        return None

    def to_input_dataframe(
        self,
        include_computed_variables: bool = False,
    ) -> pd.DataFrame:
        """Exports a DataFrame that can be loaded back into a new Simulation.

        By default, only structurally input variables populated through
        ``set_input`` are exported from their recorded storage tiers. This
        avoids serializing pseudo-inputs and stale calculated values that
        would override formulas when reloaded.

        Args:
            include_computed_variables: If ``True``, export every variable with
                a known period, matching the historical unsafe behavior.

        Returns:
            pd.DataFrame: The DataFrame containing the input values.

        """
        return self._to_person_dataframe(
            lambda variable: self._get_exportable_input_periods(
                variable, include_computed_variables
            ),
            include_computed_variables=include_computed_variables,
        )

    def _to_person_dataframe(
        self, get_periods, include_computed_variables: bool = False
    ) -> pd.DataFrame:
        """Person-level DataFrame of each variable at ``get_periods(variable)``."""
        df = pd.DataFrame()

        for variable in self.tax_benefit_system.variables:
            variable_meta = self.tax_benefit_system.variables[variable]
            for period in get_periods(variable):
                # Test if period matches entity definition period
                if variable_meta.definition_period != period.unit:
                    continue
                if include_computed_variables:
                    values = self.calculate(variable, period, map_to="person")
                else:
                    values = self._get_recorded_input_array(variable, period)
                    if values is not None:
                        values = self.map_result(
                            values, variable_meta.entity.key, self.persons.entity.key
                        )
                if values is not None:
                    df[f"{variable}__{period}"] = values

        return df

    def to_input_dict(self, include_computed_variables: bool = False) -> dict:
        """Exports a dictionary that can be loaded back into a new Simulation.

        By default, only structurally input variables populated through
        ``set_input`` are exported from their recorded storage tiers. This
        avoids serializing pseudo-inputs and stale calculated values that
        would override formulas when reloaded.

        Args:
            include_computed_variables: If ``True``, export every variable with
                a known period, matching the historical unsafe behavior.

        Returns:
            dict: The dictionary containing the input values.

        """
        data = {}

        for variable in self.tax_benefit_system.variables:
            data[variable] = {}
            for period in self._get_exportable_input_periods(
                variable, include_computed_variables
            ):
                key = str(period)
                if include_computed_variables:
                    values = self.calculate(variable, period, map_to="person")
                else:
                    values = self._get_recorded_input_array(variable, period)
                    if values is not None:
                        variable_meta = self.tax_benefit_system.get_variable(variable)
                        values = self.map_result(
                            values, variable_meta.entity.key, self.persons.entity.key
                        )
                        # Replay a compound input without dividing it as a year.
                        if (
                            period.unit == periods.YEAR
                            and variable_meta.definition_period == periods.MONTH
                            and variable_meta.value_type in (bool, int)
                            and variable_meta.set_input is set_input_divide_by_period
                        ):
                            key = f"month:{period.first_month}:12"
                if values is not None:
                    data[variable][key] = values.tolist()

            if len(data[variable]) == 0:
                del data[variable]

        return data

    def _subsample_weight_period(self, time_period) -> Period:
        """Use dataset input weights if the requested period has no source.

        A calculated default is not evidence of available sampling weights.
        Check the input/formula paths, rather than comparing values with the
        default, so a formula intentionally returning uniform weights is kept.
        """
        requested = periods.period(time_period)
        variable = self.tax_benefit_system.get_variable("household_weight")
        calculation_period = (
            requested.this_year
            if variable.definition_period == YEAR and requested.unit == MONTH
            else requested
        )
        calculation_periods = (
            requested.get_subperiods(MONTH)
            if variable.definition_period == MONTH and requested.unit == YEAR
            else [calculation_period]
        )
        input_period = (
            periods.period(ETERNITY)
            if variable.definition_period == ETERNITY
            else calculation_period
        )
        inputs = self._get_set_input_periods("household_weight")
        has_formula = (
            any(
                variable.get_formula(value) is not None for value in calculation_periods
            )
            or variable.adds
            or variable.subtracts
            or variable.is_neutralized
        )
        can_uprate = variable.uprating is not None and any(
            source.unit == variable.definition_period
            and source.start < calculation_period.start
            for source in inputs
        )
        can_carry = (
            self.tax_benefit_system.auto_carry_over_input_variables
            and variable.calculate_output is None
            and any(source.start <= calculation_period.start for source in inputs)
        )
        if (
            requested in inputs
            or input_period in inputs
            or any(value in inputs for value in calculation_periods)
            or has_formula
            or can_uprate
            or can_carry
        ):
            return requested
        dataset_period = periods.period(self.dataset.time_period).start.period(
            variable.definition_period
        )
        if dataset_period in inputs:
            return dataset_period
        raise ValueError(
            f"No household_weight source is available for {requested}, "
            f"and no input weights exist for dataset period {dataset_period}."
        )

    def subsample(
        self,
        n=None,
        frac=None,
        seed=None,
        time_period=None,
        quantize_weights: bool = True,
    ) -> "Simulation":
        """Quantize the simulation to a smaller size by sampling households.

        Rebuild from the holder's recorded input tiers, including inputs of
        formula-backed variables. Calculate household weights for
        ``time_period`` to choose the sample, falling back to dataset-period
        input weights when that period has no input, formula, uprating or
        carry-over source. Rescale each input weight column to preserve its
        own entity's total using the memberships exported for the rebuild.
        Calculated weights and other formula results are recomputed on the
        sample. Calculation branches are recreated on its populations;
        baseline policy is kept.
        Recorded inputs take precedence. Otherwise the sample keeps the
        loaded person IDs, group memberships and roles, even when no
        variable represents them. Membership labels identify sampled groups.
        Reloading the sampled DataFrame preserves those labels while it
        retains its metadata. Ordinary flat files number groups from zero.

        Args:
            n (int, optional): The number of households to sample. Defaults to 10_000.
            frac (float, optional): The fraction of households to sample. Defaults to None.
            seed (int, optional): The key used to seed the random number generator. Defaults to the dataset name.
            time_period (str, optional): Sample households based on their weight in this time period. Defaults to the default calculation period.

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`).

        Returns:
            Simulation: The quantized simulation.

        """
        refuse_on_read_only(self, "subsample")
        default_calculation_period = self.default_calculation_period
        # Set default key if not provided
        if seed is None:
            seed = self.dataset.name

        # Set default time period if not provided
        if time_period is None:
            time_period = self.default_calculation_period

        # Subsampling rebuilds the simulation from what it was given: every
        # value loaded from the dataset or set with ``set_input``, including
        # for variables that have a formula (structural IDs, for instance).
        # Calculated values are left out. Reloaded as inputs they would
        # replace their formulas for good, so later results (after a reform,
        # or carried over to another year) would depend on what happened to
        # be calculated before subsampling.
        df = self._to_person_dataframe(self._get_set_input_periods)

        def retain_structure(name, values):
            variable = self.tax_benefit_system.get_variable(name)
            if any(column.split("__")[0] == name for column in df):
                return
            structural_period = (
                ETERNITY
                if variable is None or variable.definition_period == ETERNITY
                else periods.period(self.dataset.time_period).start.period(
                    variable.definition_period
                )
            )
            df[f"{name}__{structural_period}"] = values

        # These are loaded population leaves, not calculated ID formulas.
        # A simulation built from populations may have no stored ID inputs.
        person_key = self.persons.entity.key
        retain_structure(f"{person_key}_id", self.persons.ids)
        for entity in self.tax_benefit_system.group_entities:
            population = self.populations[entity.key]
            retain_structure(
                f"{person_key}_{entity.key}_id",
                population.ids[population.members_entity_id],
            )
            role_name = f"{person_key}_{entity.key}_role"
            role_variable = self.tax_benefit_system.get_variable(role_name)
            roles = np.broadcast_to(population.members_role, self.persons.count)
            if role_variable is not None and role_variable.value_type == int:
                role_values = [
                    entity.flattened_roles.index(role)
                    if role in entity.flattened_roles
                    else 0
                    for role in roles
                ]
            else:
                role_values = [getattr(role, "key", "") for role in roles]
            retain_structure(role_name, role_values)

        # Flat-file loading can infer households from membership IDs even
        # when the household ID variable has a formula. Use the same leaves
        # for selection without materializing a calculated ID input.
        household_id_columns = [
            column for column in df if column.startswith("household_id__")
        ]
        if not household_id_columns:
            household_id_columns = [
                column for column in df if column.startswith("person_household_id__")
            ]
        df_household_id_column = household_id_columns[0]

        # Sampling needs the requested year's weight even when it was
        # calculated rather than supplied as an input. Use it for selection
        # without adding it to the data that will be reloaded as inputs.
        sampling_df = df[[df_household_id_column]].copy()
        sampling_df["household_weight"] = np.asarray(
            self.calculate(
                "household_weight",
                self._subsample_weight_period(time_period),
                map_to="person",
            )
        )
        h_df = sampling_df.groupby(df_household_id_column).first()
        h_ids = pd.Series(h_df.index)
        if n is None and frac is None:
            raise ValueError("Either n or frac must be provided.")
        if n is None:
            n = int(len(h_ids) * frac)
        h_weights = pd.Series(h_df["household_weight"].values)

        frac = n / len(h_ids)

        # Seed the random number generators for reproducibility
        random.seed(str(seed))
        state = random.randint(0, 2**32 - 1)
        np.random.seed(state)

        h_ids = h_ids[h_weights > 0]
        h_weights = h_weights[h_weights > 0]

        # Sample household IDs based on their weights
        chosen_household_ids = pd.Series(
            np.random.choice(
                h_ids,
                n,
                p=(
                    h_weights.values / h_weights.values.sum()
                    if quantize_weights
                    else None
                ),
                replace=True,
            )
        )

        household_id_to_count = {}
        for household_id in chosen_household_ids:
            if household_id not in household_id_to_count:
                household_id_to_count[household_id] = 0
            household_id_to_count[household_id] += 1

        subset_df = df[df[df_household_id_column].isin(chosen_household_ids)].copy()

        household_counts = subset_df[df_household_id_column].map(
            lambda x: household_id_to_count.get(x, 0)
        )

        # Conserve each source column's native entity total. Group weights
        # repeat on person rows, so summing those rows counts larger groups
        # more often. The loader reads each retained group's first member;
        # that member can differ from its original first member when another
        # group partition crosses the sampled households. Group by the same
        # exported membership the rebuild reads, including later overrides.

        for col in subset_df.columns:
            if "weight__" in col:
                variable_name, weight_period = col.split("__")
                entity = self.tax_benefit_system.get_variable(variable_name).entity
                target_total_weight = np.asarray(
                    self._get_recorded_input_array(
                        variable_name, periods.period(weight_period)
                    )
                ).sum()
                if target_total_weight == 0:
                    subset_df[col] = 0.0
                    continue
                if not quantize_weights:
                    subset_df[col] *= household_counts.values
                else:
                    subset_df[col] = household_counts.values
                if entity.is_person:
                    selected_total = subset_df[col].values.sum()
                else:
                    membership_column = next(
                        column
                        for column in subset_df
                        if column.split("__")[0] == f"{person_key}_{entity.key}_id"
                    )
                    memberships = subset_df[membership_column].values
                    _, first_retained = np.unique(memberships, return_index=True)
                    selected_total = subset_df[col].values[first_retained].sum()
                if selected_total == 0:
                    raise ValueError(
                        f"Cannot preserve {col} total: the retained entities have "
                        "zero weight. Use quantize_weights=True or a different sample."
                    )
                subset_df[col] *= target_total_weight / selected_total

        df = subset_df

        # Supplied current-law values were saved for the whole population and
        # no longer match its IDs.
        self._drop_supplied_current_law("the simulation was subsampled")
        # Rebuilding replaces storage, its input record, and store history.
        df.attrs[_PRESERVE_GROUP_IDS] = True
        self.dataset = Dataset.from_dataframe(df, self.dataset.time_period)
        self._store_history = StoreHistory()
        self._user_input_keys = set()
        self.build_from_dataset()

        # Purge ``_fast_cache`` entries populated by ``to_input_dataframe``
        # above. Those arrays were computed against the pre-subsample
        # populations, so their shapes (e.g. 41314 households) no longer
        # match the rebuilt populations (e.g. 669 after subsample).
        # ``build_from_dataset`` only rebuilds populations and holders;
        # the simulation-level fast cache is independent and must be
        # cleared explicitly or the stale entries bypass ``_calculate``
        # (see the short-circuit at the top of ``calculate``) and surface
        # as "size X != Y = count" projection errors.
        self._invalidate_all_caches()

        # Other branches still contain the pre-subsample populations. Forget
        # them so a formula's next ``get_branch`` starts from the new sample.
        # Keep the baseline long enough to preserve its policy below.
        self.branches = {
            name: branch for name, branch in self.branches.items() if name == "baseline"
        }

        # Ensure a baseline branch that was built has the new data. A
        # current-law copy not built yet is built from the new sample when it
        # is first needed.
        current_law = self._current_law_source()
        replaced = self.branches.get("baseline")
        if (
            replaced is not None
            and current_law.owner is self
            and current_law.simulation is replaced
            and not current_law.assigned
        ):
            # The current-law copy core built: build it again from the new
            # sample, with ``_build_current_law_simulation`` (which a country
            # package may override), in a new record, as the other path makes.
            del self.branches["baseline"]
            current_law = _CurrentLawSource(self, compares=True)
            self.__dict__["_current_law"] = current_law
            current_law.get(make_read_only=False)
        elif replaced is not None:
            # A baseline branch assigned to ``baseline``, or registered under
            # the name: rebuild it from the subsampled simulation, keeping its
            # tax-benefit system. Previously the saved system was assigned to
            # ``self.branches["tax_benefit_system"]`` (a stray dict key), so the
            # rebuilt baseline branch kept the reform system and
            # reform-vs-baseline comparisons after ``subsample`` compared the
            # reform against itself.
            baseline_tax_benefit_system = replaced.tax_benefit_system
            del self.branches["baseline"]
            baseline = self._make_current_law_branch(baseline_tax_benefit_system)
            if current_law.compares:
                self.__dict__["_current_law"] = _CurrentLawSource(
                    self,
                    compares=True,
                    simulation=baseline,
                    assigned=current_law.assigned,
                )

        self.default_calculation_period = default_calculation_period
        return self


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)
