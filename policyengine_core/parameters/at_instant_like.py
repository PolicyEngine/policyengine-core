"""The ``AtInstantLike`` base class for parameter objects read at an instant."""

import abc
import datetime
from typing import Any, Self, cast

from policyengine_core import periods
from policyengine_core.parameters._tree_state import (
    member_and_those_above,
    members_directly_below,
    raise_tree_version,
    top_of_tree,
    tree_state,
)
from policyengine_core.periods import Instant, Period

# Cache for instant -> string conversions used in get_at_instant
_instant_str_cache: dict = {}


def _attributes_and_slots(state: object) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a state into the attributes and the slots it holds."""
    attributes, slots = cast(
        "tuple[dict | None, dict]", state if isinstance(state, tuple) else (state, {})
    )
    # Copied in one step, as a read in another thread can add to it.
    return dict(attributes or {}), slots


def _restore_state(instance: object, state: object) -> None:
    """Give ``instance`` a state that ``object.__getstate__`` returned."""
    attributes, slots = _attributes_and_slots(state)
    instance.__dict__.update(attributes)
    for name, value in slots.items():
        setattr(instance, name, value)


class AtInstantLike(abc.ABC):
    """Base class for types of parameters implementing the at instant protocol."""

    # The state of the tree the object is in: see ``_tree_state.py``.
    __slots__ = ("_tree_state",)

    modified: bool

    @property
    def _change_count(self) -> int:
        """The version of the tree this is in, which every change to it raises."""
        return tree_state(self).version

    def mark_as_modified(self) -> None:
        """Record a change: raise the tree's version, and set ``modified``.

        ``modified`` is set on this object and on everything above it.
        """
        for changed in member_and_those_above(self):
            vars(changed)["modified"] = True
        # A tree nothing has read yet counts the change too.
        tree_state(top_of_tree(self))
        raise_tree_version(self)

    def __copy__(self) -> Self:
        """Return a shallow copy, which holds the same children or values.

        A copied node also holds the same cached nodes at instant, and refers
        to the same tree state, so a change made through either reaches both.
        """
        if members_directly_below(self):
            tree_state(self)
        copied = object.__new__(type(self))
        _restore_state(copied, object.__getstate__(self))
        return copied

    def __getstate__(self) -> dict | tuple[dict, dict]:
        """Return the state to deep copy or pickle: a tree of its own.

        It holds neither the ``parent`` nor the state of the tree this is in.
        """
        attributes, slots = _attributes_and_slots(object.__getstate__(self))
        if "parent" in attributes:
            attributes["parent"] = None
        slots.pop("_tree_state", None)
        return (attributes, slots) if slots else attributes

    def __setstate__(self, state: dict | tuple[dict | None, dict]) -> None:
        """Restore a deep copy or a pickle, and link what is below to it."""
        _restore_state(self, state)
        for member in members_directly_below(self):
            if getattr(member, "parent", None) is None:
                member.parent = self

    def __call__(
        self, instant: Instant | Period | datetime.date | str | int | tuple
    ) -> Any:  # noqa: ANN401  # node, scale or YAML value, by subclass
        """Return the value at ``instant``, as ``get_at_instant`` does."""
        return self.get_at_instant(instant)

    def get_at_instant(
        self, instant: Instant | Period | datetime.date | str | int | tuple
    ) -> Any:  # noqa: ANN401  # node, scale or YAML value, by subclass
        """Return the value at ``instant``.

        ``instant`` may be an ``Instant``, or anything ``periods.instant`` reads,
        such as a string, a tuple, a year as an int, a date or a ``Period``. The
        string form of a string, tuple, int or date is cached in a module-level
        dictionary. A string or tuple is the key as it is, an int is keyed as
        ``(year,)`` and a date as ``(year, month, day)``.
        """
        # Fast path for Instant objects - use their __str__ which is cached
        if isinstance(instant, Instant):
            return self._get_at_instant(str(instant))

        # For other types, use a cache to avoid repeated conversions
        # Create a hashable cache key
        cache_key = None
        if isinstance(instant, (str, tuple)):
            cache_key = instant
        elif isinstance(instant, int):
            cache_key = (instant,)
        elif hasattr(instant, "year"):  # datetime.date
            cache_key = (instant.year, instant.month, instant.day)

        if cache_key is not None:
            cached_str = _instant_str_cache.get(cache_key)
            if cached_str is not None:
                return self._get_at_instant(cached_str)
            instant_obj = periods.instant(instant)
            instant_str = str(instant_obj)
            _instant_str_cache[cache_key] = instant_str
            return self._get_at_instant(instant_str)

        # Fallback for other types (Period, list, etc.)
        instant_str = str(periods.instant(instant))
        return self._get_at_instant(instant_str)

    @abc.abstractmethod
    def _get_at_instant(self, instant: str) -> object: ...
