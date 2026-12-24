"""Exact byte counts for ``get_memory_usage``.

The memory a stored value keeps in use is counted block by block:

- A numpy array refers to the block of memory its data lives in. A view
  (an array whose ``base`` is another array) keeps the whole block of the
  array it was made from in memory, so the whole block is counted. When the
  memory belongs to an object that is not a numpy array (a ``bytes`` object,
  say), that object's whole buffer is counted.
- Each element of an ``object`` array (a text variable's strings, for
  example) is a block of its own, measured with ``sys.getsizeof``. That is
  exact for strings and numbers; what a container element holds is not
  counted.
- A masked array's mask is a block of its own.
- A value that is not a numpy array is one block of ``sys.getsizeof`` bytes.

Only the memory of the data is counted, not the Python objects that describe
each array or the dictionaries that index them.

A ``_ByteCounter`` is used for one ``get_memory_usage`` call, so each block
is counted once in the call: in the ``nb_bytes`` of the first ``_Figures``
that refers to it. Every later ``_Figures`` that refers to it adds it to its
``shared_nb_bytes`` instead.
"""

import sys
from collections.abc import Collection, Iterable
from typing import Any, Dict, List, Optional, Set

import numpy as np


class _Figures:
    """Byte counts for one holder's or storage's values, from one ``_ByteCounter``.

    These are the bytes the values refer to. ``nb_bytes`` is memory counted
    here first; ``shared_nb_bytes`` is memory counted in another ``_Figures``
    before. A block these values refer to several times (one array stored for
    several periods, say) is added once.
    """

    __slots__ = ("_blocks", "nb_bytes", "reports_shared", "shared_nb_bytes")

    def __init__(self, *, reports_shared: bool = True) -> None:
        self.nb_bytes = 0
        self.shared_nb_bytes = 0
        # Whether ``shared_nb_bytes`` is wanted. Without it, the objects an
        # ``object`` array counted before refers to need not be gone through
        # again: they were all counted with it.
        self.reports_shared = reports_shared
        # The ``id`` of each block already added to these figures.
        self._blocks: set[int] = set()


# What ``_ByteCounter._count_block`` returns: the block was counted for the
# first time, or had been counted for other figures before.
_NEW = "new"
_SHARED = "shared"


class _ByteCounter:
    """Counts each block of memory once over one ``get_memory_usage`` call."""

    def __init__(self) -> None:
        # Each block counted so far, by its ``id``. Holding the block keeps
        # any other object from taking the same ``id`` during the call.
        self._counted: dict[int, Any] = {}

    def count(self, value: object, figures: _Figures) -> None:
        """Add the memory ``value`` keeps in use to ``figures``."""
        if isinstance(value, np.ma.MaskedArray):
            self._count_array(np.ma.getdata(value), figures)
            mask = np.ma.getmask(value)
            if isinstance(mask, np.ndarray):
                self._count_array(mask, figures)
        elif isinstance(value, np.ndarray):
            self._count_array(value, figures)
        else:
            self._count_block(value, sys.getsizeof(value), figures)

    def count_new(self, values: Iterable[Any]) -> int:
        """Count ``values``, and return the bytes no block counted before holds.

        Blocks counted before add nothing.
        """
        figures = _Figures(reports_shared=False)
        for value in values:
            self.count(value, figures)
        return figures.nb_bytes

    def _count_array(self, array: np.ndarray, figures: _Figures) -> None:
        owner = array
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        block: Any = owner
        nb_bytes = owner.nbytes
        if owner.base is not None:
            try:
                nb_bytes = memoryview(owner.base).nbytes
                block = owner.base
            except TypeError:
                # The object that owns the memory does not say how large it
                # is: count what the array spans.
                pass
        counted = self._count_block(block, nb_bytes, figures)
        if owner.dtype.kind != "O" or counted is None:
            return
        if counted == _SHARED and not figures.reports_shared:
            # Every object the block refers to was counted with it.
            return
        # The block keeps every object it refers to in memory, including
        # those outside the part ``array`` views.
        for element in owner.ravel().tolist():
            self._count_block(element, sys.getsizeof(element), figures)

    def _count_block(
        self, block: object, nb_bytes: int, figures: _Figures
    ) -> str | None:
        """Add ``block`` to ``figures`` unless they have it already.

        Returns ``None`` if they had it, ``_NEW`` if it is counted for the
        first time in this call, and ``_SHARED`` if it was counted for other
        figures before.
        """
        key = id(block)
        if key in figures._blocks:
            return None
        figures._blocks.add(key)
        if key in self._counted:
            figures.shared_nb_bytes += nb_bytes
            return _SHARED
        self._counted[key] = block
        figures.nb_bytes += nb_bytes
        return _NEW


def _fast_cache_arrays(
    simulation: object, variable_names: Collection[str] | None = None
) -> dict[str, list[Any]]:
    """Return the arrays in ``simulation._fast_cache``, by variable name.

    ``_fast_cache`` is the simulation's dictionary of calculated arrays, keyed
    by variable name and period. Only the variables named in
    ``variable_names`` are included, or every variable if it is ``None``.
    """
    by_variable: dict[str, list[Any]] = {}
    fast_cache = getattr(simulation, "_fast_cache", None) or {}
    for key, array in fast_cache.items():
        variable_name = key[0]
        if variable_names is None or variable_name in variable_names:
            by_variable.setdefault(variable_name, []).append(array)
    return by_variable


def _add_fast_cache_bytes(
    usage: dict, counter: _ByteCounter, arrays: Iterable[Any]
) -> None:
    """Add to a holder's ``usage`` the memory only its cached ``arrays`` hold.

    ``arrays`` are the variable's arrays in the simulation's ``_fast_cache``;
    the memory counted is memory no block counted before holds, and it is
    added to both ``fast_cache_nb_bytes`` and ``total_nb_bytes``. The fast
    cache normally holds the stored arrays themselves, which add nothing. The
    default value a variable gets when a calculation of it starts while
    ``max_spiral_loops`` or more calculations of it for other periods, earlier
    or later, are still running in the same branch (a ``SpiralError``) is kept
    there without being stored.
    """
    nb_bytes = counter.count_new(arrays)
    usage["fast_cache_nb_bytes"] += nb_bytes
    usage["total_nb_bytes"] += nb_bytes
