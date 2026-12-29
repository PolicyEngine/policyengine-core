"""The ``ParameterNodeAtInstant`` class: a parameter node's values at one instant.

A node at instant gets each child's value from its parameter node the first time
the child is read, holding a lock that all threads share.
"""

import os
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from policyengine_core import _text_helpers, parameters, periods
from policyengine_core.errors import ParameterNotFoundError

if TYPE_CHECKING:
    from policyengine_core.parameters._tree_state import TreeState
    from policyengine_core.parameters.parameter_node import ParameterNode

from policyengine_core.parameters.parameter_paths import (
    OldNamesAtInstant,
    RemovedParameterError,
)
from policyengine_core.parameters.vectorial_parameter_node_at_instant import (
    VectorialParameterNodeAtInstant,
)

# The one instance attribute a node keeps for itself; a parameter of this
# name is rejected.
_STATE = "_ParameterNodeAtInstant__state"
# Attributes a node sets on itself, which a child of the same name shadows.
_OWN_NAMES = frozenset({"_name", "_instant_str", "_children", "_vectorial_node"})
_MISSING = object()
# What only a node held by its parameter tree knows.
_LEFT_OUT_OF_COPIES = frozenset({"made_from", "read_law"})


@dataclass
class _ResolutionState:
    """The lock held while a child is resolved for the first time.

    It is held so that concurrent readers never see a half-resolved node or
    resolve one child twice. Reads of a resolved child never take it.
    Reentrant because resolving a child can build that child's own node.
    """

    lock: threading.RLock = field(default_factory=threading.RLock)


_resolution_state = _ResolutionState()


def _replace_resolution_lock() -> None:
    """Give a forked process a lock that no thread holds.

    A thread that held the lock when another thread forked does not exist in the
    forked process, so nothing there would release it, and the first resolution
    would wait for ever.
    """
    _resolution_state.lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_replace_resolution_lock)


def _copied_state(instance: object) -> dict | tuple[dict | None, dict] | None:
    """Return what ``object.__getstate__`` gives, with the instance dictionary copied.

    That is a ``dict``, ``None`` when it is empty, or a ``(dict, slots)`` pair for
    an instance with ``__slots__``.

    Reads change the dictionaries of parameter nodes and nodes at instant, so
    copying or pickling a dictionary itself would fail if another thread read
    meanwhile. Copying a ``dict`` is a single step for other threads.
    """
    state = object.__getstate__(instance)
    if isinstance(state, tuple):
        attributes, slots = state
        return (None if attributes is None else dict(attributes), slots)
    return None if state is None else dict(state)


# Instant strings that ``periods.instant`` has accepted.
_DATES = set()


def _is_date(instant_str: object) -> bool:
    if not isinstance(instant_str, str):
        return False
    if instant_str in _DATES:
        return True
    try:
        # As a scale's build reads it: ``str`` checks that the day exists.
        str(periods.instant(instant_str))
    except ValueError:
        return False
    _DATES.add(instant_str)
    return True


class _LazyChildren:
    """What a node at instant knows about its children.

    A shallow copy of the node shares it, as copies of a node that built every
    child up front shared their ``_children`` mapping.
    """

    __slots__ = (
        "absent",
        "added",
        "children",
        "instant",
        "made_from",
        "old_names",
        "read_law",
        "resolved",
        "source",
    )

    def __init__(
        self, instant: str, source: dict, old_names: OldNamesAtInstant | None = None
    ) -> None:
        self.instant = instant
        # The old names the country declares in this folder; None if it has none.
        self.old_names = old_names
        # The state of the tree the node was read from, and its version then.
        self.made_from: tuple[TreeState, int] | None = None
        # Gives the law's parameters, for the deprecated ``baseline``.
        self.read_law: Callable[..., ParameterNode | None] | None = None
        # Each child's parameter node as at construction, in order; None once
        # every child is resolved.
        self.source = source
        # Children resolved from ``source`` so far.
        self.resolved = {}
        # Children of ``source`` with no value at the instant.
        self.absent = set()
        # Children given with ``add_child``, in call order.
        self.added = {}
        # Every child in order, once all of ``source`` is resolved.
        self.children = None

    def __getstate__(self) -> dict:
        # Only a deep copy or a pickle copies this state; a shallow copy of
        # the node shares it. Either is a snapshot, as when every child was
        # built up front: resolving every child first lets go of ``source``,
        # whose parameter nodes would bring the whole tree, through their
        # parents, into the copy. Once every child is resolved, reads no
        # longer change these containers (only ``add_child`` does), so they
        # are given as they are and keep their identities. Pickle protocols 0
        # and 1 also refuse a class with ``__slots__`` that does not define
        # this.
        with _resolution_state.lock:
            _resolve_remaining(self)
            return {
                name: getattr(self, name)
                for name in self.__slots__
                if name not in _LEFT_OUT_OF_COPIES
            }

    def __setstate__(self, state: dict | tuple[None, dict]) -> None:
        if isinstance(state, tuple):
            # ``(None, slots)``, as ``object.__getstate__`` gives for a class
            # with ``__slots__``.
            state = state[1]
        # A version of core without old names pickled none.
        self.old_names = None
        self.made_from = None
        self.read_law = None
        for name in self.__slots__:
            if name in state:
                setattr(self, name, state[name])


class ParameterNodeAtInstant:
    """Parameter node of the legislation, at a given instant.

    Children resolve on first read and are kept from then on. Building every
    descendant up front made each instant a model is asked about cost a copy of
    the whole parameter tree (16 to 33 MB and several seconds per instant for
    policyengine-us), which every tax-benefit system then kept for its
    lifetime. Which children a node has, and in what order, is fixed when it is
    built. A child's value is taken when the child is first read, so a node
    held across an in-place change to its parameters reads the changed value
    for a child it has not read yet; once read (including found to have no
    value), a child keeps what that read found.

    A child that fails to build at the instant (a scale that refuses its
    brackets, say) fails when it is read, not when the node is built, so the
    node's other children can be read. A deep copy or pickle of the node
    builds every child, so it fails then too.

    Several threads can read a node, and copy or pickle it while others read.
    A deep copy or pickle of a node resolves every child first, so it holds
    the same values as when every child was built up front, and no parameter
    nodes. Its pickle holds this version's lazy state, which earlier versions
    of core can't load. At an instant that is not a date, and in a subclass,
    every child is built up front, as before.

    An old name that the country declares for a renamed parameter gives that
    parameter's value, by attribute or by item. It is not one of the node's
    children, so iterating over the node, its ``repr`` and a read by an array of
    names leave it out. A removed name raises ``RemovedParameterError``.
    """

    def __init__(self, name: str, node: "ParameterNode", instant_str: str) -> None:
        """Set up the node to read the children of ``node`` at ``instant_str``.

        Each child's value is taken from ``node`` the first time the child is read,
        except a child whose name is also an attribute of this node or its class,
        which is taken now. In a subclass, or at an instant that is not a date, every
        child is taken now. Raises
        ``ValueError`` when a child of ``node`` is named
        ``_ParameterNodeAtInstant__state``.

        :param name: Name of the node.
        :param node: Original :any:`ParameterNode` instance.
        :param instant_str: A date in the format `YYYY-MM-DD`.
        """
        # The "technical" attributes are hidden, so that the node children can be easily
        # browsed with auto-completion without pollution
        self._name = name
        self._instant_str = instant_str
        source = dict(node.children.items())
        if _STATE in source:
            msg = f"{_STATE!r} cannot name a parameter."
            raise ValueError(msg)
        state = _LazyChildren(
            instant_str, source, OldNamesAtInstant.of(node, instant_str)
        )
        self.__dict__[_STATE] = state
        cls = type(self)
        if cls is not ParameterNodeAtInstant:
            # A subclass gets the up-front build, as before: its add_child
            # sees every child, every child is an attribute before its own
            # ``__getattr__`` or ``__getitem__`` runs, and ``_children`` is
            # also the mapping items are read from.
            children = {}
            with _resolution_state.lock:
                state.source = None
                state.children = children
            self.__dict__["_children"] = children
            for child_name, child in source.items():
                child_at_instant: Any = child._get_at_instant(instant_str)
                if child_at_instant is not None:
                    self.add_child(child_name, child_at_instant)
            return
        for child_name in source:
            # A child whose name the node itself answers to shadows it, as
            # when every child was set here.
            if child_name in _OWN_NAMES or hasattr(cls, child_name):
                child_at_instant = _resolve(state, child_name)
                if child_at_instant is not _MISSING:
                    setattr(self, child_name, child_at_instant)
        if not _is_date(instant_str):
            # Built up front, a node at an instant that is not a date (such as
            # ``parameters(None)``, which reads "None") failed on the first
            # scale below it, and nothing was cached. Building it up front
            # still does that, and otherwise holds what that build held.
            _resolve_remaining(state)

    def add_child(
        self, child_name: str, child_at_instant: "ParameterNodeAtInstant"
    ) -> None:
        """Add ``child_at_instant`` as the child named ``child_name``.

        It is set as an attribute and listed among the children, and item access
        (``node[child_name]``) returns it in place of a child of that name from the
        parameters. Raises ``ValueError`` for the name
        ``_ParameterNodeAtInstant__state``.
        """
        if child_name == _STATE:
            msg = f"{_STATE!r} cannot name a parameter."
            raise ValueError(msg)
        state = self.__dict__[_STATE]
        with _resolution_state.lock:
            state.added[child_name] = child_at_instant
            if state.children is not None:
                state.children[child_name] = child_at_instant
        setattr(self, child_name, child_at_instant)

    def __getattr__(self, key: str) -> Any:  # noqa: ANN401  # child node, scale or YAML value
        """Return the child named ``key``, reading it from the parameters if needed.

        For ``_children``, reads every child and returns them by name. An old
        name gives its current parameter's value. Raises
        ``ParameterNotFoundError`` when the node has no child ``key`` with a value
        at the instant, and ``AttributeError`` while a copy or pickle is restoring
        the instance.
        """
        # Reached only for a name that is not an instance attribute: a child
        # not read yet by this instance, ``_children`` before it is set, or a
        # name this node does not have.
        state = self.__dict__.get(_STATE)
        if state is None or key == "_name":
            # An instance still being rebuilt by copy or pickle.
            raise AttributeError(key)
        if key == "_children":
            return _materialise(self, state)
        child_at_instant = _resolve(state, key)
        if child_at_instant is not _MISSING:
            # Attributes hold what the parameters give; ``add_child`` on
            # another copy changes only that copy's attribute, as before.
            self.__dict__.setdefault(key, child_at_instant)
            return child_at_instant
        old_name = None if state.old_names is None else state.old_names.read(key)
        if old_name is not None and old_name[1] is not None:
            # Not kept as an attribute: see ``OldNamesAtInstant``.
            return old_name[1]
        if key == "baseline" and state.read_law is not None:
            law = state.read_law(stacklevel=3)
            if law is not None:
                return law.get_at_instant(self._instant_str)
        # A root node has no name: the error names the child alone.
        param_name = f"{self._name}[{key}]" if self._name else key
        raise ParameterNotFoundError(param_name, self._instant_str)

    def __dir__(self) -> list[str]:
        """Return the node's attribute names and its children's names."""
        children = self._children
        names = set(super().__dir__()) | set(map(str, children))
        names.discard(_STATE)
        return list(names)

    def __getstate__(self) -> dict | tuple[dict | None, dict] | None:
        """Return the state to copy or pickle, as ``_copied_state`` gives it."""
        # Reads resolve children into ``__dict__``: see ``_copied_state``.
        return _copied_state(self)

    def __setstate__(self, state: dict | tuple[dict | None, dict] | None) -> None:
        """Restore the instance's state from a copy or pickle.

        A state from a version that built every child up front has no record of
        which children were read; it gets one that lists each of its ``_children``
        as read.
        """
        if isinstance(state, tuple):
            state, slots = state
            for slot_name, value in slots.items():
                setattr(self, slot_name, value)
        state = state or {}
        self.__dict__.update(state)
        if _STATE not in state:
            # Pickled when every child was built up front, all in ``_children``.
            children = state.get("_children")
            if children is None:
                children = self.__dict__["_children"] = {}
            lazy = _LazyChildren(state.get("_instant_str"), None)
            lazy.children = children
            lazy.resolved = dict(children)
            self.__dict__[_STATE] = lazy

    def __getitem__(
        self, key: str
    ) -> Union["ParameterNodeAtInstant", VectorialParameterNodeAtInstant]:
        """Return the child named ``key``, or the children an array of keys selects.

        An array of keys indexes a ``VectorialParameterNodeAtInstant`` built from
        this node the first time, then cached.
        A child given with ``add_child`` comes before one from the parameters. An
        old name gives its current parameter's value.
        Raises ``KeyError`` when the node has no child ``key`` with a value at the
        instant. An array holding a key that names no child raises
        ``ParameterNotFoundError``, an ``AttributeError``, not ``KeyError``.
        """
        # If fancy indexing is used, cast to a vectorial node
        # Convert pandas arrays (e.g., StringArray from pandas 3) to numpy
        # before checking, since StringArray has __array__ but is not hashable
        if hasattr(key, "__array__") and not isinstance(key, np.ndarray):
            key = np.asarray(key)
        if isinstance(key, np.ndarray):
            # Cache the vectorial node to avoid rebuilding the recarray on
            # every call -- build_from_node is expensive (walks the full
            # parameter subtree each time).
            try:
                vectorial = self._vectorial_node
            except AttributeError:
                vectorial = parameters.VectorialParameterNodeAtInstant.build_from_node(
                    self
                )
                self._vectorial_node = vectorial
            return vectorial[key]
        state = self.__dict__[_STATE]
        children = state.children
        child_at_instant: Any
        if children is not None:
            # Every child is resolved: the items are ``_children``'s.
            child_at_instant = children.get(key, _MISSING)
        else:
            child_at_instant = state.added.get(key, _MISSING)
            if child_at_instant is _MISSING:
                child_at_instant = state.resolved.get(key, _MISSING)
                if child_at_instant is _MISSING:
                    child_at_instant = _resolve(state, key)
        if child_at_instant is not _MISSING:
            return child_at_instant
        if state.old_names is not None and isinstance(key, str):
            old_name = state.old_names.read(key)
            if old_name is not None and old_name[1] is not None:
                return old_name[1]
        raise KeyError(key)

    def __iter__(self) -> Iterator:
        """Return an iterator over the children's names, reading every child first."""
        return iter(self._children)

    def __repr__(self) -> str:
        """Return each child's name, followed by its indented representation."""
        return os.linesep.join(
            [
                os.linesep.join(["{}:", "{}"]).format(
                    name, _text_helpers.indent(repr(value))
                )
                for name, value in self._children.items()
            ]
        )


def old_name_path(node_at_instant: ParameterNodeAtInstant, name: str) -> str | None:
    """Return the current path of the parameter that the old name ``name`` reads.

    ``None`` for any other name, a removed one included, and for a traced view of
    a node, which records the path itself.
    """
    state = node_at_instant.__dict__.get(_STATE)
    old_names = None if state is None else state.old_names
    if old_names is None:
        return None
    try:
        old_name = old_names.read(name)
    except RemovedParameterError:
        return None
    return None if old_name is None else old_name[0]


def record_tree_version(
    node_at_instant: ParameterNodeAtInstant,
    tree: "TreeState",
    version: int,
    read_law: "Callable[..., ParameterNode | None] | None",
) -> None:
    """Record the state and version of the tree a node at instant was read from.

    ``read_law`` gives the tree's parameters without a reform's changes, or
    ``None`` for a node that isn't the tree's top one.
    """
    state = node_at_instant.__dict__[_STATE]
    state.made_from = (tree, version)
    state.read_law = read_law


def recorded_tree_version(node_at_instant: object) -> "tuple[TreeState, int] | None":
    """Return the tree state and version a node at instant was read from.

    ``None`` for a node that wasn't read from a tree, for a copied or unpickled
    one, and for any other object.
    """
    state = getattr(node_at_instant, "__dict__", {}).get(_STATE)
    return None if state is None else state.made_from


def _resolve(state: _LazyChildren, child_name: str) -> object:
    """Return a child as the parameters give it, resolving it if no read has yet.

    Returns ``_MISSING`` if the node has no such child or it has no value at the
    instant.
    """
    with _resolution_state.lock:
        child_at_instant = state.resolved.get(child_name, _MISSING)
        if child_at_instant is not _MISSING or child_name in state.absent:
            return child_at_instant
        source = state.source
        child = None if source is None else source.get(child_name)
        if child is None:
            return _MISSING
        child_at_instant = child._get_at_instant(state.instant)
        # A read made while resolving (the same thread re-entering) may have
        # recorded this child already; the first recorded result stands.
        if child_name in state.absent:
            return _MISSING
        recorded = state.resolved.get(child_name, _MISSING)
        if recorded is not _MISSING:
            child_at_instant = recorded
        elif child_at_instant is None:
            state.absent.add(child_name)
        else:
            state.resolved[child_name] = child_at_instant
        if state.source is not None and len(state.resolved) + len(state.absent) == len(
            state.source
        ):
            _complete(state)
        return _MISSING if child_at_instant is None else child_at_instant


def _complete(state: _LazyChildren) -> None:
    """Order every child once all of ``source`` is resolved.

    Let go of the parameter nodes. The caller holds ``_resolution_state.lock``.
    """
    resolved, added = state.resolved, state.added
    children = {
        name: added.get(name, resolved[name])
        for name in state.source
        if name in resolved
    }
    for name, child_at_instant in added.items():
        # Added children the parameters do not have (or have no value for)
        # follow, in the order they were added.
        children.setdefault(name, child_at_instant)
    # ``resolved`` stays apart from ``children``: attribute reads return what
    # the parameters give, whatever ``add_child`` or a direct write does to
    # the items.
    state.children = children
    state.source = None
    state.absent = set()


def _resolve_remaining(state: _LazyChildren) -> None:
    """Resolve every child not read yet, and order every child."""
    with _resolution_state.lock:
        if state.children is None:
            for child_name in list(state.source):
                if state.children is not None:
                    break
                _resolve(state, child_name)
            if state.children is None:
                _complete(state)


def _materialise(node_at_instant: ParameterNodeAtInstant, state: _LazyChildren):
    """Resolve every child and set ``_children``."""
    with _resolution_state.lock:
        _resolve_remaining(state)
        children = state.children
    if "_children" not in node_at_instant.__dict__:
        # Unless a child named ``_children`` took the name.
        node_at_instant.__dict__["_children"] = children
    return children
