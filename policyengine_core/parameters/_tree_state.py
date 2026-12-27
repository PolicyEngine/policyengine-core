"""The version of a parameter tree, which every change to the tree raises.

Each tree has one :class:`TreeState`. A member of the tree (a node, scale,
bracket or parameter) refers to it from the ``_tree_state`` slot, which
``AtInstantLike`` declares. A slot, unlike an entry of ``__dict__``, isn't
copied by code that copies a member's ``__dict__``, as country packages do, so
such a copy starts without a state and gets its own tree's.

A member gets the state when it is first read or changed. Reading a node hands
its state to the members directly below it, so a change below a cached node
always reaches the state the node was made under, even where a ``parent`` link
is missing.

Two trees can share members: a shallow copy of a node that was deep copied
with the original has the same children, whose ``parent`` is only one of the
two. The members' own state then raises the version of each state they were
read under.
"""

from __future__ import annotations

import contextlib
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from policyengine_core.parameters.at_instant_like import AtInstantLike

_SLOT = "_tree_state"
"""The slot a member refers to its tree's state from."""

_MOST_LEVELS = 1000
"""How many ``parent`` links are followed, so that links in a circle end."""


class TreeState:
    """What the members of one parameter tree share: the tree's version."""

    __slots__ = ("__weakref__", "_read_by", "version")

    def __init__(self) -> None:
        """Start at version 0."""
        self.version = 0
        # The states of other trees whose nodes read members of this one, by
        # ``id``. Weak, so that a tree no longer used isn't kept for this one.
        self._read_by: dict[int, weakref.ref[TreeState]] = {}

    def __reduce__(self) -> tuple[Callable[[int], TreeState], tuple[int]]:
        """Deep copy or pickle the version alone: no other tree reads the copy's."""
        return _state_at, (self.version,)

    def raise_with_this(self, reader: TreeState) -> None:
        """Raise ``reader``'s version too, whenever this one is raised."""
        known = self._read_by.get(id(reader))
        if known is None or known() is not reader:
            self._read_by[id(reader)] = weakref.ref(reader)

    @property
    def has_readers(self) -> bool:
        """Whether another tree's version is raised with this one."""
        return bool(self._read_by)

    def readers(self) -> list[TreeState]:
        """Return the states that are raised with this one."""
        # Listed in one step, as a read in another thread can add to them.
        known = [reference() for reference in list(self._read_by.values())]
        return [reader for reader in known if reader is not None]


def _state_at(version: int) -> TreeState:
    """Return the state of a copied tree, which starts at ``version``."""
    state = TreeState()
    state.version = version
    return state


def _raise_versions(states: Iterable[TreeState]) -> None:
    """Add one to the version of each state, and of those raised with it, once."""
    pending = list(states)
    if len(pending) == 1 and not pending[0].has_readers:
        pending[0].version += 1
        return
    raised: set[int] = set()
    while pending:
        state = pending.pop()
        if id(state) in raised:
            continue
        raised.add(id(state))
        state.version += 1
        pending.extend(state.readers())


def _state_or_none(member: object) -> TreeState | None:
    """Return the state ``member`` refers to, or ``None`` if it has none yet."""
    return getattr(member, _SLOT, None)


def _refer(member: object, state: TreeState) -> None:
    # An object put among the children that isn't a parameter may refuse
    # attributes; nothing is cached for it.
    with contextlib.suppress(AttributeError):
        setattr(member, _SLOT, state)


def _member_and_those_above(member: AtInstantLike) -> Iterator[AtInstantLike]:
    """Yield ``member`` and what its ``parent`` links lead to, each once."""
    seen: set[int] = set()
    above: AtInstantLike | None = member
    while above is not None and id(above) not in seen:
        seen.add(id(above))
        yield above
        above = getattr(above, "parent", None)


def top_of_tree(member: AtInstantLike) -> AtInstantLike:
    """Return the last member that ``member``'s ``parent`` links lead to."""
    top = member
    for _ in range(_MOST_LEVELS):
        above = getattr(top, "parent", None)
        if above is None:
            break
        top = above
    return top


def record_change(member: AtInstantLike) -> None:
    """Mark ``member`` and what is above it as modified, and raise the version.

    One walk up the ``parent`` links, as each ``Parameter.update`` makes it. A
    tree nothing has read yet gets a state, so that it counts the change too.
    """
    states: list[TreeState] = []
    changed = member
    for _ in range(_MOST_LEVELS):
        if not getattr(changed, "modified", False):
            changed.modified = True
        state = getattr(changed, _SLOT, None)
        if state is not None and state not in states:
            states.append(state)
        above = getattr(changed, "parent", None)
        if above is None:
            if state is None:
                states.append(tree_state(changed))
            break
        changed = above
    _raise_versions(states)


def tree_state(member: AtInstantLike) -> TreeState:
    """Return the state of the tree ``member`` is in, making it if there is none."""
    state = _state_or_none(member)
    if state is not None:
        return state
    without_state = []
    for ancestor in _member_and_those_above(member):
        state = _state_or_none(ancestor)
        if state is not None:
            break
        without_state.append(ancestor)
    if state is None:
        state = TreeState()
    for ancestor in without_state:
        _refer(ancestor, state)
    return state


def raise_tree_version(member: AtInstantLike) -> None:
    """Add one to the version of the tree ``member`` is in, after a change to it.

    Where the ``parent`` links lead through members of more than one tree, each
    tree's version is raised. A tree nothing has read has no state, and needs
    none: nothing is cached from it.
    """
    states: list[TreeState] = []
    above: AtInstantLike | None = member
    for _ in range(_MOST_LEVELS):
        if above is None:
            break
        state = getattr(above, _SLOT, None)
        if state is not None:
            states.append(state)
        above = getattr(above, "parent", None)
    if states:
        _raise_versions(states)


def raise_every_version(roots: Iterable[AtInstantLike | None]) -> None:
    """Add one to the version of each tree that ``roots``, or a member below, is in.

    For a change that may have been made anywhere in the trees without raising
    a version.
    """
    pending = [root for root in roots if root is not None]
    states = list(map(tree_state, pending))
    seen: set[int] = set()
    while pending:
        member = pending.pop()
        if id(member) in seen:
            continue
        seen.add(id(member))
        state = _state_or_none(member)
        if state is not None:
            states.append(state)
        pending.extend(members_directly_below(member))
    _raise_versions(states)


def raise_own_tree_version(member: object) -> None:
    """Add one to the version of the state ``member`` itself refers to, if any.

    For a change made by assigning an attribute. Unlike
    :func:`raise_tree_version`, it doesn't follow the ``parent`` link: a copy
    made by copying a member's ``__dict__`` still has the original's link while
    its attributes are assigned, and the original hasn't changed.
    """
    state = _state_or_none(member)
    if state is not None:
        _raise_versions([state])


def hand_state_down(members: Iterable[AtInstantLike], reader: AtInstantLike) -> None:
    """Let the ``members`` that ``reader`` reads refer to its tree's state.

    A member whose ``parent`` is in another tree, as where two trees share
    part of their members, refers to that tree's state, which from then on
    raises the reader's version with its own. A member that another tree read
    before, as one that was moved from it, still raises that tree's version.
    """
    state = tree_state(reader)
    for member in members:
        parent = getattr(member, "parent", None)
        if parent is None or parent is reader:
            earlier_state = _state_or_none(member)
            if earlier_state is not state:
                if earlier_state is not None:
                    state.raise_with_this(earlier_state)
                _refer(member, state)
        elif (own_state := tree_state(member)) is not state:
            own_state.raise_with_this(state)


def members_directly_below(member: object) -> list[Any]:
    """Return a node's children, a scale's brackets, or nothing for a parameter."""
    attributes = getattr(member, "__dict__", {})
    children = attributes.get("children")
    if isinstance(children, dict):
        return list(children.values())
    brackets = attributes.get("brackets")
    return list(brackets) if isinstance(brackets, list) else []
