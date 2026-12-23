"""What the dependency recorder does when a calculation that has no key ends."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.tracers.dependency_recorder import _Frame


def pass_to_caller(caller: _Frame | None, frame: _Frame) -> None:
    """Give ``caller`` what ``frame`` read, stored and changed, if it has a caller.

    The calculation in ``frame`` ended without a stored value of its own, so
    its calling calculation, if any, made those reads, stores and changes.
    """
    if caller is None:
        return
    caller.data.take(frame.data)
    caller.stores_made.extend(frame.stores_made)
    caller.system_changes.extend(frame.system_changes)
