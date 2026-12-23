"""The value ``Holder._set`` reports to the dependency recorder after storing it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, eq=False)
class StoredValue:
    """``value``, kept for ``period`` under ``branch_name``.

    ``previous`` is what was stored under the same key before, if anything,
    and ``is_input`` says whether the value is an input.
    """

    period: Any
    branch_name: str
    value: Any
    previous: Any
    is_input: bool
