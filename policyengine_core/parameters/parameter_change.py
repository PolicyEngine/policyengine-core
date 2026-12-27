"""The ``ParameterChange`` class: one value a reform gives a parameter."""

from __future__ import annotations

import datetime
import re
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._uprating_rule import UpratingRule

ALL_TIME_START = "0000-01-01"
"""The start of a change that applies from before any other date."""

_FULL_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _check_full_date(path: str, label: str, date: object) -> None:
    """Raise ``ValueError`` unless ``date`` is a day written ``YYYY-MM-DD``."""
    if date == ALL_TIME_START:
        return
    if isinstance(date, str) and _FULL_DATE.fullmatch(date):
        try:
            datetime.date.fromisoformat(date)
        except ValueError as error:
            message = f"The {label} of the change to '{path}', '{date}', is no date."
            raise ValueError(message) from error
        return
    message = (
        f"The {label} of the change to '{path}' must be a full date, "
        f"'YYYY-MM-DD'. Got: {date!r}."
    )
    raise ValueError(message)


@dataclass(frozen=True)
class ParameterChange:
    """One value a reform gives a parameter, from one date to another.

    Attributes:
        path: The parameter's path in the tree, such as ``gov.tax.rate`` or
            ``gov.tax.scale[1].threshold``.
        start: The first day the value applies, ``YYYY-MM-DD``. ``0000-01-01``
            is before every other date.
        end: The last day it applies, or ``None`` for no end date. With no end
            date, the value stays as it is on every later day.
        value: The value.
        indexing: How the value grows after its first year. Core doesn't read this yet.

    Raises ``ValueError`` when the path is empty, a date isn't a full date, or
    the end is before the start.

    """

    path: str
    start: str
    end: str | None = None
    _: KW_ONLY
    value: object
    indexing: UpratingRule | None = None

    def __post_init__(self) -> None:
        """Check the path and the dates."""
        if not isinstance(self.path, str) or not self.path:
            message = f"A change needs a parameter's path. Got: {self.path!r}."
            raise ValueError(message)
        _check_full_date(self.path, "start", self.start)
        if self.end is None:
            return
        _check_full_date(self.path, "end", self.end)
        if self.end < self.start:
            message = (
                f"Range {self.path}[{self.start}.{self.end}] ends before it starts."
            )
            raise ValueError(message)
