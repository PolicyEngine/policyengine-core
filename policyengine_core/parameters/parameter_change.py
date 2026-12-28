"""The ``ParameterChange`` class: one value a reform gives a parameter."""

from __future__ import annotations

import datetime
import re
from dataclasses import KW_ONLY, dataclass, field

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
        value: The value, or for an indexed one the amount it grows from. That is also
            its value on ``start``, unless its base states a first year of growth
            that has started by then.
        indexing: How the value grows after its first year, until ``end``, or
            ``None`` for a value that stays as it is. Core calculates the later
            values when it applies the change. See "Indexed reform values" in the
            parameters guide.

    Raises ``ValueError`` when the path is empty, a date isn't a full date, the
    end is before the start, or an indexed value has no start date, and
    ``TypeError`` when ``indexing`` isn't an ``UpratingRule``.

    """

    path: str
    start: str
    end: str | None = None
    _: KW_ONLY
    value: object
    indexing: UpratingRule | None = None
    _indexed_values: tuple[tuple[str, float], ...] = field(
        default=(), repr=False, compare=False
    )
    """The later values that ``indexing`` gives, by date, once a tree has given them."""

    def __post_init__(self) -> None:
        """Check the path, the dates and the indexing."""
        if not isinstance(self.path, str) or not self.path:
            message = f"A change needs a parameter's path. Got: {self.path!r}."
            raise ValueError(message)
        _check_full_date(self.path, "start", self.start)
        if self.indexing is not None:
            if not isinstance(self.indexing, UpratingRule):
                message = (
                    f"The indexing of the change to '{self.path}' must be an "
                    "UpratingRule; UpratingRule.from_dict reads one from a "
                    f"dictionary. Got: {self.indexing!r}."
                )
                raise TypeError(message)
            if self.start == ALL_TIME_START:
                message = (
                    f"The change to '{self.path}' applies from before every date, so "
                    "it has no first year to index from. Give it a start date."
                )
                raise ValueError(message)
        if self.end is None:
            return
        _check_full_date(self.path, "end", self.end)
        if self.end < self.start:
            message = (
                f"Range {self.path}[{self.start}.{self.end}] ends before it starts."
            )
            raise ValueError(message)


def indexed_values_of(change: ParameterChange) -> tuple[tuple[str, float], ...]:
    """Return the later values that a tree gave an indexed change, by date."""
    return vars(change)["_indexed_values"]
