"""The four parts of a growth rule, and the reading of each from a mapping.

``policyengine_core.parameters.growth`` gives these names to other modules and
calculates the values.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, Protocol, Self

from policyengine_core.parameters._checked_values import (
    instant_of,
    is_real_number,
)

if TYPE_CHECKING:
    from collections.abc import Collection

#: What ``index.parameter`` holds for a reform value that grows as the parameter's own
#: current-law values do.
CURRENT_LAW = "current_law"

#: The month and day an index is read on when neither the rule nor the system says.
FIRST_OF_JANUARY = (1, 1)

#: A year without a 29 February: a day in it is in every year.
_COMMON_YEAR = 2023


def refuse(problem: str) -> NoReturn:
    """Refuse a metadata block; the caller's caller names the parameter and its file."""
    raise ValueError(problem)


def refuse_index_of_zero(index_name: str, date: str) -> NoReturn:
    """Refuse to grow a nonzero amount, because the index is 0 on ``date``.

    No growth is defined from a level of 0. Growth to one gives 0, where an amount
    that grows from the one before then stays, and an infinite amount isn't a number.
    """
    year = date[:4]
    refuse(f"Cannot uprate a nonzero amount: the index {index_name} is 0 in {year}")


def grows_with_an_index(older_form: Mapping[str, Any]) -> bool:
    """Whether a block in an older form names an index.

    ``self``, which ``calculations.grow_at_own_rate`` leaves out, names none: the
    levels are then the parameter's own rate, whose 0 ends its growth at 0.
    """
    return older_form.get("parameter", "self") != "self"


class HasIndexReadingDay(Protocol):
    """A tax-benefit system, as far as growth reads one."""

    index_reading_day: tuple[int, int]
    """The month and day an index is read on when a rule leaves them out."""


class MonthDay(NamedTuple):
    """A day that every year has."""

    month: int
    day: int


@dataclass(frozen=True)
class ReadingDay:
    """The day an index is read on: for year Y, a day of year Y - ``years_before``."""

    month: int | None = None
    day: int | None = None
    years_before: int = 0


@dataclass(frozen=True)
class IndexReading:
    """The ``index`` part: the index, when it is read and when a value starts."""

    parameter: str
    """The index's path, or in a reform value ``current_law``."""

    read: ReadingDay | None = None
    """None gives a value on each of the index's own dates."""

    values_start: MonthDay | None = None
    """
    The day of each year a grown value starts, with ``read``: 1 January when left out.
    """


@dataclass(frozen=True)
class PreviousValue:
    """Each value grows from the last law value, and is rounded on its own."""


@dataclass(frozen=True)
class PreviousRoundedValue:
    """Each value grows from the value before it, as rounded."""


@dataclass(frozen=True)
class Base:
    """Each value grows from the amount at one period."""

    period: int | str | None = None
    """The year or date of the amount. Only a reform value may leave it out."""

    value: float | None = None
    """The amount; left out, the parameter's own value at ``period``."""

    first_year: int | None = None
    """
    The first year grown; left out, growth starts with the first date after the last law
    value.
    """


@dataclass(frozen=True)
class Rounding:
    """The ``rounding`` part: rounding to a multiple of ``interval``."""

    type: str | None = None
    """``nearest``, ``upwards`` or ``downwards``."""

    interval: float | None = None

    halves: str = "up"
    """Where ``nearest`` puts a half: ``up``, or ``even``, to the even multiple."""

    applies_to: str = "amount"
    """``amount``, or ``increase``: the increase over the base amount."""


@dataclass(frozen=True)
class Limits:
    """The ``limits`` part, applied after rounding."""

    minimum: str | None = None
    """``previous_value`` or ``base``: no value is below that amount."""


@dataclass(frozen=True)
class UpratingRule:
    """How a parameter's values, or a reform value, grow with an index."""

    index: IndexReading
    grow_from: PreviousValue | PreviousRoundedValue | Base | None = None
    """
    None when the mapping leaves the part out: a file then grows from the previous
    value, and a reform value from the change itself.
    """

    rounding: Rounding | None = None
    limits: Limits = Limits()

    def __post_init__(self) -> None:
        """Refuse the choices that only growth from a base amount has."""
        if self.grow_from is None or isinstance(self.grow_from, Base):
            return
        if self.rounding is not None and self.rounding.applies_to == "increase":
            refuse("`rounding.applies_to: increase` needs `grow_from.base`")
        if self.limits.minimum == "base":
            refuse("`limits.minimum: base` needs `grow_from.base`")

    @classmethod
    def from_dict(cls, metadata: object) -> Self:
        """Read a rule from a mapping of the four parts.

        A reform value may leave any part out. Without ``index.parameter`` the rule
        grows as current law does.

        Raises:
            ValueError: The mapping has an unknown key or choice, or choices that
                don't go together.

        """
        block = _mapping(
            metadata, "uprating", ("index", "grow_from", "rounding", "limits")
        )
        return cls(
            index=_read_index(block.get("index")),
            grow_from=_read_grow_from(block.get("grow_from")),
            rounding=_read_rounding(block.get("rounding")),
            limits=_read_limits(block.get("limits")),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the mapping that ``from_dict`` reads as this rule."""
        index: dict[str, Any] = {"parameter": self.index.parameter}
        if self.index.read is not None:
            index["read"] = _stated(self.index.read, ReadingDay())
        if self.index.values_start is not None:
            index["values_start"] = self.index.values_start._asdict()
        rule: dict[str, Any] = {"index": index}
        if isinstance(self.grow_from, Base):
            rule["grow_from"] = {"base": _stated(self.grow_from, Base())}
        elif self.grow_from is not None:
            rule["grow_from"] = (
                "previous_value"
                if isinstance(self.grow_from, PreviousValue)
                else "previous_rounded_value"
            )
        if self.rounding is not None:
            rule["rounding"] = _stated(self.rounding, Rounding())
        if self.limits.minimum is not None:
            rule["limits"] = {"minimum": self.limits.minimum}
        return rule

    def with_reading_day(self, reading_day: tuple[int, int]) -> Self:
        """Return the rule with the month and day that ``index.read`` leaves out."""
        read = self.index.read
        if read is None:
            return self
        month = reading_day[0] if read.month is None else read.month
        day = reading_day[1] if read.day is None else read.day
        _check_day_of_every_year(month, day, "index.read")
        read = dataclasses.replace(read, month=month, day=day)
        return dataclasses.replace(
            self, index=dataclasses.replace(self.index, read=read)
        )


def _stated(
    part: ReadingDay | Base | Rounding, defaults: ReadingDay | Base | Rounding
) -> dict[str, Any]:
    """Return the fields of ``part`` that differ from ``defaults``."""
    return {
        name: value
        for name, value in dataclasses.asdict(part).items()
        if value != getattr(defaults, name)
    }


def _mapping(block: object, name: str, keys: Collection[str]) -> Mapping[str, Any]:
    """Return ``block``, a mapping whose keys are all among ``keys``."""
    if not isinstance(block, Mapping):
        refuse(f"`{name}` must be a mapping, not {block!r}")
    unknown_keys = [str(key) for key in block if key not in keys]
    if unknown_keys:
        refuse(
            f"`{name}` takes only "
            + ", ".join(f"`{key}`" for key in keys)
            + ", not "
            + ", ".join(f"`{key}`" for key in unknown_keys)
        )
    return block


def _choice(value: object, name: str, choices: Collection[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        refuse(
            f"`{name}` {value!r} isn't one of "
            + ", ".join(f"`{choice}`" for choice in choices)
        )
    return value


def _whole_number(value: object, name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        refuse(f"`{name}` {value!r} isn't a whole number of {minimum} or more")
    return value


def _check_day_of_every_year(month: int, day: int, name: str) -> None:
    with suppress(ValueError):
        dt.date(_COMMON_YEAR, month, day)
        return
    refuse(f"`{name}` isn't a day of every year: month {month}, day {day}")


def _read_index(block: object) -> IndexReading:
    if block is None:
        return IndexReading(CURRENT_LAW)
    index = _mapping(block, "index", ("parameter", "read", "values_start"))
    parameter = index.get("parameter", CURRENT_LAW)
    if not isinstance(parameter, str) or parameter in ("", "self"):
        refuse(f"`index.parameter` {parameter!r} isn't a parameter's path")
    if "values_start" in index and "read" not in index:
        refuse("`index.values_start` needs `index.read`")
    read = values_start = None
    if "read" in index:
        reading = _mapping(
            index["read"], "index.read", ("month", "day", "years_before")
        )
        read = ReadingDay(
            month=reading.get("month"),
            day=reading.get("day"),
            years_before=_whole_number(
                reading.get("years_before", 0), "index.read.years_before", 0
            ),
        )
        for name, value in (("month", read.month), ("day", read.day)):
            if value is not None:
                _whole_number(value, f"index.read.{name}", 1)
        _check_day_of_every_year(read.month or 1, read.day or 1, "index.read")
    if "values_start" in index:
        start = _mapping(index["values_start"], "index.values_start", ("month", "day"))
        values_start = MonthDay(
            _whole_number(start.get("month"), "index.values_start.month", 1),
            _whole_number(start.get("day"), "index.values_start.day", 1),
        )
        _check_day_of_every_year(*values_start, "index.values_start")
    return IndexReading(parameter, read, values_start)


def _read_grow_from(
    block: object,
) -> PreviousValue | PreviousRoundedValue | Base | None:
    if block is None:
        return None
    if block == "previous_value":
        return PreviousValue()
    if block == "previous_rounded_value":
        return PreviousRoundedValue()
    if not isinstance(block, Mapping) or set(block) != {"base"}:
        refuse(
            f"`grow_from` {block!r} isn't one of `previous_value`, "
            "`previous_rounded_value` and a mapping with only `base`"
        )
    base = _mapping(
        block["base"] or {}, "grow_from.base", ("period", "value", "first_year")
    )
    period, value = base.get("period"), base.get("value")
    if period is not None:
        period_date(period)
        period = period if isinstance(period, int) else str(period)
    if value is not None and not is_real_number(value):
        refuse(f"`grow_from.base.value` {value!r} isn't a finite number")
    first_year = base.get("first_year")
    if first_year is not None:
        _whole_number(first_year, "grow_from.base.first_year", 1)
        if period is not None and int(period_date(period)[:4]) >= first_year:
            refuse(
                f"`grow_from.base.period` {period} isn't before the first year grown, "
                f"`first_year` {first_year}"
            )
    return Base(period, value, first_year)


def period_date(period: object) -> str:
    """Return the date a base period starts: a year's first day, or the date itself."""
    if isinstance(period, (int, str, dt.date)) and not isinstance(period, bool):
        with suppress(AssertionError, OverflowError, ValueError):
            start = instant_of(str(period))
            _ = start.date  # an impossible date, such as 2020-02-30, fails only here
            return str(start)
    refuse(
        f"`grow_from.base.period` {period!r} isn't a year or a date, such as 2025 or "
        "2025-01-01"
    )


def _read_rounding(block: object) -> Rounding | None:
    if block is None:
        return None
    rounding = _mapping(block, "rounding", ("type", "interval", "halves", "applies_to"))
    rounding_type, interval = rounding.get("type"), rounding.get("interval")
    if rounding_type is not None:
        _choice(rounding_type, "rounding.type", ("nearest", "upwards", "downwards"))
    if interval is not None and (not is_real_number(interval) or interval <= 0):
        refuse(f"`rounding.interval` {interval!r} isn't a positive number")
    if "halves" in rounding and rounding_type in ("upwards", "downwards"):
        refuse(f"`rounding.halves` goes with `nearest`, not `{rounding_type}`")
    return Rounding(
        type=rounding_type,
        interval=interval,
        halves=_choice(rounding.get("halves", "up"), "rounding.halves", ("up", "even")),
        applies_to=_choice(
            rounding.get("applies_to", "amount"),
            "rounding.applies_to",
            ("amount", "increase"),
        ),
    )


def _read_limits(block: object) -> Limits:
    if block is None:
        return Limits()
    minimum = _mapping(block, "limits", ("minimum",)).get("minimum")
    if minimum is not None:
        _choice(minimum, "limits.minimum", ("previous_value", "base"))
    return Limits(minimum)
