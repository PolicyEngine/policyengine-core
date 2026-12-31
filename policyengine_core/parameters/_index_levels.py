"""The levels of the index that a growth rule reads, by the date a value starts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core.parameters._reform_record import held_values
from policyengine_core.parameters._uprating_rule import (
    FIRST_OF_JANUARY,
    IndexReading,
    ReadingDay,
    period_date,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.parameters.parameter import Parameter


class OwnDates:
    """The index's levels when a value starts on each of the index's own dates."""

    def __init__(self, index: Parameter) -> None:
        self.index = index

    def start_of(self, period: int | str | None) -> str:
        return period_date(period)

    def read_on(self, date: str) -> str:
        return date

    def level(self, date: str) -> float | None:
        return self.index(self.read_on(date))

    def after(self, date: str) -> Iterator[tuple[str, float | None]]:
        for entry in reversed(held_values(self.index)):
            if entry.instant_str > date:
                yield entry.instant_str, entry.value


class YearlyDates:
    """The index's levels when a value starts on one day of each year."""

    def __init__(
        self, reading: IndexReading, read: ReadingDay, index: Parameter
    ) -> None:
        self.index = index
        self.years_before = read.years_before
        self.reading_day = f"{read.month:02}-{read.day:02}"
        month, day = reading.values_start or FIRST_OF_JANUARY
        self.start_day = f"{month:02}-{day:02}"
        values = held_values(index)
        last_date = values[0].instant_str if values else "0000"
        self.last_year = int(last_date[:4])
        if reading.values_start is not None:
            self.last_year += read.years_before - (self.reading_day > last_date[5:])

    def start_of(self, period: int | str | None) -> str:
        if str(period).isdecimal():
            return f"{int(str(period)):04}-{self.start_day}"
        return period_date(period)

    def read_on(self, date: str) -> str:
        return self._reading_date(self._year_in_force(date))

    def level(self, date: str) -> float | None:
        return self.index(self.read_on(date))

    def after(self, date: str) -> Iterator[tuple[str, float | None]]:
        for year in range(self._year_in_force(date) + 1, self.last_year + 1):
            level = self.index(self._reading_date(year))
            yield f"{year:04}-{self.start_day}", level

    def _year_in_force(self, date: str) -> int:
        return int(date[:4]) - (date[5:] < self.start_day)

    def _reading_date(self, year: int) -> str:
        return f"{year - self.years_before:04}-{self.reading_day}"


IndexLevels = OwnDates | YearlyDates
"""The levels of an index that a rule reads."""


def index_levels(reading: IndexReading, index: Parameter) -> IndexLevels:
    """Return the levels of ``index`` as ``reading`` reads them."""
    if reading.read is None:
        return OwnDates(index)
    return YearlyDates(reading, reading.read, index)
