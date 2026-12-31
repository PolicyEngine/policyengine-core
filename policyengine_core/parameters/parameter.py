"""The ``Parameter`` class: the values of one parameter over time."""

import copy
import os
import warnings
from collections.abc import Iterator
from typing import Dict, List, Never, Optional, Self

from policyengine_core.commons.misc import empty_clone
from policyengine_core.errors import ParameterParsingError
from policyengine_core.periods import Instant, Period
from policyengine_core.periods import period as get_period
from policyengine_core.periods.helpers import _instant_from_string

from . import _reform_record
from ._dated_values import NewValue, values_after
from .at_instant_like import AtInstantLike
from .config import COMMON_KEYS
from .helpers import _compose_name, _validate_parameter
from .parameter_at_instant import ParameterAtInstant
from .parameter_change import ParameterChange
from .value_sources import ValueSource


def _history_date(key: str) -> str:
    # The all-time sentinel has no datetime.date representation.
    return key if key == "0000-01-01" else str(_instant_from_string(key))


def _warn_period_bound(bound: str) -> None:
    warnings.warn(
        f"Parameter.update received a Period for {bound}. "
        f"Use period= for the whole period or an instant such as period.{bound}.",
        stacklevel=4,
    )


def _update_bounds(
    period: str | Period | None,
    start: str | Instant | Period | None,
    stop: Instant | Period | None,
) -> tuple[str, str | None]:
    """Return the first date ``update`` changes and the day after its last.

    The first is ``0000-01-01`` when neither ``period`` nor ``start`` gives
    one; the second is None when the change has no end.
    """
    if period is not None:
        if start is not None or stop is not None:
            msg = (
                "Wrong input for 'update' method: use either "
                "'update(period, value = value)' or 'update(start = "
                "start, stop = stop, value = value)'. You cannot both "
                "use 'period' and 'start' or 'stop'."
            )
            raise TypeError(msg)
        if isinstance(period, str):
            period = get_period(period)
        start_str = str(period.start)
        stop = period.stop
    elif isinstance(start, str):
        start_str = _history_date(start)
    elif start is None:
        start_str = "0000-01-01"
    elif isinstance(start, Period):
        _warn_period_bound("start")
        start_str = str(start.start)
    else:
        start_str = str(start)

    if not stop:
        return start_str, None
    if isinstance(stop, Period):
        _warn_period_bound("stop")
        stop = stop.stop
    if stop == Instant((9999, 12, 31)) and isinstance(stop, Instant):
        return start_str, None  # There is no next day to restore the old value.
    return start_str, str(stop.offset(1, "day"))


class Parameter(AtInstantLike):  # noqa: PLW1641  # compared by name and values, so unhashable on purpose
    """A parameter of the legislation.

    Parameters can change over time.

    Attributes:
        values_list: List of the values, in reverse chronological order. Each says
            where it comes from (see :class:`.ValueSource`).
        interpolated: Whether :func:`interpolate_parameters` has filled in this
            parameter's values.


    Args:
        name: Name of the parameter, e.g. "taxes.some_tax.some_param".
        data: Data loaded from a YAML file.
        file_path: File the parameter was loaded from.

    Instantiate a parameter without metadata:

    >>>  Parameter('rate', data = {
            "2015-01-01": 550,
            "2016-01-01": 600
            })

    Instantiate a parameter with metadata:

    >>>  Parameter('rate', data = {
            'description': 'Income tax rate applied on salaries',
            'values': {
                "2015-01-01": {'value': 550, 'metadata': {'reference': 'http://taxes.gov/income_tax/2015'}},
                "2016-01-01": {'value': 600, 'metadata': {'reference': 'http://taxes.gov/income_tax/2016'}}
                }
            })

    """

    # A class default rather than an ``__init__`` assignment, so a subclass that
    # skips ``__init__`` and a tree pickled before this existed can read it.
    interpolated: bool = False

    def __init__(self, name: str, data: dict, file_path: str | None = None) -> None:
        """Read the parameter's values, description, metadata and documentation.

        ``data`` is either a dictionary with a ``values`` key, beside
        ``description``, ``metadata`` and ``documentation``, or a dictionary of
        dates to values. Values marked ``expected`` are skipped. ``values_list``
        gets one :class:`.ParameterAtInstant` per date, newest first. Raises
        ``ParameterParsingError`` when ``data`` or its values are not a dictionary,
        a key is not a date, or a date is given twice.
        """
        self.name: str = name
        self.file_path: str | None = file_path
        _validate_parameter(self, data, data_type=dict)
        self.description: str | None = None
        self.metadata: dict = {}
        self.documentation: str | None = None

        # Normal parameter declaration: the values are declared under the 'values' key:
        # parse the description and metadata.
        if data.get("values"):
            # 'unit' and 'reference' are only listed here for backward compatibility
            self.metadata.update(data.get("metadata", {}))
            _validate_parameter(self, data, allowed_keys=COMMON_KEYS.union({"values"}))
            self.description = data.get("description")

            _validate_parameter(self, data["values"], data_type=dict)
            values = data["values"]

            self.documentation = data.get("documentation")

        else:  # Simplified parameter declaration: only values are provided
            values = data

        history: dict[str, ParameterAtInstant] = {}
        for key, instant_info in values.items():
            try:
                instant_str = _history_date(key)
            except (TypeError, ValueError) as exc:
                msg = (
                    f"Invalid property '{key}' in '{self.name}'. "
                    "Properties must be valid YYYY-MM-DD instants, such "
                    "as 2017-01-15."
                )
                raise ParameterParsingError(
                    msg,
                    file_path,
                ) from exc

            #  Ignore expected values, as they are just metadata
            if instant_info == "expected" or (
                isinstance(instant_info, dict) and instant_info.get("expected")
            ):
                continue

            if instant_str in history:
                message = f"Duplicate instant '{instant_str}' in '{name}'."
                raise ParameterParsingError(message, file_path)
            value_name = _compose_name(name, item_name=instant_str)
            history[instant_str] = ParameterAtInstant(
                value_name,
                instant_str,
                data=instant_info,
                file_path=self.file_path,
                metadata=self.metadata,
            )

        values_list = [history[key] for key in sorted(history, reverse=True)]
        vars(self)["values_list"] = values_list

        self.modified: bool = False

    @property
    def values_list(self) -> list[ParameterAtInstant]:
        """The parameter's dated values, newest first, a reform's included.

        A dated value set in place, or a new one in a list assigned here, counts
        as the law's. One set in place of a value a reform gave, or of a
        calculated one, counts as the reform's until the next dated value, as
        does a new one on a day that a change of the reform covers. A
        list that lacks a date the parameter had replaces everything it held.
        """
        _reform_record.take_own_values(self)
        try:
            return self.__dict__["values_list"]
        except KeyError as error:
            # Named as Python names a missing attribute, for ``hasattr``.
            raise AttributeError(*error.args) from None

    @values_list.setter
    def values_list(self, values: list[ParameterAtInstant]) -> None:
        _reform_record.assign_values(self, values)

    @property
    def stated_values(self) -> list[ParameterAtInstant]:
        """The law's own dated values, newest first.

        They leave out a reform's changes, values calculated from others and
        values copied to earlier dates. Where a country's build step runs again
        after changes, they are the values from before it.
        """
        _reform_record.take_own_values(self)
        return _reform_record.stated_values(self)

    @property
    def reform_values(self) -> tuple[ParameterChange, ...]:
        """The changes a reform made, in the order they were applied.

        Each has the dates the reform gave it. Where two cover the same day,
        the later one applies. Empty when no reform changed the parameter.
        """
        record = _reform_record.record_of(self)
        return () if record is None else record.changes

    @property
    def values_before_steps(self) -> list[ParameterAtInstant]:
        """The dated values from before the build steps that run again after changes.

        These are the steps a country declares with ``runs_again_after_changes``.
        A reform's changes and the values grown after them are included. For a
        parameter those steps left as it was, this is ``values_list`` itself.
        """
        _reform_record.take_own_values(self)
        return _reform_record.values_before_steps(self)

    def __repr__(self) -> str:
        """Return one text line per value, ``<date>: <value>``, newest first.

        A null value prints as ``null``.
        """
        return os.linesep.join(
            [
                "{}: {}".format(
                    value.instant_str,
                    value.value if value.value is not None else "null",
                )
                for value in self.values_list
            ]
        )

    def __eq__(self, other) -> bool:
        """Return whether ``other`` has the same name and the same values."""
        return (self.name == other.name) and (self.values_list == other.values_list)

    def __copy__(self) -> Self:
        """Return a shallow copy, which holds the same list of the same values."""
        # A clone that shares the law's dated values gets its own first. Otherwise
        # each of the two would get others later.
        _reform_record.take_own_values(self)
        return super().__copy__()

    def clone(self) -> Self:
        """Copy this parameter and its values, with no parent.

        See ``ParameterNode.clone``.
        """
        clone = empty_clone(self)
        clone.__dict__ = self.__dict__.copy()
        clone.parent = None

        # Own dict, shared values: see ParameterAtInstant.clone.
        clone.metadata = copy.copy(self.metadata)
        _reform_record.give_own_values(clone)
        return clone

    def update(
        self,
        value: float | list | None = None,
        period: Period | str | None = None,
        start: Instant | str | None = None,
        stop=None,
        remove_after: bool = False,
    ) -> Self:
        """Change the value for a given period.

        Passing a period as `start` or `stop` warns and uses its first or
        last day, respectively.

        :param period: Period where the value is modified. If set, `start` and `stop`
            should be `None`.
        :param start: Start of the period. Instance of `policyengine_core.Instant`. If
            set, `period` should be `None`.
        :param stop: Stop of the period. Instance of `policyengine_core.Instant`. If
            set, `period` should be `None`.
        :param value: New value. If `None`, the parameter is removed from the
            legislation parameters for the given period.
        :param remove_after: If `True`, the value given here becomes the last value in
            the parameter history (uprating will apply on the next interval if only
            `start` given, or after the period if `period` given).

        The value counts as the law's until a reform is applied to the
        parameter's system, and as a reform's from then on (see
        ``reform_values``). With ``remove_after``, it always counts as the law's.
        """
        start_str, stop_str = _update_bounds(period, start, stop)
        is_reform = not remove_after and _reform_record.writes_are_reform(self)
        new_value = NewValue(
            parameter_name=self.name,
            start=start_str,
            day_after=stop_str,
            value=value,
            source=ValueSource.REFORM if is_reform else ValueSource.LAW,
            keeps_later_values=not remove_after,
        )
        values = values_after(self.values_list, new_value)
        if is_reform:
            record = _reform_record.record_of(self)
            _reform_record.write_reform(
                self,
                values,
                self.values_list if record is None else record.without_reform,
                (*(() if record is None else record.changes), *new_value.as_changes()),
                changed_by_steps=record is not None and record.changed_by_steps,
            )
        else:
            _reform_record.write_values(self, values)

        self.mark_as_modified()

        return self

    def get_descendants(self) -> Iterator[Never]:
        """Return an empty iterator: a parameter has no descendants."""
        return iter(())

    def _get_at_instant(self, instant: str) -> float | None:
        for value_at_instant in _reform_record.held_values(self):
            if value_at_instant.instant_str <= instant:
                return value_at_instant.value
        return None

    def relative_change(
        self, start_instant: Instant | str, end_instant: Instant | str
    ) -> float | None:
        """Return the change in value from ``start_instant`` to ``end_instant``.

        The change is relative: ``end / start - 1``. Returns ``None`` when the
        parameter has no value at one of the two instants, or at both. A start
        value of ``0`` raises ``ZeroDivisionError``.
        """
        start_value = self._get_at_instant(_history_date(str(start_instant)))
        end_value = self._get_at_instant(_history_date(str(end_instant)))
        if end_value is None or start_value is None:
            return None
        return end_value / start_value - 1
