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

from .at_instant_like import AtInstantLike
from .config import COMMON_KEYS
from .helpers import _compose_name, _validate_parameter
from .parameter_at_instant import ParameterAtInstant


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
        values_list: List of the values, in reverse chronological order.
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
        self.values_list: list[ParameterAtInstant] = values_list

        self.modified: bool = False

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

    def clone(self) -> Self:
        """Copy this parameter and its values, with no parent.

        See ``ParameterNode.clone``.
        """
        clone = empty_clone(self)
        clone.__dict__ = self.__dict__.copy()
        clone.parent = None

        # Own dict, shared values: see ParameterAtInstant.clone.
        clone.metadata = copy.copy(self.metadata)
        clone.values_list = [
            parameter_at_instant.clone() for parameter_at_instant in self.values_list
        ]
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
        """
        start_str, stop_str = _update_bounds(period, start, stop)

        old_values = self.values_list
        new_values = []
        n = len(old_values)
        i = 0

        # Future intervals : not affected
        if stop_str and not remove_after:
            while (i < n) and (old_values[i].instant_str >= stop_str):
                new_values.append(old_values[i])
                i += 1

        # Right-overlapped interval
        if stop_str:
            if new_values and (stop_str == new_values[-1].instant_str):
                pass  # such interval is empty
            elif not remove_after:
                new_values.append(self._restored_value(old_values, i, stop_str))

        # Insert new interval
        value_name = _compose_name(self.name, item_name=start_str)
        new_interval = ParameterAtInstant(value_name, start_str, data={"value": value})
        new_values.append(new_interval)

        # Remove covered intervals
        while (i < n) and (old_values[i].instant_str >= start_str):
            i += 1

        # Past intervals : not affected
        while i < n:
            new_values.append(old_values[i])
            i += 1

        self.values_list = new_values

        # A parameter cloned on its own has no parent (see ``clone``).
        if getattr(self, "parent", None) is not None:
            self.parent.clear_parent_cache()

        self.mark_as_modified()

        return self

    def _restored_value(
        self, old_values: list[ParameterAtInstant], index: int, stop_str: str
    ) -> ParameterAtInstant:
        """Return the value that ``update`` restores from the day after its change.

        That is the old value at ``index``, the one in effect on that day, or
        None when no old value starts before then.
        """
        overlapped_value = old_values[index].value if index < len(old_values) else None
        value_name = _compose_name(self.name, item_name=stop_str)
        return ParameterAtInstant(
            value_name, stop_str, data={"value": overlapped_value}
        )

    def mark_as_modified(self) -> None:
        """Set ``modified`` on this parameter and on each node above it.

        Each ``ParameterNode`` above, brackets included, also adds one to its
        ``_change_count``; a ``ParameterScale`` in the chain has no count.
        """
        self.modified = True
        if getattr(self, "parent", None) is not None:
            self.parent.mark_as_modified()

    def get_descendants(self) -> Iterator[Never]:
        """Return an empty iterator: a parameter has no descendants."""
        return iter(())

    def _get_at_instant(self, instant: str) -> float | None:
        for value_at_instant in self.values_list:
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
