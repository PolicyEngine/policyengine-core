"""Core's own functions for calculated parameters.

A parameter names one as ``policyengine_core.parameters.calculations:<name>`` under
``metadata.calculated.function``. Each takes ``CalculationInputs`` and returns the
parameter's values by date.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from policyengine_core.parameters._checked_values import instant_of
from policyengine_core.parameters._todays_uprating_forms import read_rounding
from policyengine_core.parameters.operations._cadence_uprating import (
    construct_uprater_self,
)
from policyengine_core.parameters.operations._last_value_uprating import (
    last_value_entries,
)
from policyengine_core.parameters.parameter import Parameter

if TYPE_CHECKING:
    from policyengine_core.parameters.calculated import CalculationInputs

_ARGUMENTS = frozenset({"from", "to", "interval", "number", "rounding"})
_INTERVALS = ("year", "month", "day")


def grow_at_own_rate(inputs: CalculationInputs) -> dict[str, Any]:
    """Return values that keep growing at the parameter's own last rate.

    The rate is the change over the year up to the last law value. The arguments, all
    optional, are:

    - ``number``: how many values to add, one for each interval; 10 by default.
    - ``interval``: ``year``, ``month`` or ``day``: the time between two values, and
      the time over which the rate is measured; a year by default.
    - ``from`` and ``to``: the dates between which the rate is measured instead. It is
      then the average yearly rate over the whole years between them.
    - ``rounding``: ``type`` and ``interval``, for each value on its own.
    """
    unknown = sorted(set(inputs.arguments) - _ARGUMENTS)
    if unknown:
        message = (
            f"grow_at_own_rate takes no argument named {', '.join(unknown)} (in "
            f"{inputs.path})."
        )
        raise ValueError(message)
    interval = inputs.arguments.get("interval", "year")
    if interval not in _INTERVALS:
        message = f"`interval` {interval!r} isn't one of `year`, `month` and `day`"
        raise ValueError(message)
    _, rounding_problem = read_rounding(inputs.arguments)
    if rounding_problem is not None:
        raise ValueError(rounding_problem)
    last = next((v for v in inputs.own_values if v.value is not None), None)
    if last is None:
        return {}
    arguments = dict(inputs.arguments)
    own_values = {entry.date: entry.value for entry in inputs.own_values}
    own = Parameter(inputs.path, own_values)
    year_before = instant_of(last.date).offset(-1, interval)
    first_date = instant_of(arguments.get("from", year_before))
    # A value of 0 stays 0, whatever it was before.
    if own(arguments.get("to", last.date)) != 0 and own(first_date) is None:
        message = (
            f"{inputs.path} has no value on {first_date}, from which its own rate is "
            "measured"
        )
        raise ValueError(message)
    levels = construct_uprater_self(own, arguments, last.date)
    # The law's own dates without a value stay as they are.
    return {date: value for date, value in own_values.items() if value is None} | {
        entry.instant_str: entry.value
        for entry in last_value_entries(own, levels, arguments)
    }
