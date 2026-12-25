"""Core's own functions for calculated parameters.

A parameter names one as ``policyengine_core.parameters.calculations:<name>`` under
``metadata.calculated.function``. Each takes ``CalculationInputs`` and returns the
parameter's values by date.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from policyengine_core.parameters._checked_values import instant_of
from policyengine_core.parameters._todays_uprating_forms import read_rounding
from policyengine_core.parameters._uprating_rule import refuse
from policyengine_core.parameters.operations._cadence_uprating import (
    construct_uprater_self,
)
from policyengine_core.parameters.operations._last_value_uprating import (
    last_value_entries,
)
from policyengine_core.parameters.parameter import Parameter

if TYPE_CHECKING:
    from collections.abc import Mapping

    from policyengine_core.parameters.calculated import CalculationInputs

_ARGUMENTS = frozenset({"from", "to", "interval", "number", "rounding"})
_INTERVALS = ("year", "month", "day")


def _checked_dates(
    own: Parameter, arguments: Mapping[str, Any], last_date: str, interval: str
) -> dict[str, Any]:
    """Return ``grow_at_own_rate``'s arguments, once a rate can be measured with them.

    ``own`` has the parameter's own law values, the last of them on ``last_date``.
    """
    end = instant_of(arguments.get("to", last_date))
    a_step_before = instant_of(last_date).offset(-1, interval)
    start = instant_of(arguments.get("from", a_step_before))
    if own(end) == 0:
        # It stays 0, whatever it was before.
        return {name: value for name, value in arguments.items() if name != "from"}
    for date, words in ((end, "to"), (start, "from")):
        if own(date) is None:
            refuse(
                f"{own.name} has no value on {date}, {words} which its own rate is "
                "measured"
            )
    if "from" in arguments and start.year == end.year:
        refuse(f"`from` {start} and `to` {end} are in one year")
    return dict(arguments)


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
    number = inputs.arguments.get("number", 10)
    if not isinstance(number, int):
        refuse(f"`number` {number!r} isn't a whole number")
    _, rounding_problem = read_rounding(inputs.arguments)
    if rounding_problem is not None:
        raise ValueError(rounding_problem)
    last = next((v for v in inputs.own_values if v.value is not None), None)
    if last is None:
        return {}
    own_values = {entry.date: entry.value for entry in inputs.own_values}
    own = Parameter(inputs.path, own_values)
    arguments = _checked_dates(own, inputs.arguments, last.date, interval)
    levels = construct_uprater_self(own, arguments, last.date)
    # The law's own dates without a value stay as they are.
    return {date: value for date, value in own_values.items() if value is None} | {
        entry.instant_str: entry.value
        for entry in last_value_entries(own, levels, arguments)
    }
