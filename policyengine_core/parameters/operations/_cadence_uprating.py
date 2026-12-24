"""Cadence uprating: values set at fixed intervals from an index's growth."""

from __future__ import annotations

import math
from numbers import Integral
from typing import TYPE_CHECKING, cast

# rrule is purposely imported this way to allow for programmatic
# calling of rrule.YEARLY, rrule.MONTHLY, and rrule.DAILY
from dateutil import rrule
from dateutil.parser import parse
from dateutil.relativedelta import relativedelta

from policyengine_core.parameters.operations._base_mode_uprating import (
    _exact_growth,
    _project,
    exact_decimal,
)
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)
from policyengine_core.periods import instant

if TYPE_CHECKING:
    from datetime import datetime
    from fractions import Fraction

    from policyengine_core.periods import Instant

# The form of a cadence date, YYYY-MM-DD: its parts, the digits in each part,
# and the largest month and day numbers.
_DATE_PARTS = 3
_YEAR_DIGITS = 4
_MONTH_DIGITS = 2
_DAY_DIGITS = 2
_MONTHS_PER_YEAR = 12
_MAX_DAYS_PER_MONTH = 31


def find_cadence_first(parameter: Parameter, cadence_options: dict) -> datetime:
    """Find the date of the first value to uprate.

    This should be the same (month, day) as the uprating enactment date, but
    occurring after the last value within the default parameter. This is overriden
    by the "effective" date option.

    >>> if enactment: "0002-04-01", last value: "2022-10-01"
    "2023-04-01"
    >>> if enactment: "0002-04-01", last value: "2022-02-01"
    "2022-04-01"
    >>> if enactment: "0002-04-01", last value: "2022-04-01"
    "2023-04-01"

    """
    # Clone parameter's value list
    param_values = [
        value_at_instant.clone()
        for value_at_instant in parameter.values_list
        if value_at_instant.value is not None
    ]

    # There's no guarantee of a particular order for the value list's items;
    # sort the list to ensure newest item is first, akin to defined order elsewhere in
    # repo
    param_values.sort(key=lambda x: x.instant_str, reverse=True)

    # If an "effective" date is provided, return that;
    # note that cadence_options["effective"] is already of type
    # Instant within the options object
    if cadence_options.get("effective") is not None:
        return cadence_options["effective"]

    # Save the "interval", if provided, else set to "year"
    interval = None
    if cadence_options.get("interval") is not None:
        interval = cadence_options["interval"]
    else:
        interval = "year"

    # Pull of the first (newest) value and parse into datetime object
    newest_param: datetime = parse(param_values[0].instant_str)

    # Create an offset of one day; if the newest param date is the same as our
    # enactment date, (e.g., newest param is 2022-04-01 and enactment is 04-01),
    # we don't want to include 2022-04-01, but rrule inclusively applies the
    # dtstart arg, so we need to offset by one day when evaluating
    offset: relativedelta = relativedelta(days=1)
    offset_param = newest_param + offset

    # Conditionally determine settings to utilize
    # Set the month only if the interval is "year"
    month_option = cadence_options["enactment"].month if interval == "year" else None
    # Set the day if interval is "year" or "month", just not "day"
    day_option = cadence_options["enactment"].day if interval != "day" else None

    rrule_obj = rrule.rrule(
        freq=rrule.YEARLY,
        dtstart=offset_param,
        bymonth=month_option,
        bymonthday=day_option,
        count=1,
    )

    return rrule_obj[0]


def find_cadence_last(
    uprater: Parameter, cadence_options: dict, *, validate_pair: bool = True
) -> datetime:
    """Determine the latest date to uprate until.

    This should be first (month, day) to occur after the last defined uprating end
    value.

    >>> if enactment: "0002-04-01", end: "0001-10-01", last uprating value: "2022-10-01"
    "2023-04-01"
    >>> if enactment: "0003-04-01", end: "0001-10-01", last uprating value: "2022-10-01"
    "2024-04-01"
    """
    # Clone parameter's value list
    uprater_values = [
        value_at_instant.clone() for value_at_instant in uprater.values_list
    ]

    # There's no guarantee of a particular order for the value list's items;
    # sort the list to ensure newest item is first, akin to defined order elsewhere in
    # repo
    uprater_values.sort(key=lambda x: x.instant_str, reverse=True)

    # Save the "interval", if provided, else set to "year"
    interval = None
    if cadence_options.get("interval") is not None:
        interval = cadence_options["interval"]
    else:
        interval = "year"

    # Pull of the first (newest) value and parse into datetime object
    last_param: datetime = parse(uprater_values[0].instant_str)

    # Create an offset to allow us to search for one year, from one year
    # minus 1 day before the last uprater param, to the last uprater param;
    # this must be 1 year, minus 1 day, because rrule is inclusive of its
    # start date. This must also be done as 1 year, then 1 day, because
    # leap years are not handled differently when specifying a day-based offset,
    # resulting in 25% of offsets being one day short if calculated
    # using days only; further, this must be done with relativedelta and not
    # datetime's timedelta, which doesn't handle year-based offsets
    start_date: datetime = last_param - relativedelta(years=1) + relativedelta(days=1)

    # Conditionally determine settings to utilize
    # Set the month only if the interval is "year"
    month_option = cadence_options["end"].month if interval == "year" else None
    # Set the day if interval is "year" or "month", just not "day"
    day_option = cadence_options["end"].day if interval != "day" else None

    if (month_option, day_option) == (2, 29):
        # Leap days can be eight years apart across a century boundary.
        start_date = last_param - relativedelta(years=8)
    rrule_obj = rrule.rrule(
        freq=rrule.YEARLY,
        dtstart=start_date,
        until=last_param,
        bymonth=month_option,
        bymonthday=day_option,
    )

    # rrule can't look backward, so we generated an entire array of options
    # for a year; for monthly and daily intervals, we'll need the last item
    # in this array
    last_end: datetime = rrule_obj[-1]

    if validate_pair:
        last_start = _matching_date(last_end, cadence_options, "end", "start")
        if uprater(instant(last_start.date())) is None:
            msg = (
                f"Error while uprating using {uprater.name}: no valid "
                "start, end pair found; did "
                "you forget to add earlier values, or is there a long gap "
                "between start and end year?"
            )
            raise ValueError(msg)

    # We're seeking the last uprating enactment date, not end date
    return _matching_date(last_end, cadence_options, "end", "enactment")


def _matching_date(
    date: datetime, cadence_options: dict, known: str, wanted: str
) -> datetime:
    """Return the ``wanted`` cadence date that goes with ``date``, a ``known`` one.

    On a yearly cadence, the configured dates move by whole years, so an index
    date keeps its month and day (29 February becomes 28 February in a year
    without one). Months have different lengths, so counting months and days
    back from the enactment date can miss the configured day. That count serves
    only the dates that aren't an anniversary of the configured one: on a
    monthly cadence, or after an ``effective`` date with another month or day.
    """
    if cadence_options.get("interval", "year") == "year":
        years = relativedelta(years=date.year - cadence_options[known].year)
        if date == cadence_options[known] + years:
            return cadence_options[wanted] + years
    # Subtracting a relativedelta isn't always adding its reverse, so count from
    # the earlier date to the later one, whichever is wanted.
    if cadence_options[wanted] > cadence_options[known]:
        return date + relativedelta(cadence_options[wanted], cadence_options[known])
    return date - relativedelta(cadence_options[known], cadence_options[wanted])


def uprate_by_cadence(
    parameter: Parameter,
    uprating_parameter: Parameter,
    cadence_options: dict,
    first_date: datetime,
    meta: dict,
) -> list[ParameterAtInstant]:
    """Project values on the parameter's cadence.

    With unrounded carry, finite inputs use exact decimal arithmetic.
    Each projection stores the exact amount the next one grows from: the
    unrounded amount with unrounded carry, or else the exact multiple of a
    fractional interval. The float published for that multiple can be a hair
    above it, and rounding up from the float would add an interval.
    An explicit amount sets both the historical value and the carry seed.
    A removal pauses projections and their index pair checks until reinstatement.
    """
    rounding = meta.get("rounding")
    carry_unrounded = (
        isinstance(rounding, dict) and rounding.get("carry_unrounded") is True
    )
    last_date = find_cadence_last(
        uprating_parameter, cadence_options, validate_pair=False
    )

    # Determine the frequency module to utilize within rrule
    interval = ""
    rrule_interval = ""
    if cadence_options.get("interval"):
        interval = cadence_options["interval"]
        rrule_interval = getattr(rrule, ((interval + "LY").upper()))
    else:
        interval = "year"
        rrule_interval = rrule.YEARLY

    # Generate a list of iterations
    iterations = rrule.rrule(freq=rrule_interval, dtstart=first_date, until=last_date)

    uprated_data: list[ParameterAtInstant] = []

    # Set a starting reference value to calculate against
    reference_value = parameter.get_at_instant(instant(first_date.date()))
    history = parameter.values_list.copy()

    # For each entry (corresponding to an enactment date) in the iteration list...
    for enactment_date in iterations:
        enactment_instant = enactment_date.date().isoformat()
        has_value_on_enactment = False
        while history and history[-1].instant_str <= enactment_instant:
            entry = history.pop()
            reference_value = entry.value
            carried_value = getattr(entry, "_unrounded_cadence_value", None)
            # An exact multiple serves only while the value it stands for is there
            if carried_value is not None and (
                carry_unrounded or float(carried_value) == entry.value
            ):
                reference_value = carried_value
            has_value_on_enactment = entry.instant_str == enactment_instant
        if has_value_on_enactment or reference_value is None:
            continue

        # Calculate the start and end calculation dates
        start_calc_date = _matching_date(
            enactment_date, cadence_options, "enactment", "start"
        )
        end_calc_date = _matching_date(
            enactment_date, cadence_options, "enactment", "end"
        )

        # Find uprater value at cadence start
        start_val = uprating_parameter.get_at_instant(instant(start_calc_date.date()))

        # Find uprater value at cadence end
        end_val = uprating_parameter.get_at_instant(instant(end_calc_date.date()))

        # Ensure that earliest date exists within uprater
        first = uprating_parameter.values_list[-1].instant_str
        if end_val is None or (start_val is None and str(start_calc_date) >= first):
            continue
        if start_val is None or (start_val == 0 and reference_value != 0):
            msg = (
                f"Failed to uprate {parameter.name} using "
                f"{uprating_parameter.name}: uprater missing values at "
                f"date {start_calc_date.date()}"
            )
            raise ValueError(msg)

        start_val = start_val or 1
        if carry_unrounded and all(
            map(
                math.isfinite,
                (reference_value, start_val, end_val, rounding["interval"]),
            )
        ):
            carried_value = _exact_growth(reference_value, start_val, end_val)
            step = exact_decimal(rounding["interval"])
            round_intervals = {
                "nearest": round,
                "upwards": math.ceil,
                "downwards": math.floor,
            }[rounding["type"]]
            published_value = float(round_intervals(carried_value / step) * step)
        else:
            published_value = _project(reference_value, start_val, end_val, meta)
            carried_value = _exact_multiple(published_value, rounding)

        entry = ParameterAtInstant(
            parameter.name, enactment_instant, data={"value": published_value}
        )
        # Unrounded with unrounded carry, else an exact multiple of the interval
        entry._unrounded_cadence_value = carried_value
        uprated_data.append(entry)

        reference_value = carried_value

    return uprated_data


def _exact_multiple(amount: float, rounding: dict | float | None) -> float | Fraction:
    """Return the multiple of a fractional rounding interval that ``amount`` prints."""
    step = rounding["interval"] if isinstance(rounding, dict) else rounding
    if not step or not step % 1 or not math.isfinite(amount):
        return amount
    unit = exact_decimal(step)
    return round(exact_decimal(amount) / unit) * unit


def construct_cadence_options(cadence_settings: dict, parameter: Parameter) -> dict:
    # Define all settings with fixed input options
    # so as to test that input is valid
    fixed_options = {"interval": ["year", "month", "day"]}

    # All of these will be converted to datetime objects
    date_keys = ["start", "end", "enactment", "effective"]

    # All of these will remain strings
    string_keys = ["interval"]

    cadence_options = {}
    for key in date_keys:
        if cadence_settings.get(key) is None:
            continue

        # Ensure that date is YYYY-MM-DD
        date_test = cadence_settings[key].split("-")
        if (
            len(date_test) != _DATE_PARTS
            or len(date_test[0]) != _YEAR_DIGITS
            or len(date_test[1]) != _MONTH_DIGITS
            or len(date_test[2]) != _DAY_DIGITS
            or int(date_test[1]) > _MONTHS_PER_YEAR
            or int(date_test[2]) > _MAX_DAYS_PER_MONTH
        ):
            msg = (
                f"Unable to uprate {parameter.name} using setting '{key}': "
                f"'{key}' must be in format 'YYYY-MM-DD'"
            )
            raise SyntaxError(msg)

        cadence_options[key] = parse(cadence_settings[key])

    for key in string_keys:
        if cadence_settings.get(key) is None:
            continue

        if fixed_options.get(key):
            value = cadence_settings.get(key)
            if str(value).lower() not in fixed_options[key]:
                valid_options = ", ".join(str(x) for x in fixed_options[key])
                msg = (
                    f"Unable to uprate {parameter.name}: {key} in cadence "
                    "settings contains invalid value; valid options are "
                    f"({valid_options})"
                )
                raise SyntaxError(msg)

        cadence_options[key] = str(cadence_settings[key])

    return cadence_options


def construct_uprater_self(parameter: Parameter, meta: dict, anchor: str) -> Parameter:
    """Return the index that extends a parameter's own growth past ``anchor``.

    The growth from ``from`` to ``to`` compounds once for each ``interval``.
    """
    last_instant = instant(anchor)
    interval = meta.get("interval", "year")
    number = meta.get("number", 10)
    if isinstance(number, bool) or not isinstance(number, Integral) or number < 0:
        raise _self_error(parameter, "`number` must be a whole number, 0 or more")
    start_instant = instant(meta.get("from", last_instant.offset(-1, interval)))
    end_instant = instant(meta.get("to", last_instant))
    growth = _self_growth(
        parameter,
        cast("Instant", start_instant),
        cast("Instant", end_instant),
        interval,
    )
    data = {str(last_instant): 1.0}
    value = 1.0
    for i in range(number):
        value *= growth
        data[str(last_instant.offset(i + 1, interval))] = value
    return Parameter("self", data=data)


def _self_growth(
    parameter: Parameter, start_instant: Instant, end_instant: Instant, interval: str
) -> float:
    """Return the constant growth per interval between two of a parameter's values."""
    start = parameter(start_instant)
    end = parameter(end_instant)
    count = _whole_intervals(start_instant, end_instant, interval)
    if count is None:
        span = f"{start_instant} to {end_instant}"
        raise _self_error(parameter, f"{span} isn't a whole number of {interval}s")
    if end == 0:
        return 0.0
    growth = _project(1, start, end, {})
    if count == 1:
        return growth
    if growth < 0 and count % 2 == 0:
        reason = f"no constant growth turns {start} into {end} over {count} {interval}s"
        raise _self_error(parameter, reason)
    return math.copysign(abs(growth) ** (1 / count), growth)


def _whole_intervals(start: Instant, end: Instant, interval: str) -> int | None:
    """Count the intervals between two dates, or ``None`` if they aren't whole.

    A date at the end of a month matches the last day of a shorter month.
    """
    if interval == "day":
        count = (end.date - start.date).days
    else:
        count = end.year - start.year
        if interval == "month":
            count = count * _MONTHS_PER_YEAR + end.month - start.month
        if (
            start.offset(count, interval) != end
            and end.offset(-count, interval) != start
        ):
            return None
    return count if count > 0 else None


def _self_error(parameter: Parameter, reason: str) -> ValueError:
    return ValueError(f"Failed to uprate {parameter.name} using self: {reason}.")
