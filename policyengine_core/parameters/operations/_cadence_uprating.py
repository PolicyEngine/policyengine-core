"""Cadence uprating: values set at fixed intervals from an index's growth."""

import math
from datetime import datetime

# rrule is purposely imported this way to allow for programmatic
# calling of rrule.YEARLY, rrule.MONTHLY, and rrule.DAILY
from dateutil import rrule
from dateutil.parser import parse
from dateutil.relativedelta import relativedelta

from policyengine_core.parameters._reform_record import held_values
from policyengine_core.parameters._uprating_rule import (
    grows_with_an_index,
    refuse_index_of_zero,
)
from policyengine_core.parameters.operations._base_mode_uprating import (
    _exact_growth,
    _project,
    exact_decimal,
)
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods import instant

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
        for value_at_instant in held_values(parameter)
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
        value_at_instant.clone() for value_at_instant in held_values(uprater)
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
        end_start_diff = relativedelta(cadence_options["end"], cadence_options["start"])
        last_start = last_end - end_start_diff
        if uprater(instant(last_start.date())) is None:
            msg = (
                f"Error while uprating using {uprater.name}: no valid "
                "start, end pair found; did "
                "you forget to add earlier values, or is there a long gap "
                "between start and end year?"
            )
            raise ValueError(msg)

    # We're seeking the last uprating enactment date, not end date; find gap between
    # end and enactment, find the date corresponding to that gap, then return that
    enactment_end_diff: relativedelta = relativedelta(
        cadence_options["enactment"], cadence_options["end"]
    )
    last_enactment: datetime = last_end + enactment_end_diff
    return last_enactment


def uprate_by_cadence(
    parameter: Parameter,
    uprating_parameter: Parameter,
    cadence_options: dict,
    first_date: datetime,
    meta: dict,
) -> list[ParameterAtInstant]:
    """Project values on the parameter's cadence.

    With unrounded carry, finite inputs use exact decimal arithmetic.
    Each projection stores its unrounded value for future index extensions.
    An explicit amount sets both the historical value and the carry seed.
    A removal pauses projections and their index pair checks until reinstatement.

    Raises:
        ValueError: The index has no value on a date that growth reads, or is 0 there
            and the amount isn't.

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

    # Determine the offset between the first enactment
    # date and the first start and end date
    uprated_data: list[ParameterAtInstant] = []
    enactment_start_offset: relativedelta = relativedelta(
        cadence_options["enactment"], cadence_options["start"]
    )
    enactment_end_offset: relativedelta = relativedelta(
        cadence_options["enactment"], cadence_options["end"]
    )

    # Set a starting reference value to calculate against
    reference_value = parameter.get_at_instant(instant(first_date.date()))
    history = held_values(parameter).copy()

    # For each entry (corresponding to an enactment date) in the iteration list...
    for enactment_date in iterations:
        enactment_instant = enactment_date.date().isoformat()
        has_value_on_enactment = False
        while history and history[-1].instant_str <= enactment_instant:
            entry = history.pop()
            reference_value = getattr(entry, "_unrounded_cadence_value", entry.value)
            has_value_on_enactment = entry.instant_str == enactment_instant
        if has_value_on_enactment or reference_value is None:
            continue

        # Calculate the start and end calculation dates
        start_calc_date: datetime = enactment_date - enactment_start_offset
        end_calc_date: datetime = enactment_date - enactment_end_offset

        # Find uprater value at cadence start
        start_val = uprating_parameter.get_at_instant(instant(start_calc_date.date()))

        # Find uprater value at cadence end
        end_val = uprating_parameter.get_at_instant(instant(end_calc_date.date()))

        # Ensure that earliest date exists within uprater
        first = held_values(uprating_parameter)[-1].instant_str
        if end_val is None or (start_val is None and str(start_calc_date) >= first):
            continue
        if start_val is None or reference_value != 0:
            levels = {start_calc_date: start_val, end_calc_date: end_val}
            _check_levels(levels, parameter, uprating_parameter, meta)

        start_val = start_val or 1
        if carry_unrounded and all(
            map(
                math.isfinite,
                (reference_value, start_val, end_val, rounding["interval"]),
            )
        ):
            unrounded_value = _exact_growth(reference_value, start_val, end_val)
            step = exact_decimal(rounding["interval"])
            round_intervals = {
                "nearest": round,
                "upwards": math.ceil,
                "downwards": math.floor,
            }[rounding["type"]]
            published_value = float(round_intervals(unrounded_value / step) * step)
        else:
            published_value = unrounded_value = _project(
                reference_value, start_val, end_val, meta
            )

        entry = ParameterAtInstant(
            parameter.name, enactment_instant, data={"value": published_value}
        )
        entry.source = ValueSource.CALCULATED
        if carry_unrounded:
            entry._unrounded_cadence_value = unrounded_value
        uprated_data.append(entry)

        reference_value = unrounded_value if carry_unrounded else published_value

    return uprated_data


def _check_levels(
    levels: dict[datetime, float | None],
    parameter: Parameter,
    index: Parameter,
    meta: dict,
) -> None:
    """Refuse growth between two levels of an index, if one is 0 or the first missing.

    A parameter that grows at its own rate has no index, and a rate of 0 ends it at 0.
    """
    start_date, start_level = next(iter(levels.items()))
    if start_level is not None and grows_with_an_index(meta):
        for date, level in levels.items():
            if level == 0:
                refuse_index_of_zero(index.name, date.date().isoformat())
    if not start_level:
        msg = (
            f"Failed to uprate {parameter.name} using {index.name}: uprater missing "
            f"values at date {start_date.date()}"
        )
        raise ValueError(msg)


def _cadence_options_checked(
    cadence_meta: dict, parameter: Parameter, uprating_parameter: Parameter
) -> dict:
    """Check a parameter's cadence settings and return its cadence options."""
    cadence_options_test = [
        cadence_meta.get("start"),
        cadence_meta.get("end"),
        cadence_meta.get("enactment"),
    ]

    # Ensure that all options are properly defined
    if not all(cadence_options_test):
        msg = (
            f"Failed to uprate {parameter.name} using cadence; start, "
            "end, and enactment must all be provided"
        )
        raise SyntaxError(msg)

    # Construct cadence options object
    cadence_options = construct_cadence_options(cadence_meta, parameter)

    # Ensure that end comes after start and enactment comes after end
    if cadence_options["end"] <= cadence_options["start"]:
        msg = (
            f"Failed to uprate {parameter.name} using "
            f"{uprating_parameter.name}: end must come after start"
        )
        raise ValueError(msg)
    if cadence_options["enactment"] <= cadence_options["end"]:
        msg = (
            f"Failed to uprate {parameter.name} using "
            f"{uprating_parameter.name}: enactment must come after end"
        )
        raise ValueError(msg)
    return cadence_options


def cadence_entries(
    parameter: Parameter, uprating_parameter: Parameter, meta: dict
) -> list[ParameterAtInstant]:
    """Return the values cadence uprating sets at its fixed dates."""
    cadence_options = _cadence_options_checked(
        meta["at_defined_interval"], parameter, uprating_parameter
    )

    # Determine the first date from which to start uprating -
    # this should be the first application date (month, day)
    # following the last defined param value (not including the
    # final value)
    uprating_first_date: datetime = find_cadence_first(parameter, cadence_options)

    return uprate_by_cadence(
        parameter,
        uprating_parameter,
        cadence_options,
        uprating_first_date,
        meta,
    )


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
    last_instant = instant(anchor)
    start_instant = instant(
        meta.get(
            "from",
            last_instant.offset(-1, meta.get("interval", "year")),
        )
    )
    start = parameter(start_instant)
    end_instant = instant(meta.get("to", last_instant))
    end = parameter(end_instant)
    increase = _project(1, start, end, {}) if end != 0 else 0.0
    if "from" in meta:
        increase **= 1 / (end_instant.year - start_instant.year)
    data = {str(last_instant): 1.0}
    value = 1.0
    for i in range(meta.get("number", 10)):
        data[str(last_instant.offset(i + 1, meta.get("interval", "year")))] = (
            value * increase
        )
        value *= increase
    return Parameter("self", data=data)
