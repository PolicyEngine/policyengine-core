"""Base-mode uprating: later values projected from one stated base value."""

import datetime as dt
import math
import numbers
import sys
from collections.abc import Callable
from fractions import Fraction
from typing import TypeGuard

from numpy import ceil, floor

from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.periods import Instant, Period, instant

#: Keys a base-mode ``uprating`` block may hold. Base mode rejects the others
#: (``start_instant``, ``at_defined_interval`` and the ``self`` keys) rather
#: than ignore them, and a misspelt key, such as ``rouding``, would otherwise
#: drop the rounding rule without a word.
BASE_MODE_UPRATING_KEYS = frozenset({"parameter", "base", "rounding"})

#: Keys of an ``uprating.base`` block.
UPRATING_BASE_KEYS = frozenset({"period", "value", "floor"})

#: Keys of a base-mode ``rounding`` mapping.
ROUNDING_KEYS = frozenset({"type", "interval"})

#: Base mode rounds the increase in exact rational arithmetic on the decimals
#: the base amount, the index values and the interval print as, so an index
#: written as 102.6 counts as 102.6, not as the binary float nearest it, and
#: an increase that decimal arithmetic puts on a multiple of the interval, or
#: on a half for ``nearest``, rounds from exactly there.
#:
#: Every recorded decimal is exact, including a computed float's printed
#: value. Its digit count cannot establish whether it contains index error.
#: Index producers must supply the intended precision; guessing here can
#: make a higher index produce a lower amount from a positive base.


def round_half_up(intervals: Fraction) -> int:
    """Round to the nearest whole number, taking an exact half upwards.

    Half up is the usual reading of "rounded to the nearest multiple", and
    the hand-coded projections PolicyEngine-US replaced with base mode used
    it (``math.floor(x / interval + 0.5)``). Chained mode uses Python's
    ``round``, which takes a half to the even number.
    """
    return math.floor(intervals + Fraction(1, 2))


#: The functions ``rounding.type`` names, which round a number of intervals,
#: held as an exact fraction, to a whole number.
INCREASE_ROUNDING_FUNCTIONS: dict[str, Callable[[Fraction], int]] = {
    "nearest": round_half_up,
    "upwards": math.ceil,
    "downwards": math.floor,
}


def base_mode_error(parameter: Parameter, reason: str) -> ValueError:
    return ValueError(f"Failed to uprate {parameter.name} from its base: {reason}")


def is_number(value: object) -> TypeGuard[float]:
    """Return whether ``value`` is a number that a float can hold, other than NaN.

    That is a float other than NaN, or an int other than a bool that a float can
    hold.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= sys.float_info.max
    return isinstance(value, float) and not math.isnan(value)


def is_real_number(value: object) -> TypeGuard[float]:
    """Whether ``value`` is a finite int or float other than a bool."""
    return is_number(value) and math.isfinite(value)


def parse_uprating_base(
    parameter: Parameter, meta: dict
) -> tuple[Instant, float | None, bool]:
    """Validate a base-mode ``uprating`` block and read its ``base``.

    Returns:
        The base instant; the stated base ``value`` (``None`` when the block
        leaves it to the parameter's value at the base period); and whether
        ``floor`` keeps the index ratio at or above 1.

    """
    _check_base_mode_keys(parameter, meta)
    base = meta["base"]
    _check_base_block(parameter, base)
    base_instant = _base_period_instant(parameter, base["period"])
    stated_value = base.get("value")
    if stated_value is not None and not is_real_number(stated_value):
        raise base_mode_error(
            parameter,
            f"`base.value` {stated_value!r} is not a finite number.",
        )
    floor_at_base = base.get("floor", False)
    if not isinstance(floor_at_base, bool):
        raise base_mode_error(
            parameter,
            f"`base.floor` {floor_at_base!r} is not `true` or `false`.",
        )
    return base_instant, stated_value, floor_at_base


def _check_base_mode_keys(parameter: Parameter, meta: dict) -> None:
    """Raise if the block holds a key base mode rejects or names no index."""
    unknown_keys = sorted(set(meta) - BASE_MODE_UPRATING_KEYS, key=str)
    if unknown_keys:
        raise base_mode_error(
            parameter,
            "base mode takes only `parameter`, `base` and `rounding`, not "
            + ", ".join(f"`{key}`" for key in unknown_keys)
            + ".",
        )
    if not isinstance(meta.get("parameter"), str):
        raise base_mode_error(parameter, "`parameter` names no index.")
    if meta["parameter"] == "self":
        raise base_mode_error(
            parameter,
            "`parameter: self` names no index for base mode to read.",
        )


def _check_base_block(parameter: Parameter, base: object) -> None:
    """Raise unless ``base`` is a mapping of known keys with a ``period``."""
    if not isinstance(base, dict):
        raise base_mode_error(
            parameter,
            "`base` must be a mapping with a `period` and an optional `value` "
            f"and `floor`, not {base!r}.",
        )
    unknown_base_keys = sorted(set(base) - UPRATING_BASE_KEYS, key=str)
    if unknown_base_keys:
        raise base_mode_error(
            parameter,
            "`base` takes only `period`, `value` and `floor`, not "
            + ", ".join(f"`{key}`" for key in unknown_base_keys)
            + ".",
        )
    if base.get("period") is None:
        raise base_mode_error(parameter, "`base` has no `period`.")


def instant_of(date: str) -> Instant:
    """Return the instant of a date written ``YYYY-MM-DD``."""
    found = instant(date)
    if found is None:
        message = f"{date!r} isn't a date"
        raise ValueError(message)
    return found


def _base_period_instant(parameter: Parameter, period: object) -> Instant:
    """Return the instant ``base.period`` names, or raise if it names none."""
    base_instant = None
    # YAML gives a year as an int and an unquoted date as a ``datetime.date``.
    if isinstance(period, (int, str, dt.date, Instant, Period)) and not isinstance(
        period, bool
    ):
        try:
            base_instant = instant(period)
            # ``instant`` accepts impossible dates, such as 2020-02-30 or year
            # 0, that fail only when something reads them as a date. A year
            # past the C int range overflows instead.
            _ = base_instant.date
        except (AssertionError, OverflowError, TypeError, ValueError):
            base_instant = None
    if not isinstance(base_instant, Instant):
        raise base_mode_error(
            parameter,
            f"`base.period` {period!r} is not a period or instant, such as "
            "2025 or 2025-01-01.",
        )
    return base_instant


def parse_increase_rounding(
    parameter: Parameter, rounding_config: dict | float
) -> tuple[float, str]:
    """Read a base-mode ``rounding`` block.

    It takes chained mode's forms: a mapping with a ``type`` (``nearest``,
    ``upwards`` or ``downwards``) and a positive ``interval``, or a bare
    interval, which rounds to the nearest multiple.

    Returns:
        The interval and the rounding type.

    """
    if isinstance(rounding_config, dict):
        unknown_keys = sorted(set(rounding_config) - ROUNDING_KEYS, key=str)
        if unknown_keys:
            raise base_mode_error(
                parameter,
                "`rounding` takes only `type` and `interval`, not "
                + ", ".join(f"`{key}`" for key in unknown_keys)
                + ".",
            )
        rounding_type = rounding_config.get("type")
        if not (
            isinstance(rounding_type, str)
            and rounding_type in INCREASE_ROUNDING_FUNCTIONS
        ):
            raise base_mode_error(
                parameter,
                f"`rounding.type` {rounding_type!r} is not one of "
                + ", ".join(f"`{name}`" for name in INCREASE_ROUNDING_FUNCTIONS)
                + ".",
            )
        interval = rounding_config.get("interval")
    else:
        rounding_type = "nearest"
        interval = rounding_config
    if not is_real_number(interval) or interval <= 0:
        raise base_mode_error(
            parameter,
            f"the rounding interval {interval!r} is not a positive number.",
        )
    return interval, rounding_type


def get_base_mode_index_value(
    parameter: Parameter, uprating_parameter: Parameter, at: Instant
) -> float:
    """Read the uprating index at ``at``, which must be finite and positive."""
    value = uprating_parameter(at)
    if not is_real_number(value) or value <= 0:
        raise base_mode_error(
            parameter,
            f"the uprating index {uprating_parameter.name} is {value!r} at {at}; "
            "base mode needs a finite, positive value there.",
        )
    return value


def get_base_value(
    parameter: Parameter, base_instant: Instant, stated_value: float | None
) -> float:
    """Return the base amount: the stated ``value``, else the parameter's at the base.

    The parameter's own value may be infinite, as a scale's lowest threshold
    often is; :func:`project_from_base` keeps an infinite base as it is.
    """
    value_at_base = parameter(base_instant)
    if stated_value is None:
        if not is_number(value_at_base):
            raise base_mode_error(
                parameter,
                f"it has no numeric value at the base period {base_instant} "
                f"(it has {value_at_base!r}); state the base amount as "
                "`base.value`.",
            )
        return value_at_base
    if value_at_base is not None and not (
        is_real_number(value_at_base)
        and math.isclose(stated_value, value_at_base, rel_tol=1e-9)
    ):
        raise base_mode_error(
            parameter,
            f"`base.value` is {stated_value!r}, but the parameter's value at the "
            f"base period {base_instant} is {value_at_base!r}. `base.period` "
            "names the period whose value is the base amount, in the uprating "
            "index's periods; check it is not a year off. If a reform applied "
            "before uprating changed the base-period value, omit `base.value` "
            "so the base follows the reform.",
        )
    return stated_value


def exact_decimal(value: float) -> Fraction:
    """Return the exact rational value of the decimal ``value`` prints as.

    An int is exact already. A float becomes the shortest decimal that reads
    back as it, which for a value written in YAML is the value as written:
    102.6 becomes 1026/10, not the binary float a hair below it.
    """
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return Fraction(int(value))
    return Fraction(repr(float(value)))


def project_from_base(
    base_value: float,
    index_at_t: float,
    index_at_base: float,
    rounding: tuple[float, str] | None,
    floor: bool = False,
) -> float:
    """Return the base amount plus the (rounded) increase the index implies.

    With ``rounding``, the increase ``base_value * (index_at_t /
    index_at_base - 1)`` is computed exactly on the decimals the inputs print
    as (:func:`exact_decimal`), rounded to a whole number of intervals, and
    added to the base. Every recorded input is exact: a computed float is
    read at its printed decimal value, without guessing its intended index
    precision from its digit count. Without ``rounding``, the value is ``base_value *
    (index_at_t / index_at_base)`` in floating point, the order chained mode
    uses.

    An infinite base, such as a scale's ``-inf`` lowest threshold, stays
    infinite: the index ratio is positive, even where it underflows a float.

    Args:
        base_value: The base amount.
        index_at_t: The index at the projected period, finite and positive.
        index_at_base: The index at the base period, finite and positive.
        rounding: The interval and rounding type for the increase, or
            ``None`` for no rounding.
        floor: Whether to count the index as no lower than its base-period
            level, so the ratio is at least 1.

    Raises:
        OverflowError: The rounded amount is too large for a float.

    """
    if math.isinf(base_value):
        return float(base_value)
    if rounding is None:
        ratio = index_at_t / index_at_base
        if floor:
            ratio = max(ratio, 1.0)
        return float(base_value * ratio)
    interval, rounding_type = rounding
    ratio = exact_decimal(index_at_t) / exact_decimal(index_at_base)
    if floor:
        ratio = max(ratio, Fraction(1))
    base = exact_decimal(base_value)
    step = exact_decimal(interval)
    intervals = base * (ratio - 1) / step
    whole_intervals = INCREASE_ROUNDING_FUNCTIONS[rounding_type](intervals)
    return float(base + whole_intervals * step)


def base_mode_entries(
    parameter: Parameter, uprating_parameter: Parameter, meta: dict
) -> list[ParameterAtInstant]:
    """Return the values base mode projects after the parameter's last value.

    ``uprate_parameter_from_base`` documents the rule and the errors.
    """
    base_instant, stated_value, floor_at_base = parse_uprating_base(parameter, meta)
    rounding = (
        parse_increase_rounding(parameter, meta["rounding"])
        if "rounding" in meta
        else None
    )
    index_at_base = get_base_mode_index_value(
        parameter, uprating_parameter, base_instant
    )
    base_value = get_base_value(parameter, base_instant, stated_value)

    if not parameter.values_list:
        raise base_mode_error(parameter, "it has no values to project after.")
    latest = max(parameter.values_list, key=lambda value: value.instant_str)
    if latest.value is None:
        raise base_mode_error(
            parameter,
            f"its last value, at {latest.instant_str}, is null, which ends the "
            "parameter; base mode does not project past an explicit end.",
        )
    last_instant = instant_of(latest.instant_str)

    projections: list[ParameterAtInstant] = []
    for entry in uprating_parameter.values_list[::-1]:
        entry_instant = instant_of(entry.instant_str)
        if entry_instant <= last_instant or entry_instant < base_instant:
            continue
        index_at_entry = get_base_mode_index_value(
            parameter, uprating_parameter, entry_instant
        )
        try:
            value = project_from_base(
                base_value,
                index_at_entry,
                index_at_base,
                rounding,
                floor=floor_at_base,
            )
        except OverflowError:
            value = math.copysign(math.inf, base_value)
        if not math.isfinite(value) and math.isfinite(base_value):
            raise base_mode_error(
                parameter,
                f"its projected value at {entry.instant_str} is {value!r}.",
            )
        projections.append(
            ParameterAtInstant(parameter.name, entry.instant_str, data={"value": value})
        )
    return projections


def _exact_growth(value: float | Fraction, start: float, end: float) -> Fraction:
    base = value if isinstance(value, Fraction) else exact_decimal(value)
    return base * exact_decimal(end) / exact_decimal(start)


def _project(value: float | Fraction, start: float, end: float, meta: dict) -> float:
    if start == 0:
        if value == 0:
            return 0.0
        msg = "Cannot uprate a nonzero amount from a zero index"
        raise ValueError(msg)
    rounding = meta.get("rounding", 1)
    step = rounding["interval"] if isinstance(rounding, dict) else rounding
    amount = value * (end / start)
    if step % 1 and all(map(math.isfinite, (value, start, end, step))):
        unit = exact_decimal(step)
        count = _exact_growth(value, start, end) / unit
        kind = rounding["type"] if isinstance(rounding, dict) else "nearest"
        fn = round if kind == "nearest" else INCREASE_ROUNDING_FUNCTIONS[kind]
        return float(fn(count) * unit)
    return round_uprated_value(meta, amount) if "rounding" in meta else amount


def round_uprated_value(meta: dict, uprated_value: float) -> float:
    rounding_config = meta["rounding"]
    if isinstance(rounding_config, float):
        interval = rounding_config
        rounding_fn = round
    elif isinstance(rounding_config, dict):
        interval = rounding_config["interval"]
        rounding_fn = {
            "nearest": round,
            "upwards": ceil,
            "downwards": floor,
        }[rounding_config["type"]]
    return rounding_fn(uprated_value / interval) * interval
