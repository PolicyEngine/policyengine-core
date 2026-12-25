"""The forms of ``uprating`` metadata that core read before the four-part structure.

Each form is deprecated. ``read_todays_form`` says what the structure of
``growth.UpratingRule`` states in its place, and ``grow_todays_form`` keeps the
form's own arithmetic, so a file that uses it keeps its values. ``todays_mapping``
goes the other way, for code that still reads the old keys.

The forms are a mapping with a ``parameter``, alone or with ``base``,
``start_instant`` or ``at_defined_interval``; and ``parameter: self``, also written
as the plain text ``self``. A plain path isn't one of them: it stays as the short
form of the structure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, TypeGuard

from dateutil.parser import parse
from dateutil.relativedelta import relativedelta

from policyengine_core.parameters._checked_values import (
    instant_of,
    is_real_number,
)
from policyengine_core.parameters.operations._base_mode_uprating import (
    INCREASE_ROUNDING_FUNCTIONS,
    base_mode_entries,
    parse_increase_rounding,
    parse_uprating_base,
)
from policyengine_core.parameters.operations._cadence_uprating import (
    cadence_entries,
    construct_cadence_options,
)
from policyengine_core.parameters.operations._last_value_uprating import (
    last_value_entries,
    law_values,
)
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.periods import instant

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from datetime import datetime

    from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant

#: The function that ``parameter: self`` names, as ``calculated.function``.
GROW_AT_OWN_RATE = "policyengine_core.parameters.calculations:grow_at_own_rate"

#: Keys that only today's forms have at the top of an ``uprating`` mapping.
TODAYS_KEYS = frozenset({"parameter", "base", "start_instant", "at_defined_interval"})

_FORM_KEYS = TODAYS_KEYS | {"rounding"}
_SELF_KEYS = frozenset({"from", "to", "interval", "number"})
_ROUNDING_KEYS = frozenset({"type", "interval", "carry_unrounded"})
_CADENCE_KEYS = frozenset({"start", "end", "enactment", "effective", "interval"})

_LEAP_DAY = (2, 29)

#: Years to add to a date, which put it in each year of a leap cycle.
_LEAP_CYCLE = range(2000, 2004)


class TodaysForm(NamedTuple):
    """One of today's forms of ``uprating`` metadata, and what the structure states."""

    metadata: dict[str, Any]
    """The block as written, with the plain text ``self`` as a mapping."""

    structure: dict[str, Any]
    """
    The same rule in the structure; for ``parameter: self``, a mapping with
    ``calculated``.
    """

    unstated: str | None
    """
    Why ``structure`` doesn't give the form's values, or None when it does. The form
    then has a setting that the structure lacks, or isn't valid; ``structure`` holds
    what it can.
    """


def is_todays_form(metadata: object) -> TypeGuard[dict[str, Any] | str]:
    """Return whether an ``uprating`` block is in one of today's forms."""
    if isinstance(metadata, dict):
        return not TODAYS_KEYS.isdisjoint(metadata)
    return metadata == "self"


def read_todays_form(
    metadata: dict[str, Any] | str, parameter: Parameter | None = None
) -> TodaysForm:
    """Read an ``uprating`` block that is in one of today's forms.

    ``parameter`` is the parameter that holds the block. Its values and its other
    metadata tell whether the structure can state the form's values for it.

    Raises:
        ValueError: The block has a key that the form doesn't take, or a ``base``
            block that isn't valid. Any other invalid setting is reported by
            ``unstated``, and by the form's arithmetic when the parameter grows.

    """
    block = {"parameter": metadata} if isinstance(metadata, str) else metadata
    if "base" in block:
        return _read_base_form(block, parameter)
    if block.get("parameter") == "self":
        return _read_self_form(block, parameter)
    _check_keys(block, _FORM_KEYS, "uprating")
    if not isinstance(block.get("parameter"), str):
        return TodaysForm(
            block,
            {"index": {"parameter": block.get("parameter")}},
            "its `parameter` names no index",
        )
    if block.get("at_defined_interval"):
        return _read_cadence_form(block, parameter)
    if "start_instant" in block:
        return _read_start_instant_form(block, parameter)
    rounding, problem = read_rounding(block)
    return TodaysForm(
        block, {"index": {"parameter": block["parameter"]}, **rounding}, problem
    )


def _check_keys(block: Mapping, allowed: Collection[str], name: str) -> None:
    unknown_keys = sorted(set(block) - set(allowed), key=str)
    if unknown_keys:
        message = (
            f"`{name}` in this form takes only "
            + ", ".join(f"`{key}`" for key in sorted(allowed))
            + "; it doesn't take "
            + ", ".join(f"`{key}`" for key in unknown_keys)
        )
        raise ValueError(message)


def read_rounding(block: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Return the structure's ``rounding``, and why it isn't valid, if it isn't.

    A half goes to the even multiple, as Python's ``round`` puts it.
    """
    if "rounding" not in block:
        return {}, None
    rounding = block["rounding"]
    if isinstance(rounding, float):
        rounding = {"type": "nearest", "interval": rounding}
    if not isinstance(rounding, dict):
        return {}, f"its `rounding` {rounding!r} is neither a mapping nor a float"
    _check_keys(rounding, _ROUNDING_KEYS, "rounding")
    rounding_type = rounding.get("type")
    interval = rounding.get("interval")
    if rounding_type not in INCREASE_ROUNDING_FUNCTIONS:
        return {}, f"its rounding type {rounding_type!r} isn't one core has"
    if not is_real_number(interval) or interval <= 0:
        return {}, f"its rounding interval {interval!r} isn't a positive number"
    structure: dict[str, Any] = {"type": rounding_type, "interval": interval}
    if rounding_type == "nearest":
        structure["halves"] = "even"
    return {"rounding": structure}, None


def _read_self_form(block: dict[str, Any], parameter: Parameter | None) -> TodaysForm:
    """Read ``parameter: self`` as a call of ``calculations.grow_at_own_rate``."""
    _check_keys(block, _FORM_KEYS | _SELF_KEYS, "uprating")
    arguments = {key: value for key, value in block.items() if key != "parameter"}
    calculated: dict[str, Any] = {"function": GROW_AT_OWN_RATE}
    if arguments:
        calculated["arguments"] = arguments
    problem = None
    for key in ("at_defined_interval", "start_instant"):
        if arguments.get(key):
            problem = f"`grow_at_own_rate` takes no `{key}`"
    if parameter is not None and parameter.metadata.get("interpolation") is not None:
        problem = (
            "its rate is measured on the parameter's interpolated values, which a "
            "function isn't given"
        )
    return TodaysForm(block, {"calculated": calculated}, problem)


def _read_base_form(block: dict[str, Any], parameter: Parameter | None) -> TodaysForm:
    """Read growth from a base amount, whose increase is rounded."""
    named = parameter if parameter is not None else Parameter("the parameter", {})
    base_instant, stated_value, floor = parse_uprating_base(named, block)
    period = block["base"]["period"]
    base: dict[str, Any] = {
        "period": period if isinstance(period, (int, str)) else str(base_instant)
    }
    amount = named(base_instant) if stated_value is None else stated_value
    law = [value for value in law_values(named) if value.value is not None]
    is_after_law = bool(law) and str(base_instant) > law[0].instant_str
    adds_amount = is_after_law and "rounding" not in block and is_real_number(amount)
    if stated_value is not None or adds_amount:
        # Today a base amount after the last law value is also a value of its own. The
        # structure adds it only for a stated amount or a rounded increase.
        base["value"] = amount
    structure: dict[str, Any] = {
        "index": {"parameter": block["parameter"]},
        "grow_from": {"base": base},
    }
    if "rounding" in block:
        interval, rounding_type = parse_increase_rounding(named, block["rounding"])
        structure["rounding"] = {
            "type": rounding_type,
            "interval": interval,
            "applies_to": "increase",
        }
    problem = None
    if floor:
        structure["limits"] = {"minimum": "base"}
        if is_real_number(amount) and amount < 0:
            problem = (
                "`floor` keeps the index from falling, which for a base amount below "
                "0 isn't a minimum"
            )
    return TodaysForm(block, structure, problem)


def _read_start_instant_form(
    block: dict[str, Any], parameter: Parameter | None
) -> TodaysForm:
    """Read growth from the parameter's own value at ``start_instant``."""
    rounding, problem = read_rounding(block)
    structure = {"index": {"parameter": block["parameter"]}, **rounding}
    try:
        start = str(instant_of(block["start_instant"]))
    except (AssertionError, TypeError, ValueError):
        return TodaysForm(block, structure, "its `start_instant` isn't a date")
    structure["grow_from"] = {"base": {"period": start}}
    if parameter is not None:
        law = law_values(parameter)
        last = next((value for value in law if value.value is not None), None)
        if law and law[0].value is None and law[0].instant_str <= start:
            problem = "the parameter has no value at its `start_instant`"
        elif last is not None and start < last.instant_str:
            problem = (
                "it adds values from its `start_instant` on, between the "
                "parameter's own values, and the structure adds them after the last"
            )
    return TodaysForm(block, structure, problem)


def _read_cadence_form(
    block: dict[str, Any], parameter: Parameter | None
) -> TodaysForm:
    """Read a value each year on one date, from the index a year apart."""
    cadence = block["at_defined_interval"]
    index: dict[str, Any] = {"parameter": block["parameter"]}
    rounding, problem = read_rounding(block)
    structure: dict[str, Any] = {"index": index, **rounding}
    if not isinstance(cadence, dict):
        return TodaysForm(block, structure, "`at_defined_interval` isn't a mapping")
    _check_keys(cadence, _CADENCE_KEYS, "at_defined_interval")
    try:
        options = construct_cadence_options(
            cadence, Parameter(str(block["parameter"]), {})
        )
    except (AttributeError, SyntaxError, ValueError) as error:
        return TodaysForm(block, structure, str(error))
    problem = problem or _cadence_problem(options)
    latest = [] if parameter is None else law_values(parameter)[:2]
    if latest[1:] and all(value.value is None for value in latest):
        problem = problem or "the parameter ends with more than one `null`"
    if problem is None:
        end, enactment = options["end"], options["enactment"]
        index["read"] = {"month": end.month, "day": end.day}
        if enactment.year > end.year:
            index["read"]["years_before"] = enactment.year - end.year
        index["values_start"] = {"month": enactment.month, "day": enactment.day}
        carried = (
            isinstance(block.get("rounding"), dict)
            and block["rounding"].get("carry_unrounded") is True
        )
        structure["grow_from"] = (
            "previous_value" if carried else "previous_rounded_value"
        )
    return TodaysForm(block, structure, problem)


def _cadence_problem(options: dict[str, Any]) -> str | None:
    """Return why the structure can't state a cadence, or None when it can."""
    if not {"start", "end", "enactment"} <= options.keys():
        return "its cadence lacks a `start`, `end` or `enactment`"
    start, end, enactment = options["start"], options["end"], options["enactment"]
    problems = {
        "the structure has no first date (`effective`)": "effective" in options,
        "the structure adds one value a year, not one a month or a day": (
            options.get("interval", "year") != "year"
        ),
        "its `enactment` doesn't come after its `end`": enactment <= end,
        "it grows by the index's change over a time other than one year": (
            (start.year + 1, start.month, start.day) != (end.year, end.month, end.day)
        ),
        "one of its dates is 29 February, which most years don't have": (
            _LEAP_DAY in {(end.month, end.day), (enactment.month, enactment.day)}
        ),
    }
    problem = next((reason for reason, applies in problems.items() if applies), None)
    if problem is None and not _keeps_its_days(start, end, enactment):
        problem = (
            "it doesn't read the index on the same day of every year, because the "
            "months between its dates have different lengths"
        )
    return problem


def _keeps_its_days(start: datetime, end: datetime, enactment: datetime) -> bool:
    """Whether a cadence's three dates stay on their days of the year in every year.

    The arithmetic of the form moves between them by a number of months and days.
    """
    for years in _LEAP_CYCLE:
        enacted, ended = (
            date.replace(year=date.year + years) for date in (enactment, end)
        )
        read = [enacted - relativedelta(enactment, date) for date in (start, end)]
        if (
            read != [date.replace(year=date.year + years) for date in (start, end)]
            or ended + relativedelta(enactment, end) != enacted
        ):
            return False
    return True


def grow_todays_form(
    form: TodaysForm, parameter: Parameter, index: Parameter
) -> list[ParameterAtInstant]:
    """Return the values that ``form`` adds to ``parameter``, by its own arithmetic.

    A parameter with no value gets none, except from a base amount.
    """
    if "base" in form.metadata:
        return base_mode_entries(parameter, index, form.metadata)
    if form.metadata.get("at_defined_interval"):
        if all(value.value is None for value in law_values(parameter)):
            return []
        return cadence_entries(parameter, index, form.metadata)
    return last_value_entries(parameter, index, form.metadata)


def todays_mapping(structure: Mapping[str, Any]) -> dict[str, Any]:
    """Return a rule in the structure as the mapping that today's forms write.

    ``structure`` is a rule as ``UpratingRule.to_dict`` gives it.

    Raises:
        ValueError: No form of today's gives the rule's values.

    """
    index = structure["index"]
    grow_from = structure.get("grow_from", "previous_value")
    rounding = dict(structure.get("rounding", {}))
    if structure.get("limits", {}).get("minimum") == "previous_value":
        _refuse("a minimum of the previous value")
    on_increase = rounding.pop("applies_to", "amount") == "increase"
    if isinstance(grow_from, dict) and (on_increase or not rounding):
        return _base_mapping(structure, rounding)
    if rounding.pop("halves", None) != "even" and rounding.get("type") == "nearest":
        _refuse("an amount rounded to the nearest with a half up")
    block: dict[str, Any] = {"parameter": index["parameter"]}
    if isinstance(grow_from, dict):
        block["start_instant"] = _start_instant(structure)
    elif "read" in index:
        block["at_defined_interval"] = _cadence_mapping(index)
        if grow_from == "previous_value":
            if not rounding:
                _refuse("unrounded yearly growth from the last value")
            rounding["carry_unrounded"] = True
    elif grow_from != "previous_value":
        _refuse("growth from the previous rounded value on the index's own dates")
    return block | ({"rounding": rounding} if rounding else {})


def _base_mapping(
    structure: Mapping[str, Any], rounding: dict[str, Any]
) -> dict[str, Any]:
    """Return growth from a base amount whose increase is rounded, or not rounded."""
    index, base = structure["index"], dict(structure["grow_from"]["base"])
    if "read" in index or "first_year" in base:
        _refuse("a base amount with a reading day or a first year")
    if rounding.pop("halves", "up") == "even":
        _refuse("the increase over a base amount rounded with a half to even")
    if "limits" in structure:
        if base.get("value", 0) < 0:
            _refuse("a minimum of a base amount below 0")
        base["floor"] = True
    block = {"parameter": index["parameter"], "base": base}
    return block | ({"rounding": rounding} if rounding else {})


def _start_instant(structure: Mapping[str, Any]) -> str:
    """Return the ``start_instant`` for growth from the parameter's own amount."""
    base = structure["grow_from"]["base"]
    if "limits" in structure or "read" in structure["index"] or set(base) != {"period"}:
        _refuse("a rounded amount grown from a stated base amount")
    return str(instant(base["period"]))


def _cadence_mapping(index: Mapping[str, Any]) -> dict[str, str]:
    """Return the ``at_defined_interval`` that reads the index on its day."""
    if "values_start" not in index:
        _refuse("yearly values up to the index's last year")
    read, values_start = index["read"], index["values_start"]
    if not {"month", "day"} <= read.keys():
        _refuse("a reading day that the tax-benefit system gives")
    end = f"0002-{read['month']:02}-{read['day']:02}"
    enactment = (
        f"{2 + read.get('years_before', 0):04}-"
        f"{values_start['month']:02}-{values_start['day']:02}"
    )
    if enactment <= end:
        _refuse("a value that starts on or before the day its index is read")
    cadence = {
        "start": f"0001-{read['month']:02}-{read['day']:02}",
        "end": end,
        "enactment": enactment,
    }
    if not _keeps_its_days(*(parse(date) for date in cadence.values())):
        _refuse(
            "a yearly reading whose dates move because the months between its dates "
            "have different lengths"
        )
    return cadence


def _refuse(rule: str) -> NoReturn:
    message = f"None of today's forms of `uprating` metadata states {rule}."
    raise ValueError(message)
