"""How a parameter's values grow with an index after its last law value.

``UpratingRule`` holds every rule in four parts: the index and when it is read
(``index``), the amount each value grows from (``grow_from``), the rounding
(``rounding``) and the limits on a value (``limits``). A parameter file states the
parts under ``metadata.uprating``, and a reform value under ``indexing``.

``read_uprating`` reads a file's block, in the structure or in one of the forms core
read before it, ``grow_values`` calculates the values, and ``ParameterDependencies``
says which parameters a change reaches. "Uprating" in docs/usage/parameters.md
describes every choice.
"""

from __future__ import annotations

import dataclasses
import math
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple

from policyengine_core.parameters._checked_values import (
    instant_of,
    is_real_number,
)
from policyengine_core.parameters._dated_values import is_calculated
from policyengine_core.parameters._reform_record import (
    copy_with_values,
    values_on_the_laws_dates,
)
from policyengine_core.parameters._todays_uprating_forms import (
    GROW_AT_OWN_RATE,
    TodaysForm,
    grow_todays_form,
    is_todays_form,
    read_rounding,
    read_todays_form,
)
from policyengine_core.parameters._uprating_rule import (
    CURRENT_LAW,
    FIRST_OF_JANUARY,
    Base,
    HasIndexReadingDay,
    IndexReading,
    Limits,
    MonthDay,
    PreviousRoundedValue,
    PreviousValue,
    ReadingDay,
    Rounding,
    UpratingRule,
    period_date,
    refuse,
)
from policyengine_core.parameters.calculated import (
    NOT_WITH_CALCULATED,
    CalculatedParameter,
    DatedValue,
)
from policyengine_core.parameters.operations._base_mode_uprating import (
    exact_decimal,
    get_base_value,
    round_half_up,
)
from policyengine_core.parameters.operations._last_value_uprating import law_values
from policyengine_core.parameters.operations._parameter_paths import (
    get_parameter_lookup_names,
    get_parameter_paths,
    get_scoped_uprating_dependency_names,
    get_uprating_parameter,
)
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping
    from fractions import Fraction

    from policyengine_core.parameters.parameter_node import ParameterNode

__all__ = [
    "CURRENT_LAW",
    "FIRST_OF_JANUARY",
    "Base",
    "CalculatedParameter",
    "IndexReading",
    "Limits",
    "MonthDay",
    "ParameterDependencies",
    "PreviousRoundedValue",
    "PreviousValue",
    "ReadingDay",
    "Rounding",
    "TodaysForm",
    "UpratingReading",
    "UpratingRule",
    "get_uprating_dependency_name",
    "grow_reform_value",
    "grow_values",
    "named_failure",
    "read_calculated",
    "read_uprating",
    "sort_parameters_by_uprating_dependencies",
]


class UpratingReading(NamedTuple):
    """What ``read_uprating`` reads from a parameter's ``uprating`` metadata."""

    rule: UpratingRule | CalculatedParameter
    """The rule, or for ``parameter: self`` the function that replaces it."""

    todays_form: TodaysForm | None
    """
    The form the block is in, when it is one that core read before the structure;
    ``grow_values`` keeps that form's arithmetic. None for the structure and for a
    plain path.
    """


def read_uprating(
    metadata: object,
    system: HasIndexReadingDay | None = None,
    parameter: Parameter | None = None,
) -> UpratingReading:
    """Read a parameter's ``uprating`` metadata into the four-part structure.

    Args:
        metadata: The block under ``metadata.uprating``: a plain path, the structure,
            or one of the forms core read before it.
        system: The system the parameter belongs to, whose ``index_reading_day`` is
            the day ``index.read`` leaves out; 1 January without one.
        parameter: The parameter, which errors name with its file.

    Raises:
        ValueError: The block has an unknown key, a choice that doesn't exist, or
            nothing that says which index the parameter grows with.

    """
    if parameter is None:
        return _read_block(metadata, system, None)
    with named_failure("uprate", parameter):
        return _read_block(metadata, system, parameter)


def _read_block(
    metadata: object, system: HasIndexReadingDay | None, parameter: Parameter | None
) -> UpratingReading:
    if isinstance(metadata, str) and metadata != "self":
        rule = UpratingRule(IndexReading(metadata), PreviousValue())
        return UpratingReading(rule, None)
    if not is_todays_form(metadata):
        return UpratingReading(_complete_rule(metadata, system), None)
    form = read_todays_form(metadata, parameter)
    if "calculated" in form.structure:
        calculated = CalculatedParameter.from_dict(form.structure["calculated"])
        return UpratingReading(calculated, form)
    if form.unstated is not None:
        index = IndexReading(form.structure["index"]["parameter"])
        rounding = _type_and_interval(form.structure)
        return UpratingReading(UpratingRule(index, PreviousValue(), rounding), form)
    return UpratingReading(_complete_rule(form.structure, system), form)


def _type_and_interval(structure: Mapping[str, Any]) -> Rounding | None:
    """Return the type and the interval of a structure's rounding, if it has one."""
    rounding = structure.get("rounding")
    if rounding is None:
        return None
    return Rounding(rounding["type"], rounding["interval"])


@contextmanager
def named_failure(action: str, parameter: Parameter) -> Iterator[None]:
    """Name ``parameter`` and its file in a ``ValueError`` that doesn't name them."""
    try:
        yield
    except ValueError as error:
        if str(error).startswith("Failed to"):
            raise
        file = f" (in {parameter.file_path})" if parameter.file_path else ""
        reason = str(error).removesuffix(".")
        message = f"Failed to {action} {parameter.name}{file}: {reason}."
        raise ValueError(message) from error


def _complete_rule(metadata: object, system: HasIndexReadingDay | None) -> UpratingRule:
    """Read the structure from a file: each part it needs, and defaults for the rest."""
    rule = UpratingRule.from_dict(metadata)
    if rule.index.parameter == CURRENT_LAW:
        refuse("`index.parameter` names no index, such as a price index's path")
    if rule.rounding is not None:
        _check_rounding_complete(rule.rounding)
    if isinstance(rule.grow_from, Base) and rule.grow_from.period is None:
        refuse("`grow_from.base` has no `period`")
    if rule.grow_from is None:
        rule = dataclasses.replace(rule, grow_from=PreviousValue())
    return rule.with_reading_day(getattr(system, "index_reading_day", FIRST_OF_JANUARY))


def _check_rounding_complete(rounding: Rounding) -> float:
    """Return the interval of a rounding that states its type and its interval."""
    if rounding.type is None or rounding.interval is None:
        refuse("`rounding` needs both `type` and `interval`")
    return rounding.interval


def grow_values(
    rule: UpratingRule,
    parameter: Parameter,
    index: Parameter,
    todays_form: TodaysForm | None = None,
) -> dict[str, float]:
    """Return the values that ``rule`` gives ``parameter`` after its last, by date.

    Args:
        rule: The rule, as ``read_uprating`` reads it from the parameter's file.
        parameter: The parameter. Its law values and those interpolated between them,
            never a value growth added before, give the amounts the rule grows from.
        index: The parameter that ``rule.index.parameter`` names, as
            ``with_the_laws_dates`` gives it.
        todays_form: The form the rule was read from, when ``read_uprating`` gives
            one: the values then come from that form's own arithmetic.

    Raises:
        ValueError: The index has no value where the rule first reads it, or the base
            amount isn't the parameter's own at that period.

    """
    if todays_form is not None:
        entries = grow_todays_form(todays_form, parameter, index)
        return {entry.instant_str: entry.value for entry in entries}
    law = law_values(parameter)
    last = next((entry for entry in law if entry.value is not None), None)
    if last is None:
        return {}
    levels = _index_levels(rule.index, index)
    amount = last.value
    if isinstance(rule.grow_from, Base):
        # A calculated value between two law values is interpolated, and a later one
        # is grown.
        ungrown = copy_with_values(
            parameter,
            [
                entry
                for entry in parameter.values_list
                if entry.source is not ValueSource.BACKDATED
                and (not is_calculated(entry) or entry.instant_str < last.instant_str)
            ],
        )
        base_instant = instant_of(levels.start_of(rule.grow_from.period))
        amount = get_base_value(ungrown, base_instant, rule.grow_from.value)
    start = DatedValue(last.instant_str, last.value)
    amount_date = _amount_date(rule, levels, start)
    amount_level = levels.level(amount_date)
    if amount_level is None:
        refuse(
            f"Failed to uprate using {index.name} at {amount_date} for "
            f"{parameter.name} because the uprating parameter is not defined at "
            f"{amount_date}."
        )
    grown_from = _GrownFrom(amount, amount_date, amount_level)
    ended = law[0].instant_str if law[0].value is None else None
    grown = _grow(rule, levels, start, grown_from, ended)
    stated = {entry.instant_str for entry in law}
    return {date: value for date, value in grown.items() if date not in stated}


def grow_reform_value(
    rule: UpratingRule,
    parameter: Parameter,
    index: Parameter,
    change: DatedValue,
    reading_day: tuple[int, int] = FIRST_OF_JANUARY,
) -> dict[str, float]:
    """Return the values that a reform value takes after its start, by date.

    There are none, so the value stays as the reform sets it, when the index has no
    value or 0 on the date growth is measured from.

    Args:
        rule: The reform value's ``indexing``. What it leaves out takes its default:
            growth from the change's own year, from the year after it, and the
            rounding the parameter's file declares, else whole units, or cents for an
            amount with cents.
        parameter: The parameter that the reform changes.
        index: The index, as ``with_the_laws_dates`` gives it; for ``current_law`` the
            parameter's own current-law values.
        change: The date the change starts and the value it sets, which is always the
            base amount.
        reading_day: The system's ``index_reading_day``.

    Raises:
        ValueError: The value isn't a number, or the rule's years or base amount don't
            go with the change.

    """
    if not is_real_number(change.value):
        refuse(
            f"Only a number can be indexed, and {parameter.name} is set to "
            f"{change.value!r}."
        )
    rule = _rule_for_change(rule, parameter, change).with_reading_day(reading_day)
    levels = _index_levels(rule.index, index)
    amount_date = _amount_date(rule, levels, change)
    amount_level = levels.level(amount_date)
    if not amount_level:
        return {}
    grown_from = _GrownFrom(change.value, amount_date, amount_level)
    return _grow(rule, levels, change, grown_from)


def _rule_for_change(
    rule: UpratingRule, parameter: Parameter, change: DatedValue
) -> UpratingRule:
    """Return a reform value's rule with the parts it leaves out."""
    grow_from = Base() if rule.grow_from is None else rule.grow_from
    if isinstance(grow_from, Base):
        grow_from = _base_for_change(grow_from, parameter.name, change)
    stated = rule.rounding or Rounding()
    declared = _declared_rounding(parameter)
    whole_units = 1 if float(change.value).is_integer() else 0.01
    return UpratingRule(
        index=dataclasses.replace(rule.index, read=rule.index.read or ReadingDay()),
        grow_from=grow_from,
        rounding=dataclasses.replace(
            stated,
            type=stated.type or declared.type or "nearest",
            interval=stated.interval or declared.interval or whole_units,
        ),
        limits=rule.limits,
    )


def _base_for_change(base: Base, name: str, change: DatedValue) -> Base:
    """Return a reform value's base: its own amount, before the first year grown."""
    start_year = int(change.date[:4])
    first_year = base.first_year or start_year + 1
    period = start_year if base.period is None else base.period
    problem = None
    if base.value is not None and not math.isclose(
        base.value, change.value, rel_tol=1e-9
    ):
        problem = (
            f"`value` {base.value!r} isn't the value the reform sets, "
            f"{change.value!r}; leave it out"
        )
    elif first_year <= start_year:
        problem = (
            f"`first_year` {first_year} isn't after the change's year, {start_year}"
        )
    elif int(period_date(period)[:4]) >= first_year:
        problem = f"`period` {period} isn't before the first year grown, {first_year}"
    if problem is not None:
        refuse(
            f"Failed to index the reform value of {name}: `grow_from.base`'s {problem}."
        )
    return Base(period, change.value, first_year)


def _declared_rounding(parameter: Parameter) -> Rounding:
    """Return the rounding that the parameter's own file states, or an empty one.

    For growth at the parameter's own rate, that is the function's ``rounding``.
    """
    metadata = parameter.metadata.get("uprating")
    rule = (
        read_calculated(parameter)
        if metadata is None
        else read_uprating(metadata, None, parameter).rule
    )
    rounding = None
    if isinstance(rule, UpratingRule):
        rounding = rule.rounding
    elif rule is not None and rule.function == GROW_AT_OWN_RATE:
        structure, _ = read_rounding(rule.arguments)
        rounding = _type_and_interval(structure)
    return rounding or Rounding()


class _OwnDates:
    """The index's levels when a value starts on each of the index's own dates."""

    def __init__(self, index: Parameter) -> None:
        self.index = index

    def start_of(self, period: int | str | None) -> str:
        return period_date(period)

    def level(self, date: str) -> float | None:
        return self.index(date)

    def after(self, date: str) -> Iterator[tuple[str, float | None]]:
        for entry in reversed(self.index.values_list):
            if entry.instant_str > date:
                yield entry.instant_str, entry.value


class _YearlyDates:
    """The index's levels when a value starts on one day of each year."""

    def __init__(
        self, reading: IndexReading, read: ReadingDay, index: Parameter
    ) -> None:
        self.index = index
        self.years_before = read.years_before
        self.reading_day = f"{read.month:02}-{read.day:02}"
        month, day = reading.values_start or FIRST_OF_JANUARY
        self.start_day = f"{month:02}-{day:02}"
        last_date = index.values_list[0].instant_str if index.values_list else "0000"
        self.last_year = int(last_date[:4])
        if reading.values_start is not None:
            self.last_year += read.years_before - (self.reading_day > last_date[5:])

    def start_of(self, period: int | str | None) -> str:
        if str(period).isdecimal():
            return f"{int(str(period)):04}-{self.start_day}"
        return period_date(period)

    def level(self, date: str) -> float | None:
        return self._level_for(self._year_in_force(date))

    def after(self, date: str) -> Iterator[tuple[str, float | None]]:
        for year in range(self._year_in_force(date) + 1, self.last_year + 1):
            yield f"{year:04}-{self.start_day}", self._level_for(year)

    def _year_in_force(self, date: str) -> int:
        return int(date[:4]) - (date[5:] < self.start_day)

    def _level_for(self, year: int) -> float | None:
        return self.index(f"{year - self.years_before:04}-{self.reading_day}")


def _index_levels(reading: IndexReading, index: Parameter) -> _OwnDates | _YearlyDates:
    if reading.read is None:
        return _OwnDates(index)
    return _YearlyDates(reading, reading.read, index)


def _amount_date(
    rule: UpratingRule, levels: _OwnDates | _YearlyDates, start: DatedValue
) -> str:
    """Return the date of the index level that the first amount goes with."""
    if isinstance(rule.grow_from, Base):
        return levels.start_of(rule.grow_from.period)
    return start.date


class _GrownFrom(NamedTuple):
    """The amount that values grow from, and the index's level that goes with it."""

    amount: float
    date: str
    level: float


def _grow(
    rule: UpratingRule,
    levels: _OwnDates | _YearlyDates,
    start: DatedValue,
    grown_from: _GrownFrom,
    end: str | None = None,
) -> dict[str, float]:
    """Return the values after ``start``, by date.

    ``grown_from`` has the base amount, or for the other choices the start's own value.
    The values stop before ``end``, the date the parameter ends, if it does.
    """
    base = rule.grow_from if isinstance(rule.grow_from, Base) else None
    amount, amount_date, amount_level = grown_from
    minimum = rule.limits.minimum
    previous = start.value
    grown: dict[str, float] = {}
    for date, level in levels.after(start.date):
        if end is not None and date >= end:
            break
        if level is None or (base and not _is_grown(rule, base, date, amount_date)):
            continue
        if base and date == amount_date:
            value = float(amount)
        else:
            value = _grown_amount(rule.rounding, amount, amount_level, level)
        if minimum is not None:
            value = max(value, float(amount) if minimum == "base" else previous)
        grown[date] = previous = value
        if isinstance(rule.grow_from, PreviousRoundedValue):
            amount, amount_level = value, level
    return grown


def _is_grown(rule: UpratingRule, base: Base, date: str, base_date: str) -> bool:
    """Return whether a value from a base amount starts on ``date``.

    None starts before the base period or before ``first_year``. On the base period's
    own date the amount is the value either way: a rule that states the amount or
    rounds its increase adds it there, and another leaves the parameter's own, as the
    older forms ``base`` and ``start_instant`` do.
    """
    if base.first_year is not None and int(date[:4]) < base.first_year:
        return False
    rounds_increase = (
        rule.rounding is not None and rule.rounding.applies_to == "increase"
    )
    return date > base_date or (
        date == base_date and (base.value is not None or rounds_increase)
    )


def _whole_steps(rounding: Rounding) -> Callable[[Fraction], int]:
    """Return the function that rounds a number of intervals to a whole one."""
    if rounding.type == "nearest":
        return round if rounding.halves == "even" else round_half_up
    return math.ceil if rounding.type == "upwards" else math.floor


def _grown_amount(
    rounding: Rounding | None, amount: float, start: float, end: float
) -> float:
    """Return ``amount`` times ``end / start``, rounded.

    A rounded amount is exact: each number counts as the decimal it prints as. Without
    rounding the product is a float's, as core has always calculated it.
    """
    if start == 0:
        if amount == 0:
            return 0.0
        refuse("Cannot uprate a nonzero amount from a zero index")
    if rounding is None or math.isinf(amount):
        return amount * (end / start)
    exact_amount = exact_decimal(amount)
    grown = exact_amount * exact_decimal(end) / exact_decimal(start)
    interval = _check_rounding_complete(rounding)
    step = exact_decimal(interval)
    whole_steps = _whole_steps(rounding)
    if rounding.applies_to == "increase":
        return float(exact_amount + whole_steps((grown - exact_amount) / step) * step)
    count = whole_steps(grown / step)
    if rounding.type == "nearest" and isinstance(interval, int):
        return count * interval
    return float(count * step)


def get_uprating_dependency_name(parameter: Parameter) -> str | None:
    """Return the name of the index that ``parameter``'s uprating metadata names.

    Returns ``None`` when the parameter has no uprating metadata or grows at its own
    rate (``"self"``), and raises ``ValueError`` when the metadata names no index.
    """
    metadata = parameter.metadata.get("uprating")
    if metadata is None:
        return None
    if (
        is_todays_form(metadata)
        and isinstance(metadata, dict)
        and "index" not in metadata
        and not isinstance(metadata.get("parameter"), str)
    ):
        refuse(
            f"Failed to uprate {parameter.name}: its uprating metadata "
            f"{metadata!r} has no `parameter` that names an index."
        )
    rule = read_uprating(metadata, None, parameter).rule
    return rule.index.parameter if isinstance(rule, UpratingRule) else None


def read_calculated(parameter: Parameter) -> CalculatedParameter | None:
    """Return the function that a parameter's ``calculated`` metadata names, if any.

    Raises:
        ValueError: The metadata isn't valid, or the parameter has ``uprating``
            metadata too.

    """
    metadata = parameter.metadata.get("calculated")
    if metadata is None:
        return None
    with named_failure("calculate", parameter):
        for key in NOT_WITH_CALCULATED:
            if parameter.metadata.get(key) is not None:
                refuse(f"it has both `calculated` and `{key}` metadata")
        return CalculatedParameter.from_dict(metadata)


def dependency_names(parameter: Parameter) -> tuple[str, ...]:
    """Return the names of the parameters that ``parameter``'s values depend on."""
    indexes = [
        change.indexing.index.parameter
        for change in parameter.reform_values
        if change.indexing is not None
    ]
    calculated = read_calculated(parameter)
    names = (
        [get_uprating_dependency_name(parameter)]
        if calculated is None
        else calculated.inputs
    )
    return tuple(
        name
        for name in dict.fromkeys([*names, *indexes])
        if name is not None and name != CURRENT_LAW
    )


def has_calculated_values(parameter: Parameter) -> bool:
    """Whether metadata or a reform's indexing gives ``parameter`` later values."""
    return parameter.metadata.get("uprating") is not None or follows_own_changes(
        parameter
    )


def follows_own_changes(parameter: Parameter) -> bool:
    """Whether a reform's change to ``parameter`` can change its later values too.

    A function can read the change, and a change can state how it is indexed. A grown
    parameter keeps the law's values outside the change's own dates.
    """
    return parameter.metadata.get("calculated") is not None or any(
        change.indexing is not None for change in parameter.reform_values
    )


def sort_parameters_by_uprating_dependencies(
    parameters: list[Parameter],
    parameter_paths: dict[int, str] | None = None,
) -> list[Parameter]:
    """Return the parameters that grow or are calculated, each after what it uses.

    An index or an input that is itself one of these parameters comes before the
    parameters that use it. Otherwise the order follows the parameters' names. Raises
    ``ValueError`` naming the parameters of a cycle of dependencies.
    """
    if parameter_paths is None:
        parameter_paths = {}
    parameters_to_uprate = [
        parameter for parameter in parameters if has_calculated_values(parameter)
    ]
    parameters_by_name = {}
    for parameter in parameters_to_uprate:
        for name in get_parameter_lookup_names(parameter, parameter_paths):
            parameters_by_name.setdefault(name, []).append(parameter)
    ordered_parameters = []
    visited = set()
    visiting = []
    visiting_ids = set()

    def visit(parameter: Parameter) -> None:
        parameter_id = id(parameter)
        if parameter_id in visited:
            return
        if parameter_id in visiting_ids:
            raise _uprating_cycle_error(visiting, parameter)
        visiting.append(parameter)
        visiting_ids.add(parameter_id)
        for dependency in _uprating_dependencies(
            parameter, parameters_by_name, parameter_paths
        ):
            visit(dependency)
        visiting.pop()
        visiting_ids.remove(parameter_id)
        visited.add(parameter_id)
        ordered_parameters.append(parameter)

    for parameter in sorted(parameters_to_uprate, key=lambda p: p.name):
        visit(parameter)

    return ordered_parameters


def _uprating_cycle_error(
    visiting: list[Parameter], parameter: Parameter
) -> ValueError:
    """Return the error for a parameter met again while its uprating is followed."""
    parameter_id = id(parameter)
    cycle_start = next(
        index
        for index, visiting_parameter in enumerate(visiting)
        if id(visiting_parameter) == parameter_id
    )
    cycle = [*visiting[cycle_start:], parameter]
    return ValueError(
        "Cyclic uprating dependency detected: "
        + " -> ".join(parameter.name for parameter in cycle)
    )


def _uprating_dependencies(
    parameter: Parameter,
    parameters_by_name: dict[str, list[Parameter]],
    parameter_paths: dict[int, str],
) -> list[Parameter]:
    """Return the parameters to calculate first that the parameter uses.

    A name is looked up in the parameter's own subtree first, then as written; the
    first that names parameters to calculate gives them.
    """
    dependencies = []
    for dependency_name in dependency_names(parameter):
        for scoped_dependency_name in get_scoped_uprating_dependency_names(
            parameter,
            dependency_name,
            parameter_paths,
        ):
            named = parameters_by_name.get(scoped_dependency_name, [])
            if named:
                dependencies.extend(named)
                break
    return dependencies


def with_the_laws_dates(index: Parameter) -> Parameter:
    """Return an index as growth reads it, with a value on each of the law's dates.

    See :func:`values_on_the_laws_dates`. Without a reform's change, or a later build
    step's, that is the index itself.
    """
    values = values_on_the_laws_dates(index)
    if values is index.values_list:
        return index
    return copy_with_values(index, values)


def used_parameter(
    root: ParameterNode,
    parameter: Parameter,
    name: str,
    parameter_paths: dict[int, str],
) -> Parameter:
    """Return the index or input ``name`` that ``parameter``'s metadata names.

    Raises:
        ValueError: The tree has nothing of that name, or a folder or a scale.

    """
    used = get_uprating_parameter(root, parameter, name, parameter_paths)
    if not isinstance(used, Parameter):
        refuse(f"{parameter.name} uses {name}, and {name} is not a parameter.")
    return used


class ParameterDependencies:
    """What each growing or calculated parameter of a tree uses, in one order.

    It holds paths and no parameter, so it answers for a clone of the tree too.
    """

    def __init__(self, root: ParameterNode) -> None:
        """Read the metadata of every parameter under ``root``.

        Raises:
            ValueError: A parameter's metadata isn't valid, names something that isn't
                a parameter of the tree, or is part of a cycle, whose parameters the
                error names.

        """
        paths = get_parameter_paths(root)
        parameters = [
            parameter
            for parameter in root.get_descendants()
            if isinstance(parameter, Parameter)
        ]
        self._paths = frozenset(paths.values())
        self._following_own_changes: set[str] = set()
        self._used_paths: dict[str, frozenset[str]] = {}
        for parameter in sort_parameters_by_uprating_dependencies(parameters, paths):
            path = paths[id(parameter)]
            self._used_paths[path] = frozenset(
                paths[id(used_parameter(root, parameter, name, paths))]
                for name in dependency_names(parameter)
            )
            if follows_own_changes(parameter):
                self._following_own_changes.add(path)

    @property
    def order(self) -> tuple[str, ...]:
        """The paths that grow or are calculated, each after what it uses."""
        return tuple(self._used_paths)

    def dependents(self, paths: Iterable[str]) -> list[str]:
        """Return the paths to calculate again after a change to ``paths``, in order.

        Those are the parameters that grow with a changed one or have it as an input,
        directly or through others, and each changed parameter whose later values can
        follow its own changes: a calculated one, or one that a reform indexes.

        Raises:
            ValueError: A path names no parameter of the tree.

        """
        changed = set(paths)
        unknown = sorted(changed - self._paths)
        if unknown:
            refuse(f"No parameter has the path {', '.join(unknown)}.")
        reached = set(changed)
        ordered = []
        for path, used_paths in self._used_paths.items():
            follows_itself = path in changed and path in self._following_own_changes
            if follows_itself or not reached.isdisjoint(used_paths):
                reached.add(path)
                ordered.append(path)
        return ordered
