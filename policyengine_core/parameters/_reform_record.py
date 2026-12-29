"""What a parameter keeps of a reform's changes, and of the build steps after them.

A parameter's ``values_list`` holds what it reads: the law's values with a
reform's changes in them. The parameter also keeps the changes, and the dated
values without them, so growth, interpolation and backdating can start from the
law's values and the changes apply on top again.

These functions belong to :class:`.Parameter`, the build steps and growth. A
country package reads ``Parameter.stated_values``, ``reform_values`` and
``values_before_steps`` instead.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import operator
import threading
from contextvars import ContextVar
from typing import TYPE_CHECKING, NamedTuple, cast

from policyengine_core.parameters._dated_values import (
    KeptValues,
    RecordedValues,
    ValueRecord,
    as_written,
    ends_with_copied_value,
    law_entries,
    same_values,
    values_after_reform,
    without_copied_values,
)
from policyengine_core.parameters._edited_values import law_and_changes
from policyengine_core.parameters._tree_state import (
    raise_own_tree_version,
    top_of_tree,
)
from policyengine_core.parameters.at_instant_like import AtInstantLike
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import Any

    from policyengine_core.parameters._dated_values import DatedValues
    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_change import ParameterChange

RECORDS_REFORM = "_records_reform_changes"
"""The attribute, on a tree's top node, that says writes are a reform's."""

_RECORD = "_value_record"
"""The attribute, on a parameter, that holds its :class:`.ValueRecord`."""

_WORKED_OUT_FROM = "_worked_out_from"
"""The attribute, on a parameter, that holds the reform's changes that core last
worked out other values from."""

_SHARES_VALUES = "_shares_dated_values"
"""The attribute, on a clone, that says that it can hold dated values that belong to
the parameter it was cloned from."""


# ----- Whose writes a tree records ----- #


def record_writes_as_reform(tree: AtInstantLike | None) -> None:
    """Let ``Parameter.update`` record what it writes in ``tree`` as a reform's.

    ``tree`` is the tree's top node, or ``None`` for a system without
    parameters. Its clones and copies record as it does.
    """
    if tree is not None:
        vars(tree)[RECORDS_REFORM] = True


def writes_are_reform(member: AtInstantLike) -> bool:
    """Whether what ``Parameter.update`` writes in this tree is a reform's."""
    return bool(vars(top_of_tree(member)).get(RECORDS_REFORM, False))


# ----- Whose dated values a clone holds ----- #

_clones_share_values: ContextVar[bool] = ContextVar(
    "policyengine_core_clones_share_dated_values", default=False
)

# Reentrant, as copying can set off the garbage collector, and with it other code.
_taking_own_values = threading.RLock()


@contextlib.contextmanager
def sharing_dated_values() -> Iterator[None]:
    """Let the clones made in the block hold the dated values of their originals.

    A country's law can have a million of them, and a reform changes few. Such a
    clone has lists of its own. It gets dated values of its own too, with
    :func:`take_own_values`, before code outside core can reach one or core changes
    one in place.
    """
    earlier = _clones_share_values.set(True)
    try:
        yield
    finally:
        _clones_share_values.reset(earlier)


def give_own_values(clone: Parameter) -> None:
    """Give ``clone``, which has its original's attributes, values of its own.

    Inside :func:`sharing_dated_values`, only the lists are its own.
    """
    attributes = vars(clone)
    attributes.pop(_SHARES_VALUES, None)
    copy_list: Callable[[DatedValues], DatedValues] = _clones
    if _clones_share_values.get() and holds_values(clone):
        attributes[_SHARES_VALUES] = True
        copy_list = list
    attributes["values_list"] = copy_list(held_values(clone))
    _copy_record_list(attributes, copy_list)


def take_own_values(parameter: Parameter) -> None:
    """Give a clone copies of the dated values that it shares, if it shares any."""
    attributes = vars(parameter)
    if _SHARES_VALUES not in attributes:
        return
    with _taking_own_values:
        # Another thread can have done it since.
        if _SHARES_VALUES in attributes:
            attributes["values_list"] = _clones(attributes["values_list"])
            _copy_record_list(attributes, _clones)
            # Last, so that whoever finds it gone finds the copies in place.
            del attributes[_SHARES_VALUES]


def _copy_record_list(
    attributes: dict[str, Any], copy_list: Callable[[DatedValues], DatedValues]
) -> None:
    record = attributes.get(_RECORD)
    if record is not None:
        attributes[_RECORD] = dataclasses.replace(
            record, without_reform=copy_list(record.without_reform)
        )


def _clones(values: DatedValues) -> DatedValues:
    return [value.clone() for value in values]


def holds_values(parameter: Parameter) -> bool:
    """Whether ``values_list`` is the list that the parameter itself holds.

    A country's subclass can define ``values_list`` as another parameter's list, as
    policyengine-uk does for its old National Insurance paths. Core reads and writes
    such a parameter through that property, and never shares its dated values.
    """
    return _has_cores_values_list(type(parameter))


@functools.cache
def _has_cores_values_list(parameter_class: type[Parameter]) -> bool:
    """Whether no other class than ``Parameter`` defines ``values_list``."""
    return sum("values_list" in vars(cls) for cls in parameter_class.__mro__) == 1


def held_values(parameter: Parameter) -> DatedValues:
    """Return ``values_list`` as it is, for code of core's own.

    The dated values in it can be another parameter's (see
    :func:`sharing_dated_values`), so such code changes none of them in place without
    :func:`take_own_values`. It can change the list. For any other code
    ``Parameter.values_list`` makes the dated values the parameter's own first.
    """
    if holds_values(parameter):
        return vars(parameter)["values_list"]
    return parameter.values_list


def write_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` without raising the tree's version.

    ``values`` can hold dated values that the parameter shares, so whether it shares
    any stays as it is.
    """
    vars(parameter)["values_list"] = values


def set_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` in a build step of core's own."""
    if holds_values(parameter):
        write_values(parameter, values)
        raise_own_tree_version(parameter)
    else:
        parameter.values_list = values


def assign_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` for code outside core, whose dated values are its own."""
    attributes = vars(parameter)
    with _taking_own_values:
        if attributes.get(_SHARES_VALUES):
            _copy_record_list(attributes, _clones)
        write_values(parameter, values)
        raise_own_tree_version(parameter)
        attributes.pop(_SHARES_VALUES, None)


def still_holds_values_of(clone: Parameter, original: Parameter) -> bool:
    """Whether a clone that shares dated values has the ones it was made with.

    ``True`` means that nothing has written to it, or read ``values_list``, since. A
    parameter that shows another's values reads them, so it never has the same ones.
    """
    record, original_record = vars(clone).get(_RECORD), vars(original).get(_RECORD)
    if record is None or original_record is None:
        return record is original_record and same_objects(
            held_values(clone), held_values(original)
        )
    return (
        record.written is original_record.written
        and record.changes is original_record.changes
        and same_objects(record.without_reform, original_record.without_reform)
        and same_objects(held_values(clone), held_values(original))
    )


def same_objects(first: list[Any], second: list[Any]) -> bool:
    """Whether two lists hold the same objects, and not only equal ones."""
    return len(first) == len(second) and all(map(operator.is_, first, second))


# ----- A reform's changes ----- #


def record_of(parameter: Parameter) -> ValueRecord | None:
    """Return what ``values_list`` was made from, or ``None`` if it is the law's.

    Where other code has changed that list since core wrote it, the record is
    brought up to date with the change first.
    """
    record = vars(parameter).get(_RECORD)
    if record is None or record.written == as_written(held_values(parameter)):
        return record
    # A dated value that has become the reform's is marked as its.
    take_own_values(parameter)
    record = vars(parameter)[_RECORD]
    law, changes = law_and_changes(parameter.name, held_values(parameter), record)
    _keep_record(parameter, law, changes, changed_by_steps=record.changed_by_steps)
    return vars(parameter).get(_RECORD)


def _keep_record(
    parameter: Parameter,
    without_reform: DatedValues,
    changes: tuple[ParameterChange, ...],
    *,
    changed_by_steps: bool,
) -> None:
    """Keep what ``values_list`` was made from, unless it is the law's as it is."""
    if changes or changed_by_steps:
        vars(parameter)[_RECORD] = ValueRecord(
            without_reform=without_reform,
            changes=changes,
            changed_by_steps=changed_by_steps,
            written=as_written(held_values(parameter)),
        )
    else:
        vars(parameter).pop(_RECORD, None)


def values_without_reform(parameter: Parameter) -> DatedValues:
    """Return the law's dated values, from before the steps that run again."""
    record = record_of(parameter)
    return held_values(parameter) if record is None else record.without_reform


def stated_values(parameter: Parameter) -> DatedValues:
    """Return the law's own dated values, for code of core's own that reads them.

    ``Parameter.stated_values`` says which these are.
    """
    return law_entries(values_without_reform(parameter))


def write_reform(
    parameter: Parameter,
    values: DatedValues,
    without_reform: DatedValues,
    changes: tuple[ParameterChange, ...],
    *,
    changed_by_steps: bool = False,
) -> None:
    """Store the values a reform leaves, and what they were made from.

    One dated value can be in both lists. A parameter that shares any would get two
    copies of it later, and an edit of one wouldn't show in the other. So whoever
    calculates ``values`` from ``without_reform`` calls :func:`take_own_values` first.
    """
    write_values(parameter, values)
    _keep_record(parameter, without_reform, changes, changed_by_steps=changed_by_steps)


def drop_reform_values(parameter: Parameter) -> None:
    """Go back to the dated values from before a reform's changes."""
    record = record_of(parameter)
    if record is not None and record.changes:
        set_values(parameter, record.without_reform)
        vars(parameter).pop(_RECORD)


def take_values_of(parameter: Parameter, original: Parameter) -> None:
    """Give ``parameter`` a copy of ``original``'s dated values, as the law's.

    It then has no reform's change, but keeps what was worked out from it
    (:func:`worked_out_from`).
    """
    assign_values(parameter, _clones(held_values(original)))
    vars(parameter).pop(_RECORD, None)


def note_worked_out_from(parameters: Iterable[Parameter]) -> None:
    """Note that other values now follow from these parameters' changes.

    Values that grow or are calculated from a parameter don't follow what a
    reform changes in it afterwards, on a system that is already built.
    """
    for parameter in parameters:
        changes = parameter.reform_values
        if changes:
            vars(parameter)[_WORKED_OUT_FROM] = changes
        else:
            vars(parameter).pop(_WORKED_OUT_FROM, None)


def worked_out_from(parameter: Parameter) -> tuple[ParameterChange, ...]:
    """Return the changes to ``parameter`` that other values follow from.

    They stay when a reform later replaces the parameter's values.
    """
    return vars(parameter).get(_WORKED_OUT_FROM, ())


@contextlib.contextmanager
def leaving_out_reform_values(parameter: Parameter) -> Iterator[None]:
    """Leave a reform's changes out of ``values_list`` for the block's length.

    What the block adds to the list belongs to the law. The changes apply on
    top of it again afterwards. After a build step that runs again has changed
    the list, the reform's changes stay in it, since only the step can tell
    them apart: see :func:`go_back_before_steps`.
    """
    record = record_of(parameter)
    if record is None or not record.changes or record.changed_by_steps:
        yield
        return
    take_own_values(parameter)
    law = values_without_reform(parameter)
    write_reform(parameter, list(law), law, ())
    try:
        yield
    finally:
        law = held_values(parameter)
        changed = values_after_reform(
            law, record.changes, parameter_name=parameter.name
        )
        write_reform(parameter, changed, law, record.changes)


# ----- The build steps that run again after changes ----- #


def values_before_steps(parameter: Parameter) -> DatedValues:
    """Return the dated values from before those steps, or ``values_list``."""
    record = record_of(parameter)
    if record is None or not record.changed_by_steps:
        return held_values(parameter)
    return values_after_reform(
        record.without_reform, record.changes, parameter_name=parameter.name
    )


def values_on_the_laws_dates(parameter: Parameter) -> DatedValues:
    """Return the values that growth reads, with one on each of the law's dates.

    A reform's change removes the law's values from the days it covers. Here the
    value in effect is stated on each of their dates too, so a parameter that grows
    or is calculated from this one still has a value on every date that it has
    without the reform. As when the system is built, the values are those from before
    the build steps that run again after changes, without a first value copied to an
    earlier date: where a reform's change ends on such a day, the value is ``None``.
    """
    values = values_before_steps(parameter)
    law = values_without_reform(parameter)
    if law is values and not ends_with_copied_value(values):
        return values
    values_by_date = {entry.instant_str: entry for entry in values}
    law_dates = {entry.instant_str for entry in without_copied_values(law)}
    entries: DatedValues = []
    for date in sorted(law_dates.union(values_by_date)):
        entry = values_by_date.get(date)
        if entry is None and entries:
            entry = entries[-1].clone()
            entry.instant_str = date
        elif entry is not None and entry.source is ValueSource.BACKDATED:
            ended = ParameterAtInstant(parameter.name, date, {"value": None})
            entry = ended if entries else None
        if entry is not None:
            entries.append(entry)
    return entries[::-1]


def copy_with_values(parameter: Parameter, values: DatedValues) -> Parameter:
    """Return a shallow copy of the parameter that has only ``values``, as its law's."""
    # ``Parameter.__copy__`` would copy the dated values that the parameter shares.
    copied = cast("Parameter", AtInstantLike.__copy__(parameter))
    write_reform(copied, values, values, ())
    return copied


def is_changed_by_steps(parameter: Parameter) -> bool:
    """Whether those steps changed the parameter."""
    record = vars(parameter).get(_RECORD)
    return record is not None and record.changed_by_steps


class ValuesAfterSteps(NamedTuple):
    """What ``go_back_before_steps`` takes from a parameter, to be put back."""

    values: DatedValues
    shares_values: bool


def go_back_before_steps(parameter: Parameter) -> ValuesAfterSteps | None:
    """Let the parameter read as before those steps, and return the later values.

    ``None``, and no change, for a parameter those steps left as it was.
    """
    record = record_of(parameter)
    if record is None or not record.changed_by_steps:
        return None
    after_steps = ValuesAfterSteps(
        held_values(parameter), _SHARES_VALUES in vars(parameter)
    )
    write_reform(
        parameter,
        values_before_steps(parameter),
        record.without_reform,
        record.changes,
    )
    return after_steps


def go_forward_after_steps(parameter: Parameter, after_steps: ValuesAfterSteps) -> None:
    """Undo ``go_back_before_steps``, with what it returned."""
    write_reform(
        parameter,
        after_steps.values,
        values_without_reform(parameter),
        parameter.reform_values,
        changed_by_steps=True,
    )
    if after_steps.shares_values:
        # A country's function can have read the parameter since, which then got
        # copies of the other dated values only.
        vars(parameter)[_SHARES_VALUES] = True


def recorded_values(parameter: Parameter) -> RecordedValues:
    """Return what the parameter holds, for ``record_step_values``."""
    record = record_of(parameter)
    values = KeptValues(held_values(parameter))
    return RecordedValues(
        values,
        values if record is None else KeptValues(record.without_reform),
        changes=() if record is None else record.changes,
        changed_by_steps=record is not None and record.changed_by_steps,
        shares_values=_SHARES_VALUES in vars(parameter),
    )


def record_step_values(parameter: Parameter, before: RecordedValues) -> None:
    """Mark what a step wrote as calculated, and keep what it was made from.

    A step can assign a new list, change dated values in place, or call
    ``Parameter.update``, which counts as a reform's change until it is taken
    back here.
    """
    earlier_values = before.values.as_they_were()
    # The same objects have the same sources.
    if not same_objects(held_values(parameter), earlier_values):
        _mark_what_a_step_wrote(parameter, earlier_values)
    _keep_record(
        parameter,
        before.without_reform.as_they_were(),
        before.changes,
        changed_by_steps=before.changed_by_steps
        or not same_values(held_values(parameter), earlier_values),
    )
    if before.shares_values and _SHARES_VALUES not in vars(parameter):
        # The step read or assigned the values, so they are the parameter's own by
        # now. The record has those from before the step.
        _copy_record_list(vars(parameter), _clones)


def _mark_what_a_step_wrote(parameter: Parameter, earlier_values: DatedValues) -> None:
    """Mark each dated value as calculated, unless the parameter had it already."""
    earlier_by_date = {value.instant_str: value for value in earlier_values}
    sources = []
    for value in held_values(parameter):
        earlier = earlier_by_date.get(value.instant_str)
        if earlier is not None and same_values([earlier], [value]):
            sources.append(earlier.source)
        else:
            sources.append(ValueSource.CALCULATED)
    if [value.source for value in held_values(parameter)] == sources:
        return
    take_own_values(parameter)
    for value, source in zip(held_values(parameter), sources, strict=True):
        if value.source is not source:
            value.source = source
