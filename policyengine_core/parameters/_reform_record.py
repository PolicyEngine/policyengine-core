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
import itertools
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
from policyengine_core.parameters._edited_values import (
    as_the_laws,
    changes_in_a_list,
    law_and_changes,
)
from policyengine_core.parameters._tree_state import (
    raise_own_tree_version,
    raise_tree_version,
    top_of_tree,
)
from policyengine_core.parameters.at_instant_like import AtInstantLike
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import Any

    from policyengine_core.parameters._dated_values import DatedValues, WrittenValues
    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_change import ParameterChange

RECORDS_REFORM = "_records_reform_changes"
"""The attribute, on a tree's top node, that says writes are a reform's."""

_RECORD = "_value_record"
"""The attribute, on a parameter, that holds its :class:`.ValueRecord`."""

_WORKED_OUT_FROM = "_worked_out_from"
"""The attribute, on a parameter, that holds the reform's changes that core last
worked out other values from."""

_LAW_VALUES = "_values_before_later_reforms"
"""The attribute, on a parameter, that holds a :class:`.RecordedValues`: what it held
before its growth first followed a reform given to a system that was built already."""

_ASSIGNMENT = "_assignment_by_a_reform"
"""The attribute, on a parameter, that holds an :class:`Assignment` from when a reform
assigns ``values_list`` until core works out what follows from the reform."""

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

    Inside :func:`sharing_dated_values`, only the lists are its own. A list that a
    reform assigned to the original counts as the law's in such a clone.
    """
    attributes = vars(clone)
    attributes.pop(_SHARES_VALUES, None)
    copy_list: Callable[[DatedValues], DatedValues] = _clones
    if _clones_share_values.get():
        attributes.pop(_ASSIGNMENT, None)
        if holds_values(clone):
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


def _write_own_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` to dated values that belong to no other parameter."""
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
    _keep_record(parameter, law, changes, after_steps=record.after_steps)
    return vars(parameter).get(_RECORD)


def _keep_record(
    parameter: Parameter,
    without_reform: DatedValues,
    changes: tuple[ParameterChange, ...],
    *,
    after_steps: WrittenValues | None,
) -> None:
    """Keep what ``values_list`` was made from, unless it is the law's as it is."""
    if changes or after_steps is not None:
        vars(parameter)[_RECORD] = ValueRecord(
            without_reform=without_reform,
            changes=changes,
            after_steps=after_steps,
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
    after_steps: WrittenValues | None = None,
) -> None:
    """Store the values a reform leaves, and what they were made from.

    One dated value can be in both lists. A parameter that shares any would get two
    copies of it later, and an edit of one wouldn't show in the other. So whoever
    calculates ``values`` from ``without_reform`` calls :func:`take_own_values` first.
    """
    write_values(parameter, values)
    _keep_record(parameter, without_reform, changes, after_steps=after_steps)


def go_back_to_the_law(parameter: Parameter) -> None:
    """Go back to the dated values from before a reform's changes, and their effects."""
    kept = vars(parameter).pop(_LAW_VALUES, None)
    if kept is not None:
        put_back(parameter, kept)
        give_own_values(parameter)
    record = record_of(parameter)
    if record is not None and record.changes:
        set_values(parameter, record.without_reform)
        vars(parameter).pop(_RECORD)


def keep_law_values(parameter: Parameter, held_before: RecordedValues) -> None:
    """Keep what the parameter held before its growth first followed a later reform.

    A system built without a reform has no other copy of its law's values. The first
    ones that are kept stay.
    """
    vars(parameter).setdefault(_LAW_VALUES, held_before)


def law_values(parameter: Parameter) -> DatedValues:
    """Return the law's dated values, from before growth followed a later reform.

    They are those from before the steps that run again.
    """
    kept = vars(parameter).get(_LAW_VALUES)
    if kept is None:
        return values_without_reform(parameter)
    return kept.without_reform.as_they_were()


# ----- Lists that a reform assigns ----- #


class Assignment(NamedTuple):
    """What a parameter keeps of a reform's assignments to ``values_list``.

    Attributes:
        held_before: What it held before the first one.
        assigned: The last list.

    """

    held_before: RecordedValues
    assigned: DatedValues

    @property
    def lacks_a_date(self) -> bool:
        """Whether the list lacks a date that the parameter had."""
        dates = {value.instant_str for value in self.assigned}
        return not self.held_before.values.dates <= dates


def assign_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` for code outside core, and note it if a reform does.

    The parameter itself reads the same either way. :func:`record_assigned_list`
    takes the note when core works out what follows from the reform.
    """
    if writes_are_reform(parameter):
        earlier: Assignment | None = vars(parameter).get(_ASSIGNMENT)
        held_before = (
            recorded_values(parameter) if earlier is None else earlier.held_before
        )
        vars(parameter)[_ASSIGNMENT] = Assignment(held_before, values)
        # The parameter itself can lack the state whose version is raised below.
        raise_tree_version(parameter)
    _write_own_values(parameter, values)


def forget_assignment(parameter: Parameter) -> Assignment | None:
    """Return what ``assign_values`` noted, if anything, and keep it no longer."""
    return vars(parameter).pop(_ASSIGNMENT, None)


def record_assigned_list(
    parameter: Parameter, assignment: Assignment, *, keeps_the_law: bool
) -> bool:
    """Count each value in a list that a reform assigned as a change of the reform's.

    It applies from its date to the next one, so growth and interpolation don't
    replace it. The copy to earlier dates starts from the list. A list with every
    date that the parameter had isn't one of these: ``False`` is returned.

    :param parameter: The parameter.
    :param assignment: What :func:`forget_assignment` returned.
    :param keeps_the_law: Whether nothing else holds the law's values.
    """
    if not assignment.lacks_a_date:
        return False
    if keeps_the_law:
        keep_law_values(parameter, assignment.held_before)
    parameter.interpolated = False
    record = record_of(parameter)
    changes = () if record is None else record.changes
    # A change after the list is in the record, and in the parameter's own list too.
    assigned = assignment.assigned if changes else held_values(parameter)
    law = as_the_laws(
        _as_before_steps(assigned, assignment.held_before, parameter.name)
    )
    list_changes = changes_in_a_list(parameter.name, law)
    # The record starts with the values that an earlier change left in the list.
    changes = (
        *list_changes,
        *itertools.dropwhile(list_changes.__contains__, changes),
    )
    write_reform(
        parameter,
        values_after_reform(law, changes, parameter_name=parameter.name),
        law,
        changes,
        after_steps=None if record is None else record.after_steps,
    )
    return True


def _as_before_steps(
    values: DatedValues, held_before: RecordedValues, parameter_name: str
) -> DatedValues:
    """Return the dated values, with those a step wrote as they were before it.

    The steps that run again then write the same values there. One that kept the
    number of values can have moved their dates.
    """
    if held_before.after_steps is None:
        return values
    after_steps = {
        value.instant_str: value for value in held_before.values.as_they_were()
    }
    before_steps = values_after_reform(
        held_before.without_reform.as_they_were(),
        held_before.changes,
        parameter_name=parameter_name,
    )
    if len(before_steps) == len(after_steps):
        before_by_date = dict(zip(after_steps, before_steps, strict=True))
    else:
        before_by_date = {value.instant_str: value for value in before_steps}

    def as_before(value: ParameterAtInstant) -> ParameterAtInstant:
        date = value.instant_str
        is_the_steps = date in after_steps and same_values([after_steps[date]], [value])
        return before_by_date.get(date, value) if is_the_steps else value

    return sorted(
        map(as_before, values), key=lambda value: value.instant_str, reverse=True
    )


# ----- What others were worked out from ----- #


def take_values_of(parameter: Parameter, original: Parameter) -> None:
    """Give ``parameter`` a copy of ``original``'s dated values, as the law's.

    It then has no reform's change, but keeps what was worked out from it
    (:func:`worked_out_from`).
    """
    _write_own_values(parameter, _clones(held_values(original)))
    vars(parameter).pop(_RECORD, None)


def note_worked_out_from(parameters: Iterable[Parameter]) -> None:
    """Note that other values now follow from these parameters' changes.

    Values that grow or are calculated from a parameter follow what a reform
    changes in it afterwards, on a system that is already built, only if the
    system declares ``recalculates_after_reforms``. The changes are noted again
    then.
    """
    for parameter in parameters:
        changes = parameter.reform_values
        if changes:
            vars(parameter)[_WORKED_OUT_FROM] = changes
        else:
            vars(parameter).pop(_WORKED_OUT_FROM, None)


def has_new_changes(parameter: Parameter) -> bool:
    """Whether a reform changed ``parameter`` since others were worked out from it.

    A first change that sets the values that the parameter has already isn't one, as
    when a system is built.
    """
    attributes = vars(parameter)
    if _RECORD not in attributes and _WORKED_OUT_FROM not in attributes:
        return False
    earlier_changes = worked_out_from(parameter)
    if parameter.reform_values == earlier_changes:
        return False
    record = record_of(parameter)
    if earlier_changes or record is None:
        return True
    values = held_values(parameter)
    if record.after_steps is None:
        return not same_values(values, record.without_reform)
    return [(value.instant_str, value.value) for value in values] != [
        (date, value) for date, value, _source in record.after_steps
    ]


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
    left_by_steps: WrittenValues
    shares_values: bool


def go_back_before_steps(parameter: Parameter) -> ValuesAfterSteps | None:
    """Let the parameter read as before those steps, and return the later values.

    ``None``, and no change, for a parameter those steps left as it was.
    """
    record = record_of(parameter)
    if record is None or record.after_steps is None:
        return None
    later_values = ValuesAfterSteps(
        held_values(parameter), record.after_steps, _SHARES_VALUES in vars(parameter)
    )
    write_reform(
        parameter,
        values_before_steps(parameter),
        record.without_reform,
        record.changes,
    )
    return later_values


def go_forward_after_steps(
    parameter: Parameter, later_values: ValuesAfterSteps
) -> None:
    """Undo ``go_back_before_steps``, with what it returned."""
    write_reform(
        parameter,
        later_values.values,
        values_without_reform(parameter),
        parameter.reform_values,
        after_steps=later_values.left_by_steps,
    )
    if later_values.shares_values:
        # A country's function can have read the parameter since, which then got
        # copies of the other dated values only.
        vars(parameter)[_SHARES_VALUES] = True


def recorded_values(parameter: Parameter) -> RecordedValues:
    """Return what the parameter holds, for ``record_step_values`` and ``put_back``."""
    record = record_of(parameter)
    values = KeptValues(held_values(parameter))
    return RecordedValues(
        values,
        values if record is None else KeptValues(record.without_reform),
        changes=() if record is None else record.changes,
        after_steps=None if record is None else record.after_steps,
        worked_out_from=worked_out_from(parameter),
        interpolated=parameter.interpolated,
        shares_values=_SHARES_VALUES in vars(parameter),
    )


def put_back(
    parameter: Parameter,
    recorded: RecordedValues,
    assignment: Assignment | None = None,
) -> None:
    """Give the parameter what it held when ``recorded_values`` was called.

    :param parameter: The parameter.
    :param recorded: What that function returned.
    :param assignment: What :func:`forget_assignment` had returned, if anything.
    """
    write_reform(
        parameter,
        recorded.values.as_they_were(),
        recorded.without_reform.as_they_were(),
        recorded.changes,
        after_steps=recorded.after_steps,
    )
    attributes = vars(parameter)
    attributes[_WORKED_OUT_FROM] = recorded.worked_out_from
    attributes["interpolated"] = recorded.interpolated
    attributes.pop(_ASSIGNMENT, None)
    if assignment is not None:
        attributes[_ASSIGNMENT] = assignment
    if recorded.shares_values:
        # The parameter can have got copies since, and now holds the others again.
        attributes[_SHARES_VALUES] = True


def record_step_values(parameter: Parameter, before: RecordedValues) -> bool:
    """Mark what a step wrote as calculated, and keep what it was made from.

    A step can assign a new list, change dated values in place, or call
    ``Parameter.update``, which counts as a reform's change until it is taken
    back here. Returns whether the step changed the parameter's values.
    """
    earlier_values = before.values.as_they_were()
    # The same objects have the same sources.
    if not same_objects(held_values(parameter), earlier_values):
        _mark_what_a_step_wrote(parameter, earlier_values)
    values = held_values(parameter)
    changed_by_step = not same_values(values, earlier_values)
    is_changed = before.after_steps is not None or changed_by_step
    _keep_record(
        parameter,
        before.without_reform.as_they_were(),
        before.changes,
        after_steps=as_written(values) if is_changed else None,
    )
    if before.shares_values and _SHARES_VALUES not in vars(parameter):
        # The step read or assigned the values, so they are the parameter's own by
        # now. The record has those from before the step.
        _copy_record_list(vars(parameter), _clones)
    return changed_by_step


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
