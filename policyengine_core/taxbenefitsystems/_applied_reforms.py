"""Which reforms a tax-benefit system has applied, so that none applies twice.

A system can apply its reform while it is built, before there is a simulation.
The simulation that is then given the system and the reform leaves out what the
system has applied already, except for:

- a reform that reads the system's ``simulation``, as one that changes inputs
  does. It applies to each simulation, once there is one.
- a reform applied to other parameters than the system has now.
- a reform dictionary whose content has changed since.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import itertools
from collections.abc import Mapping
from typing import TYPE_CHECKING

from policyengine_core.parameters._reform_record import record_writes_as_reform
from policyengine_core.parameters._tree_state import tree_state

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.parameters import ParameterNode
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

_RECORD = "_applied_reforms"
"""The attribute, on a system, that holds its :class:`AppliedReforms`."""

_APPLYING = "_applying_reform"
"""The attribute, on a system, that is true while a reform applies to it."""

_SIMULATION_READS = "_simulation_reads"
"""The attribute, on a system, that counts the reads of its simulation while a
reform applies."""

TREES_WRITTEN_TO = "_trees_reforms_write_to"
"""The attribute, on a system, that lists the trees a reform can write to while it
applies, each once, with its version from when it was first noted. A system has it
only inside ``working_out_changes`` or ``without_working_out``."""

WHILE_APPLYING = (_APPLYING, _SIMULATION_READS, TREES_WRITTEN_TO)
"""The attributes that a copy of a system doesn't take, as no reform applies to
the copy when it is made."""

_LAST_CHANGE = "_last_reform_applied"
"""The attribute, on a tree's top node, with the number of the application that
last changed it. A clone, a deep copy or a pickle of the tree keeps the number."""

_application_numbers = itertools.count(1)


@dataclasses.dataclass(frozen=True)
class AppliedReform:
    """One reform a system applied.

    Attributes:
        reform: The reform.
        dictionary: A copy of the dictionary it is, or was made from, as it was
            then. ``None`` for another reform.
        reads_simulation: Whether it read the system's simulation.

    """

    reform: object
    dictionary: dict | None
    reads_simulation: bool

    def is_same_as(self, reform: object) -> bool:
        """Whether ``reform`` is this one, and would do the same now."""
        return reform is self.reform and _dictionary_of(reform) == self.dictionary


def _dictionary_of(reform: object) -> Mapping | None:
    dictionary = (
        reform
        if isinstance(reform, dict)
        else getattr(reform, "parameter_values", None)
    )
    return dictionary if isinstance(dictionary, Mapping) else None


def _copy_of(dictionary: Mapping | None) -> dict | None:
    """Return a deep copy, made of dictionaries, as Python can't copy every mapping."""
    if dictionary is None:
        return None
    return {
        path: _copy_of(change) if isinstance(change, Mapping) else copy.deepcopy(change)
        for path, change in dictionary.items()
    }


@dataclasses.dataclass(frozen=True)
class AppliedReforms:
    """The reforms a system applied, in order.

    Attributes:
        entries: The reforms, without the members of another reform's ``apply``.
        last_change: The number of the last application, which the tree it
            changed has too, or ``None`` for a system without its own tree.

    """

    entries: tuple[AppliedReform, ...] = ()
    last_change: int | None = None

    def __deepcopy__(self, memo: dict) -> AppliedReforms:
        """Return the record itself: a deep copied system applied the same reforms."""
        return self

    def __reduce__(self) -> tuple[type[AppliedReforms], tuple]:
        """Return an empty record, as a reform made by a function can't be pickled."""
        return (AppliedReforms, ())


def _record_of(system: object) -> AppliedReforms:
    return vars(system).get(_RECORD) or AppliedReforms()


@contextlib.contextmanager
def recorded_application(system: object, reform: object) -> Iterator[None]:
    """Record ``reform`` as applied to ``system`` once the block has applied it.

    A reform that this one's ``apply`` applies isn't recorded by itself.
    """
    attributes = vars(system)
    is_nested = attributes.get(_APPLYING, False)
    reads_before = attributes.get(_SIMULATION_READS, 0)
    attributes[_APPLYING] = True
    try:
        yield
    finally:
        attributes[_APPLYING] = is_nested
    if is_nested:
        return
    tree = attributes.get("parameters")
    number = None
    if tree is not None:
        number = vars(tree)[_LAST_CHANGE] = next(_application_numbers)
    entry = AppliedReform(
        reform,
        _copy_of(_dictionary_of(reform)),
        reads_simulation=attributes.get(_SIMULATION_READS, 0) != reads_before,
    )
    attributes[_RECORD] = AppliedReforms((*_record_of(system).entries, entry), number)


def note_simulation_read(system: object) -> None:
    """Count a read of ``system.simulation``, if a reform is being applied."""
    attributes = vars(system)
    if attributes.get(_APPLYING, False):
        attributes[_SIMULATION_READS] = attributes.get(_SIMULATION_READS, 0) + 1


def continue_record(system: object, baseline: object) -> None:
    """Let ``system``, whose parameters are a clone of ``baseline``'s, go on from it."""
    vars(system)[_RECORD] = _record_of(baseline)


@contextlib.contextmanager
def forgotten_after_an_error(system: object) -> Iterator[None]:
    """After an error, take what the block added out of the system's record.

    The system then applies those reforms when it is given them again. What it
    applied before the block, it doesn't apply twice.
    """
    entries_before = _record_of(system).entries
    try:
        yield
    except BaseException:
        record = _record_of(system)
        # A new simulation can have shortened the record first.
        kept = itertools.takewhile(
            lambda pair: pair[0] is pair[1],
            zip(entries_before, record.entries, strict=False),
        )
        vars(system)[_RECORD] = dataclasses.replace(
            record, entries=tuple(entry for entry, _ in kept)
        )
        raise


def _members(reform: object) -> tuple[object, ...]:
    """Return the reforms in a tuple of reforms and of such tuples, in order."""
    if not isinstance(reform, tuple):
        return (reform,)
    return tuple(itertools.chain.from_iterable(map(_members, reform)))


def _position_in_record(system: object, members: tuple[object, ...]) -> int | None:
    """Return where the record has ``members`` one after another, or ``None``.

    Two reforms are the same when they are one object, with the same dictionary
    if it was made from one. ``None`` too when the system has other parameters
    now than those the recorded reforms changed.
    """
    record = _record_of(system)
    tree = vars(system).get("parameters")
    if (
        tree is not None
        and record.last_change is not None
        and vars(tree).get(_LAST_CHANGE) != record.last_change
    ):
        return None
    for position in range(len(record.entries) - len(members), -1, -1):
        if all(
            entry.is_same_as(member)
            for entry, member in zip(record.entries[position:], members, strict=False)
        ):
            return position
    return None


def _take_reform_to_apply(system: TaxBenefitSystem, reform: object) -> object | None:
    """Return the part of ``reform`` that a new simulation has to apply, if any.

    That is all of it, unless the system has applied it already: then it is the
    first member that reads the simulation, and those after it. The record is
    shortened to what applied before that part, which is added when it applies.
    """
    members = _members(reform)
    position = _position_in_record(system, members)
    record = _record_of(system)
    if position is None:
        vars(system)[_RECORD] = AppliedReforms()
        return reform
    entries = record.entries[position : position + len(members)]
    for applied_count, entry in enumerate(entries):
        if entry.reads_simulation:
            vars(system)[_RECORD] = dataclasses.replace(
                record, entries=record.entries[: position + applied_count]
            )
            return reform if applied_count == 0 else members[applied_count:]
    return None


def apply_once(system: TaxBenefitSystem, reform: object) -> None:
    """Apply the simulation's ``reform`` to its system, unless the system has it.

    Called once the system has its new simulation. A reform that reads it is
    applied to each simulation.
    """
    reform_to_apply = _take_reform_to_apply(system, reform)
    if reform_to_apply is not None:
        system.apply_reform_set(reform_to_apply)


class _ReformWrites:
    """The part of ``TaxBenefitSystem`` that says which tree a reform writes to."""

    def record_reform_writes(self, tree: ParameterNode | None = None) -> None:
        """Count what is written in ``tree`` from now on as a reform's.

        ``Parameter.update`` then records each value it writes there as a
        reform's (``Parameter.reform_values``), not as the law's. ``tree`` is
        the top node of a parameter tree. Without it, the system's own tree is
        marked, found without reading ``parameters``. Copies made of a marked
        tree are marked too.

        ``apply_reform_set`` and ``Simulation.apply_reform`` call this before
        a reform applies, and again afterwards, because a reform can put
        another tree in place. In a system that declares
        ``recalculates_after_reforms``, the first call for a tree while a
        reform applies also notes the tree's version, so that core can tell
        whether the reform wrote to it.

        A country package's system that keeps its tree elsewhere than in its
        ``parameters`` attribute, or shares it with other systems, has to pass
        the tree that the reform writes to. It can override this, or call it
        each time a reform reads ``parameters``, before the reform writes
        there. An override must not copy the tree, as many reforms change none.
        """
        if tree is None:
            # Not ``self.parameters``: a country package's property can copy
            # the whole tree when it is read while a reform applies.
            tree = self.__dict__.get("parameters")
        record_writes_as_reform(tree)
        note_tree_written_to(self, tree)


def note_tree_written_to(system: object, tree: ParameterNode | None) -> None:
    """Note a tree and its version, the first time that a reform can write to it.

    Nothing is noted for a system that no reform applies to now.
    """
    trees = vars(system).get(TREES_WRITTEN_TO)
    if trees is None or tree is None or any(noted is tree for noted, _ in trees):
        return
    trees.append((tree, tree_state(tree).version))


def mark_tree_reforms_write_to(system: TaxBenefitSystem) -> None:
    """Call the system's ``record_reform_writes``, before and after a reform.

    A test can use a system of a class of its own that hasn't the method. The
    tree in its ``parameters`` attribute is marked, if it has one.
    """
    record_reform_writes = getattr(system, "record_reform_writes", None)
    if record_reform_writes is None:
        record_writes_as_reform(system.__dict__.get("parameters"))
    else:
        record_reform_writes()
