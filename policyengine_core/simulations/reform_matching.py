"""Which values recorded in a baseline run a reform run may reuse.

A baseline run records, for every value it stores, the keys and parameter
paths the value was calculated from (a :class:`DependencyRecord`, made by
:meth:`Simulation.record_dependencies`). :func:`classify_keys` compares a
reform simulation's tax-benefit system with current law's and sorts the
recorded keys into:

- **recomputed:** the key read a parameter path the reform changes, at any
  date, or depends, directly or through other keys, on a key that did;
- **flagged:** the key's formula made a declared current-law call
  (``current_law_simulation``, ``compares_with_current_law``,
  ``current_law_system`` or the deprecated ``baseline``), so its value may
  differ in a run that compares with current law even when nothing it read
  changed;
- **reusable:** a key the reform cannot change, whose value a seeded reform
  run may take from the baseline run;
- **conditional:** the reusable keys that depend on flagged keys, each with
  those flagged keys: reusable only if the flagged keys' values turn out
  unchanged.

When it cannot compare the reform this way, it refuses: every set is empty
and ``refusal`` says why. The reform then runs without seeds.

The record must come from a run under the current-law system the reform is
compared with: nothing in the record says which system it was made under,
so the caller checks it (for example, by saving the current-law tree's
:func:`parameter_tree_digest` with the record and comparing it before
reusing values).

Parameter paths are compared by components (:func:`path_components`), with
bracket indices as components, so a change to ``scale[2].rate`` matches a
read recorded at the scale's own path. A recorded path matches a changed
path when it is the same path, lies above it (a read of a node or scale
stands for everything below it) or lies under it.
"""

from __future__ import annotations

import dataclasses
import types
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
)

from policyengine_core.simulations._parameter_trees import (
    ParameterChanges,
    _garbage_collection_paused,
    compare_parameter_trees,
    parameter_tree_digest,
    path_components,
)
from policyengine_core.simulations.dependency_record import (
    UNKNOWN_SOURCES,
    BranchPath,
    DependencyKey,
    DependencyRecord,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable

__all__ = [
    "KeyClassification",
    "ParameterChanges",
    "_garbage_collection_paused",
    "classify_keys",
    "compare_parameter_trees",
    "parameter_tree_digest",
    "path_components",
]


_LISTED_IN_A_REASON = 10
"""How many paths, variables or keys a refusal's reason lists by name."""


class _PathMatcher:
    """A test of whether a path is one of a set of paths, or above or under one.

    A path matches if it is one of the set's paths, lies above one or lies
    under one, by components. Every path lies under the root's path, ``""``.
    """

    def __init__(self, paths: Iterable[str]) -> None:
        self._paths = {path_components(path) for path in paths}
        self._above = {
            components[:length]
            for components in self._paths
            for length in range(len(components))
        }
        self._found: dict[str, bool] = {}

    def __bool__(self) -> bool:
        return bool(self._paths)

    def matches(self, path: str) -> bool:
        found = self._found.get(path)
        if found is None:
            components = path_components(path)
            found = (
                components in self._paths
                or components in self._above
                or any(
                    components[:length] in self._paths
                    for length in range(len(components))
                )
            )
            self._found[path] = found
        return found

    def matching(self, paths: Iterable[str]) -> list[str]:
        return sorted(path for path in paths if self.matches(path))


# ----- Classifying recorded keys ----- #


@dataclasses.dataclass(frozen=True)
class KeyClassification:
    """Which recorded keys a reform run recomputes or reuses, or why it reuses none.

    The classification says which recorded keys a reform run recomputes, which
    it may take from the baseline run, and why it may take none (see the
    module's documentation). ``flagged`` keys may also be ``recomputed``;
    neither is ever ``reusable``. Each ``conditional`` key is ``reusable``.
    With a ``refusal``, every set is empty.
    """

    recomputed: frozenset[DependencyKey] = frozenset()
    flagged: frozenset[DependencyKey] = frozenset()
    reusable: frozenset[DependencyKey] = frozenset()
    conditional: Mapping[DependencyKey, frozenset[DependencyKey]] = dataclasses.field(
        default_factory=lambda: types.MappingProxyType({})
    )
    refusal: str | None = None


def _listed(items: Iterable[Any]) -> str:
    names = sorted(str(item) for item in items)
    shown = ", ".join(names[:_LISTED_IN_A_REASON])
    if len(names) > _LISTED_IN_A_REASON:
        shown += f" and {len(names) - _LISTED_IN_A_REASON} more"
    return shown


def _refuse(reason: str) -> KeyClassification:
    return KeyClassification(refusal=reason)


def _current_law_system_of(simulation):
    """Return the system that current law's values come from.

    That is the one the simulation compares with, or, for a simulation that
    does not compare with current law, its class's
    ``default_tax_benefit_system_instance``. Read without a declared
    current-law call, and without building the current-law copy.
    """
    if simulation._current_law_source().compares:
        return simulation._current_law_system()
    return getattr(simulation, "default_tax_benefit_system_instance", None)


def _definition_origin(variable: Variable) -> tuple[str, ...]:
    """Return where a variable's class was defined.

    Each system build loads every file of a country package's variables folder
    as a new module, so a class from that folder is named by the file's path
    in the folder (``module_name``, which the loader sets on the class) and
    its qualified name; any other class by its module and qualified name.
    """
    variable_class = type(variable)
    file_in_variables_folder = variable_class.__dict__.get("module_name")
    if isinstance(file_in_variables_folder, str):
        return (
            "variables folder",
            file_in_variables_folder,
            variable_class.__qualname__,
        )
    return ("module", variable_class.__module__, variable_class.__qualname__)


def _variable_differences(
    reform_system: TaxBenefitSystem, current_law_system: TaxBenefitSystem
) -> list[str]:
    """Return how the reform's variables differ from current law's.

    The variables are compared by name, neutralisation and where each class
    was defined. Each difference is a text such as ``"adds <names>"``.
    """

    def definitions(
        system: TaxBenefitSystem,
    ) -> dict[str, tuple[bool, tuple[str, ...]]]:
        return {
            name: (
                bool(getattr(variable, "is_neutralized", False)),
                _definition_origin(variable),
            )
            for name, variable in system.variables.items()
        }

    reform_variables = definitions(reform_system)
    current_law_variables = definitions(current_law_system)
    added = reform_variables.keys() - current_law_variables.keys()
    removed = current_law_variables.keys() - reform_variables.keys()
    neutralised = set()
    replaced = set()
    for name in reform_variables.keys() & current_law_variables.keys():
        reform_neutralised, reform_origin = reform_variables[name]
        current_law_neutralised, current_law_origin = current_law_variables[name]
        if reform_neutralised != current_law_neutralised:
            neutralised.add(name)
        elif reform_origin != current_law_origin:
            replaced.add(name)
    differences = []
    for kind, names in (
        ("adds", added),
        ("removes", removed),
        ("replaces", replaced),
        ("neutralises or restores", neutralised),
    ):
        if names:
            differences.append(f"{kind} {_listed(names)}")
    return differences


def _branch_paths_and_ancestors(branch_path: BranchPath) -> Iterable[BranchPath]:
    return (branch_path[:length] for length in range(1, len(branch_path) + 1))


def classify_keys(record: DependencyRecord, reform_simulation) -> KeyClassification:
    """Sort a baseline run's recorded keys into recomputed, flagged and reusable.

    The keys are sorted into those a reform run must recompute, those
    flagged for a declared current-law call and those it may reuse (see the
    module's documentation); or the classification refuses, with the reason.

    ``reform_simulation`` is the reform run's simulation; current law's
    system is the one it compares with, or, if it does not compare with
    current law, its class's ``default_tax_benefit_system_instance``.

    It refuses when:

    - there is no current-law system to compare with;
    - either system's ``structural_reform_report()`` is ``None``: the
      country package does not report its structural reforms;
    - the two systems applied different structural reforms;
    - the reform changes a parameter path that is, lies above or lies under
      a path a country package reports as deciding which structural reforms
      apply (``detection_paths``) or as needing a run without seeds
      (``paths_without_seeds``), in either system's report;
    - the reform adds a parameter path current law lacks;
    - the reform adds, removes, replaces, neutralises or restores a
      variable;
    - a recorded formula built or calculated a simulation not recorded
      with it.

    Besides the recomputed and flagged keys, these keys are never reusable:
    keys on a branch path created more than once while recording, or under
    one; keys stored twice; keys on a branch path whose tax-benefit system
    a formula replaced, or under one; and keys with no stored value. A key
    whose calculation read values from an unknown source (a macro-cache
    read) is recomputed whenever the reform changes any parameter path.

    What it cannot see: ``record`` must come from a run under the
    current-law system it compares with (see the module's documentation);
    a variable changed in place (its object's attributes set by a reform)
    is the same variable, since variables are compared by name,
    neutralisation and where their class was defined; and a ``Reform``
    reports the structural reforms of the system it was built on, so a
    country package whose structural reforms follow parameter values must
    apply them to a reform's system and report them there.
    """
    current_law_system = _current_law_system_of(reform_simulation)
    if current_law_system is None:
        return _refuse(
            "There is no current-law system to compare the reform with: the "
            "simulation does not compare with current law and its class has "
            "no default_tax_benefit_system_instance."
        )
    reform_system = reform_simulation.tax_benefit_system

    # Structural reforms, as the country package reports them.
    reform_report = reform_system.structural_reform_report()
    current_law_report = current_law_system.structural_reform_report()
    unreported = [
        which
        for which, report in (
            ("the reform's", reform_report),
            ("current law's", current_law_report),
        )
        if report is None
    ]
    if unreported:
        return _refuse(
            "The country package does not report its structural reforms "
            f"(structural_reform_report() returns None for {' and '.join(unreported)} "
            "system), so the reform cannot be compared with current law."
        )
    if reform_report.applied != current_law_report.applied:
        differences = []
        if reform_report.applied - current_law_report.applied:
            differences.append(
                "adds " + _listed(reform_report.applied - current_law_report.applied)
            )
        if current_law_report.applied - reform_report.applied:
            differences.append(
                "drops " + _listed(current_law_report.applied - reform_report.applied)
            )
        return _refuse(
            "The reform applies different structural reforms from current law: "
            f"it {' and '.join(differences)}."
        )

    # Parameters.
    changes = compare_parameter_trees(
        reform_system.parameters, current_law_system.parameters
    )
    for description, reported_paths in (
        (
            "decide which structural reforms apply",
            reform_report.detection_paths | current_law_report.detection_paths,
        ),
        (
            "the country package reports as needing a run without seeds",
            reform_report.paths_without_seeds | current_law_report.paths_without_seeds,
        ),
    ):
        reported = _PathMatcher(reported_paths)
        if reported:
            matched = reported.matching(changes.changed_paths)
            if matched:
                shown = (path or '"" (the root)' for path in reported_paths)
                return _refuse(
                    f"The reform changes {_listed(matched)}, at or near paths "
                    f"that {description} ({_listed(shown)})."
                )
    if changes.added_paths:
        return _refuse(
            "The reform adds parameter paths current law lacks: "
            f"{_listed(changes.added_paths)}."
        )

    # Variables.
    variable_differences = _variable_differences(reform_system, current_law_system)
    if variable_differences:
        return _refuse(
            "The reform's variables differ from current law's: it "
            f"{'; '.join(variable_differences)}."
        )

    # What the record says.
    creators = [
        key for key, key_record in record.keys.items() if key_record.created_simulation
    ]
    if creators:
        return _refuse(
            "A recorded formula built or calculated a simulation that is not "
            f"recorded with it, while calculating {_listed(creators)}."
        )

    changed = _PathMatcher(changes.changed_paths)
    affected: set[DependencyKey] = set()
    for key, key_record in record.keys.items():
        if (
            key.variable in changes.abolished_variables
            or any(changed.matches(path) for path in key_record.parameter_paths)
            or (
                changed
                and any(mark.kind == UNKNOWN_SOURCES for mark in key_record.store_marks)
            )
        ):
            affected.add(key)

    # A formula that replaced a branch's system built it from what it had
    # read then: when any of that changes, every key on the branch, or on a
    # branch under it, may change.
    keys_by_branch_path: dict[BranchPath, list[DependencyKey]] = {}
    for key in record.keys:
        keys_by_branch_path.setdefault(key.branch_path, []).append(key)
    under_changed_systems: set[DependencyKey] = set()
    system_edges: dict[DependencyKey, set[DependencyKey]] = {}
    for changed_branch_path, change in record.system_changes.items():
        keys_on_branch = [
            key
            for branch_path, keys in keys_by_branch_path.items()
            if branch_path[: len(changed_branch_path)] == changed_branch_path
            for key in keys
        ]
        under_changed_systems.update(keys_on_branch)
        for source in (*change.reads, *change.changed_by):
            system_edges.setdefault(source, set()).update(keys_on_branch)
        if any(changed.matches(path) for path in change.parameter_paths):
            affected.update(keys_on_branch)

    dependents = record.dependents()

    def readers(key: DependencyKey) -> Iterable[DependencyKey]:
        yield from dependents.get(key, ())
        yield from system_edges.get(key, ())

    recomputed = set(affected)
    pending = list(affected)
    while pending:
        for reader in readers(pending.pop()):
            if reader not in recomputed:
                recomputed.add(reader)
                pending.append(reader)

    flagged = record.flagged_keys()
    recreated_branch_paths = {
        branch_path
        for branch_path, creations in record.branch_creations.items()
        if creations > 1
    }
    reusable = set()
    for key, key_record in record.keys.items():
        if (
            key in recomputed
            or key in flagged
            or key in under_changed_systems
            or key_record.stored_twice
            or not key_record.stored
            or any(
                branch_path in recreated_branch_paths
                for branch_path in _branch_paths_and_ancestors(key.branch_path)
            )
        ):
            continue
        reusable.add(key)

    # Which flagged keys each key depends on, through keys not recomputed
    # (a recomputed key's readers are recomputed whatever it read).
    flagged_sources = sorted((key for key in flagged if key not in recomputed), key=str)
    depends_on: dict[DependencyKey, int] = {}
    for index, key in enumerate(flagged_sources):
        depends_on[key] = depends_on.get(key, 0) | (1 << index)
    pending = list(flagged_sources)
    while pending:
        key = pending.pop()
        sources = depends_on[key]
        for reader in readers(key):
            if reader in recomputed:
                continue
            reader_sources = depends_on.get(reader, 0)
            if reader_sources | sources != reader_sources:
                depends_on[reader] = reader_sources | sources
                pending.append(reader)
    conditional = {
        key: frozenset(
            source
            for index, source in enumerate(flagged_sources)
            if sources >> index & 1
        )
        for key, sources in depends_on.items()
        if key in reusable
    }

    return KeyClassification(
        recomputed=frozenset(recomputed),
        flagged=frozenset(flagged),
        reusable=frozenset(reusable),
        conditional=types.MappingProxyType(conditional),
    )
